"""Freeze the production models as ONNX files that output P(real) directly (no PyTorch needed at inference).

  python -m custom.export_production          # writes deploy/<model>/{model.onnx, model.json}, checks parity

Models (decided with the user, 2026-12-01):
  FLIP    runs/Production/production_fp16/seed1/best.pth         CLIP ViT-B/16 image encoder; the text anchors
                                                                   (mean spoof / real prompt features) are
                                                                   precomputed and stored in the graph as constants
  DINOv2  runs/Production/dino_ft_soup_a100_production/seed0      DINOv2 ViT-B/14-reg4, 3-seed weight soup

Input  "image": float32 [B, 3, 224, 224], RGB, resized to 224x224 (PIL bilinear), scaled to [0, 1] and normalised
       with the mean/std stored in model.json (same as custom.data.EvalDataset).
Output "p_real": float32 [B], softmax probability of the real class. Decision: real if p_real >= threshold.
The threshold is the one chosen on the source dev splits (stored in best.pth); nothing is tuned here.
"""
import hashlib
import json
import os
import time

import numpy as np
import onnxruntime as ort
ort.preload_dlls()  # CUDA/cuDNN from the nvidia-* wheels that PyTorch already installed
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from custom.data import MEAN, STD, EvalDataset
from custom.model import build_model
from custom.paths import FLIP_ROOT, RUNS

DEPLOY = FLIP_ROOT / "deploy"
PRODUCTION = {
    "FLIP": RUNS / "Production" / "production_fp16" / "seed1",
    "DINOv2": RUNS / "Production" / "dino_ft_soup_a100_production" / "seed0",
}


class PReal(nn.Module):
    """forward_eval + softmax, fp32. For FLIP the text anchors are computed once and become graph constants."""

    def __init__(self, model):
        super().__init__()
        self.model = model.float().eval()
        self.flip = hasattr(model, "_class_text")
        if self.flip:  # fixed text anchors as a buffer, so the text encoder is not part of the exported graph
            with torch.no_grad():
                spoof_t, real_t = model._class_text()
                self.register_buffer("text", torch.stack([spoof_t.mean(0), real_t.mean(0)], 0).float())

    def forward(self, x):
        if self.flip:
            logits = self.model._logits(self.model.model.encode_image(x), self.text)
        else:
            logits = self.model.forward_eval(x)
        return F.softmax(logits.float(), dim=1)[:, 1]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(run_dir):
    ck = torch.load(run_dir / "best.pth", map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"])
    model.load_state_dict(ck["state_dict"])
    return PReal(model).eval(), ck


def parity_batch(cfg, n=256):
    """n source-dev images (never the real-world set) for the parity check."""
    from custom.data import build_eval_loader
    _, df = build_eval_loader(cfg["dev"], "dev", max_videos_per_ds=cfg.get("dev_max_videos_per_ds"))
    df = df.sample(n=min(n, len(df)), random_state=0)
    x = next(iter(DataLoader(EvalDataset(df), batch_size=len(df), num_workers=8)))[0]
    return x


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", help="deploy/<name>; with --run exports only this model")
    ap.add_argument("--run", help="run folder under runs/, e.g. Production/production_fp32_i1500_soup_a100/seed0")
    a = ap.parse_args()
    todo = {a.name: RUNS / a.run} if a.name and a.run else PRODUCTION
    DEPLOY.mkdir(exist_ok=True)
    for name, run_dir in todo.items():
        t0 = time.time()
        net, ck = load(run_dir)
        out = DEPLOY / name
        out.mkdir(exist_ok=True)
        onnx_path = out / "model.onnx"
        with torch.no_grad():
            torch.onnx.export(net, (torch.zeros(1, 3, 224, 224),), str(onnx_path), input_names=["image"],
                              output_names=["p_real"], dynamic_axes={"image": {0: "batch"}, "p_real": {0: "batch"}},
                              opset_version=17, dynamo=False)

        # parity: PyTorch fp32 (CPU) vs ONNX Runtime CPU and CUDA, plus decision agreement with the bf16 GPU path
        x = parity_batch(ck["cfg"])
        thr = float(ck["dev_thr"])
        with torch.no_grad():
            p_pt = net(x).numpy()
            net.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_bf16 = net(x.cuda()).float().cpu().numpy()  # same maths as custom.evaluate.predict (bf16 autocast)
            net.cpu()
        par = {}
        for prov in ["CPUExecutionProvider", "CUDAExecutionProvider"]:
            s = ort.InferenceSession(str(onnx_path), providers=[prov])
            assert s.get_providers()[0] == prov, f"{prov} not available: {s.get_providers()}"
            p = s.run(None, {"image": x.numpy()})[0]
            par[prov] = {"max_abs_diff_vs_torch_fp32": float(np.abs(p - p_pt).max()),
                         "decisions_equal_vs_torch_fp32": float(((p >= thr) == (p_pt >= thr)).mean()),
                         "decisions_equal_vs_torch_bf16_gpu": float(((p >= thr) == (p_bf16 >= thr)).mean())}
        cfg = ck["cfg"]
        meta = {
            "name": name, "task": "face presentation-attack detection (liveness)",
            "output": "p_real = P(real face); decide real if p_real >= threshold",
            "threshold": thr, "threshold_source": "EER threshold on the source dev splits (not tuned on test data)",
            "input": {"name": "image", "shape": ["batch", 3, 224, 224], "dtype": "float32", "color": "RGB",
                      "resize": "224x224 with PIL Image.resize defaults (bicubic), on a face crop as in the training data", "scale": "1/255",
                      "mean": list(MEAN), "std": list(STD)},
            "arch": cfg.get("dino", {}).get("arch") if cfg.get("model") == "dino" else "CLIP ViT-B/16 (FLIP-MCL)",
            "face_crop": "square, side = 1.2 x the larger side of the detected face box, centred on the box, "
                         "black padding outside the image, resized to 224 (bicubic)",
            "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 1),
            "source_run": str(run_dir.relative_to(FLIP_ROOT)), "source_sha256": sha256(run_dir / "best.pth"),
            "onnx_sha256": sha256(onnx_path), "onnx_MB": round(onnx_path.stat().st_size / 2**20, 1),
            "opset": 17, "exported": time.strftime("%Y-%m-%d"), "parity_on_256_source_dev_images": par,
        }
        if net.flip:  # text-encoder weights are unused at inference
            meta["params_M"] = round(sum(p.numel() for p in net.model.model.visual.parameters()) / 1e6, 1)
        (out / "model.json").write_text(json.dumps(meta, indent=1))
        print(f"{name}: {onnx_path} ({meta['onnx_MB']} MB, thr {thr:.3f}) parity {json.dumps(par)} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
    os._exit(0)
