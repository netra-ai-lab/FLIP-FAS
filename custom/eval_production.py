"""Final real-world evaluation of the frozen ONNX production models (deploy/<model>/model.onnx).

  python -m custom.eval_production --accuracy     # score datasets/realworld/data with ONNX Runtime (GPU)
  python -m custom.eval_production --speed        # CPU / GPU latency and throughput

Accuracy uses exactly what is deployed: the ONNX file and the threshold in model.json (chosen on source dev).
Same manifest, groups and metrics as custom.eval_realworld. Nothing is tuned on this data.
Output: results/realworld/production/{scores_<model>.csv, accuracy.json, speed.json, summary.md}
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch.utils.data import DataLoader

ort.preload_dlls()

from custom.data import EvalDataset  # noqa: E402
from custom.eval_realworld import OUT as RW_OUT, build_manifest, metrics  # noqa: E402
from custom.export_production import DEPLOY  # noqa: E402

OUT = RW_OUT / "production"
MODELS = ["FLIP", "DINOv2"]


def session(name, provider, threads=None):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    s = ort.InferenceSession(str(DEPLOY / name / "model.onnx"), so, providers=[provider])
    assert s.get_providers()[0] == provider, s.get_providers()
    return s


def accuracy():
    OUT.mkdir(parents=True, exist_ok=True)
    mf = RW_OUT / "manifest.csv"
    df = pd.read_csv(mf) if mf.exists() else build_manifest()
    loader = DataLoader(EvalDataset(df), batch_size=64, num_workers=4)
    res = {}
    for name in MODELS:
        meta = json.loads((DEPLOY / name / "model.json").read_text())
        thr = meta["threshold"]
        s = session(name, "CUDAExecutionProvider")
        t0, ps = time.time(), []
        for x, _, _ in loader:
            ps.append(s.run(None, {"image": x.numpy()})[0])
        sc = df.assign(score=np.concatenate(ps))
        sc[["name", "cls", "source", "group", "label", "score"]].to_csv(OUT / f"scores_{name}.csv", index=False)
        res[name] = metrics(sc, thr)
        m = res[name]["main"]
        print(f"{name} thr {thr:.3f} | main HTER {m['HTER_devthr']*100:.2f} APCER {m['APCER']*100:.2f} "
              f"BPCER {m['BPCER']*100:.2f} AUC {m['AUC']*100:.2f} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "accuracy.json").write_text(json.dumps(res, indent=1, default=float))


def speed(n_img=200, reps=100):
    """Latency per face (batch 1) on CPU at 4 threads and all physical cores, ONNX Runtime vs PyTorch; plus
    end-to-end (decode + resize + normalise + model) and GPU throughput."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RW_OUT / "manifest.csv").sample(n=n_img, random_state=0)
    ds = EvalDataset(df)
    xs = [ds[i][0][None].numpy() for i in range(n_img)]
    phys = os.cpu_count() // 2  # hyper-threading: 2 logical CPUs per physical core
    res = {"cpu": os.popen("lscpu | grep 'Model name'").read().split(":")[1].strip(), "physical_cores": phys}

    def lat(fn, warm=10):
        for i in range(warm):
            fn(xs[i % n_img])
        t = []
        for i in range(reps):
            t0 = time.perf_counter()
            fn(xs[i % n_img])
            t.append(time.perf_counter() - t0)
        return {"median_ms": 1000 * float(np.median(t)), "p90_ms": 1000 * float(np.percentile(t, 90))}

    for name in MODELS:
        r = res[name] = {}
        for th in [4, phys]:
            s = session(name, "CPUExecutionProvider", th)
            r[f"onnx_cpu_{th}t"] = lat(lambda x: s.run(None, {"image": x}))
            torch.set_num_threads(th)
            from custom.export_production import PRODUCTION, load
            net = load(PRODUCTION[name])[0]
            with torch.inference_mode():
                r[f"torch_cpu_{th}t"] = lat(lambda x: net(torch.from_numpy(x)))
            del net

            def e2e(i, s=s):  # decode + resize + normalise (EvalDataset, as in training) + ONNX, one face
                return s.run(None, {"image": ds[i][0][None].numpy()})
            t = []
            for i in range(n_img):
                t0 = time.perf_counter()
                e2e(i)
                t.append(time.perf_counter() - t0)
            r[f"onnx_cpu_{th}t_end_to_end"] = {"median_ms": 1000 * float(np.median(t[10:]))}
            print(name, th, "threads", r[f"onnx_cpu_{th}t"], r[f"torch_cpu_{th}t"], r[f"onnx_cpu_{th}t_end_to_end"],
                  flush=True)
        g = session(name, "CUDAExecutionProvider")
        r["onnx_gpu_b1"] = lat(lambda x: g.run(None, {"image": x}))
        xb = np.concatenate(xs[:64])
        for _ in range(3):
            g.run(None, {"image": xb})
        t0 = time.perf_counter()
        for _ in range(10):
            g.run(None, {"image": xb})
        r["onnx_gpu_b64_img_per_s"] = 640 / (time.perf_counter() - t0)
        print(name, "GPU", r["onnx_gpu_b1"], f"{r['onnx_gpu_b64_img_per_s']:.0f} img/s", flush=True)
    (OUT / "speed.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--accuracy", action="store_true")
    ap.add_argument("--speed", action="store_true")
    a = ap.parse_args()
    if a.accuracy:
        accuracy()
    if a.speed:
        speed()
    os._exit(0)
