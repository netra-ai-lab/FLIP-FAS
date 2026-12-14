"""Outside (third-party) anti-spoofing models behind one interface, for custom.eval_external.

Each adapter states which crop modes it needs, how one image becomes its input, and returns P(real) per image.
Weights and cloned code live in external/ (git-ignored). Checkpoints are loaded with weights_only=True.

Mode "stored": the image as it is in our manifests (what our own models see).
Other modes (custom.external.crops): the model's own crop rule, available for CA / I / N / W.
"""
import importlib.util
import json
import sys

import cv2
import numpy as np
import onnxruntime as ort

ort.preload_dlls()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

from custom.data import MEAN, STD  # noqa: E402
from custom.external.crops import EXT, resize_pad  # noqa: E402
from custom.paths import FLIP_ROOT  # noqa: E402

SRC, WEIGHTS = EXT / "src", EXT / "weights"
_NORM = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def safe_load(path):
    """torch.load without code execution; only the numpy scalar types old checkpoints carry are allowed."""
    allow = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np._core.multiarray.scalar, np.dtype,
             *{type(np.dtype(t)) for t in ("float64", "float32", "int64")}]
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location="cpu", weights_only=True)


def ort_session(path, provider="CUDAExecutionProvider", threads=None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if threads:
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), so, providers=[provider])


def ours_224(bgr):
    """Exactly custom.data.EvalDataset: RGB, PIL resize to 224 (bicubic), ImageNet normalisation."""
    return _NORM(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((224, 224)))


class Adapter:
    name = ""
    modes = ("stored",)
    trained_on = ()           # our dataset codes the weights were trained on (leak flag)
    shipped_thr = 0.5         # accept as real if P(real) >= shipped_thr (the model's own published rule)
    note = ""
    params_m = None

    def tf(self, mode, bgr, native):
        raise NotImplementedError

    def p_real(self, batch):  # batch: {mode: tensor [B, ...]} -> np.ndarray [B]
        raise NotImplementedError

    def to(self, device):     # device: "cuda" or "cpu"
        self.device = device
        return self


# ------------------------------------------------------------------ MiniFASNet (Silent-Face-Anti-Spoofing)
class MiniFAS(Adapter):
    """Fusion of the two released models (as test.py): mean of their 3-class softmax, class 1 = real face.
    Input: BGR, values 0-255 (their ToTensor does not divide by 255), 80x80."""
    name, modes = "MiniFASNet", ("mf2.7", "mf4.0")
    note = "Silent-Face-Anti-Spoofing, Apache-2.0; training data not published; crops 2.7x and 4x the face box"
    FILES = {"mf2.7": ("2.7_80x80_MiniFASNetV2.pth", "MiniFASNetV2"),
             "mf4.0": ("4_0_0_80x80_MiniFASNetV1SE.pth", "MiniFASNetV1SE")}

    def __init__(self):
        repo = SRC / "Silent-Face-Anti-Spoofing"
        spec = importlib.util.spec_from_file_location("ext_minifasnet", repo / "src/model_lib/MiniFASNet.py")
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        self.nets = {}
        for mode, (f, kind) in self.FILES.items():
            net = getattr(lib, kind)(conv6_kernel=(5, 5))  # (80 + 15) // 16
            sd = safe_load(repo / "resources/anti_spoof_models" / f)
            net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
            self.nets[mode] = net.eval()
        self.params_m = sum(p.numel() for n in self.nets.values() for p in n.parameters()) / 1e6

    def to(self, device):
        self.nets = {m: n.to(device) for m, n in self.nets.items()}
        return super().to(device)

    def tf(self, mode, bgr, native):
        if not native or bgr.shape[:2] != (80, 80):
            bgr = cv2.resize(bgr, (80, 80))
        return torch.from_numpy(np.ascontiguousarray(bgr.transpose(2, 0, 1))).float()

    @torch.no_grad()
    def p_real(self, batch):
        p = sum(F.softmax(self.nets[m](batch[m].to(self.device)), 1) for m in self.modes) / len(self.modes)
        return p[:, 1].float().cpu().numpy()


# ------------------------------------------------------------------ hairymax/Face-AntiSpoofing (CelebA-Spoof)
class Hairymax(Adapter):
    """ONNX, RGB / 255, 128x128, softmax, class 0 = real. The file has a fixed batch of 1."""
    modes, trained_on = ("pad1.5",), ("CA",)

    def __init__(self, variant):
        self.name = f"hairymax_{variant}"
        self.path = SRC / "Face-AntiSpoofing/saved_models" / f"AntiSpoofing_{variant}_1.5_128.onnx"
        self.note = f"hairymax/Face-AntiSpoofing {variant}; MiniFASNet-style net trained on CelebA-Spoof; crop 1.5x"
        self.params_m = self.path.stat().st_size / 4e6

    def to(self, device, threads=None):
        self.sess = ort_session(self.path, "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider",
                                threads)
        self.inp = self.sess.get_inputs()[0].name
        return super().to(device)

    def tf(self, mode, bgr, native):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if not native or rgb.shape[:2] != (128, 128):
            rgb = resize_pad(rgb, 128)
        return torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)

    def p_real(self, batch):
        x = batch["pad1.5"].numpy()
        out = np.concatenate([self.sess.run(None, {self.inp: x[i:i + 1]})[0] for i in range(len(x))])
        e = np.exp(out - out.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, 0]


# ------------------------------------------------------------------ haroonx02/face-antispoofing-resnet18
class HaroonResNet18(Adapter):
    """ONNX, NHWC RGB 0-255, 128x128; normalisation and softmax are inside the graph; output [P(live), P(spoof)]."""
    name, modes, trained_on = "resnet18_celeba", ("shift1.6",), ("CA",)
    note = "HF haroonx02/face-antispoofing-resnet18; ~5 % of CelebA-Spoof; crop 1.6x; non-commercial licence"

    def __init__(self):
        d = WEIGHTS / "face-antispoofing-resnet18/onnx"
        self.path = d / "spoof_resnet18_s1.6_fp16.onnx"
        self.shipped_thr = 1.0 - json.loads((d / "spoof_resnet18_s1.6.json").read_text())["threshold"]
        self.params_m = 11.2

    def to(self, device, threads=None):
        self.sess = ort_session(self.path, "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider",
                                threads)
        return super().to(device)

    def tf(self, mode, bgr, native):
        if not native or bgr.shape[:2] != (128, 128):
            bgr = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32))

    def p_real(self, batch):
        return self.sess.run(None, {"crop": batch["shift1.6"].numpy()})[0][:, 0]


# ------------------------------------------------------------------ hoangnguyenduc3009/face-liveness-vit
class TinyViT(Adapter):
    """2-layer ViT (d=128) trained from scratch on CelebA-Spoof intra-test; class 1 = spoof.
    The card's README transform has a grayscale step, its inference.py and config do not: both are scored."""
    trained_on = ("CA",)

    def __init__(self, gray):
        self.name = "tinyvit_celeba_gray" if gray else "tinyvit_celeba"
        d = WEIGHTS / "face-liveness-vit"
        spec = importlib.util.spec_from_file_location("ext_liveness_vit", d / "inference.py")
        lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        ck = safe_load(d / "model.pt")
        mc = ck["cfg"]["model"]
        self.net = lib.LivenessViT(mc["image_size"], mc["patch_size"], mc["d_model"], mc["nhead"], mc["num_layers"],
                                   2, dropout=mc["drop_rate"])
        # the published inference.py names the encoder differently from the checkpoint it ships with
        self.net.load_state_dict({k.replace("encoder.transformer_encoder.", "encoder.encoder."): v
                                  for k, v in ck["model"].items()})
        self.net.eval()
        self.shipped_thr = 1.0 - float(ck["threshold"])
        self.params_m = sum(p.numel() for p in self.net.parameters()) / 1e6
        steps = [T.Resize(256), T.CenterCrop(224)] + ([T.Grayscale(3)] if gray else []) + [T.ToTensor(),
                                                                                         T.Normalize(MEAN, STD)]
        self.t = T.Compose(steps)
        self.note = ("HF hoangnguyenduc3009/face-liveness-vit, Apache-2.0; CelebA-Spoof; expected crop not documented"
                     + ("; README transform (grayscale)" if gray else "; inference.py transform"))

    def to(self, device):
        self.net.to(device)
        return super().to(device)

    def tf(self, mode, bgr, native):
        return self.t(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    @torch.no_grad()
    def p_real(self, batch):
        return F.softmax(self.net(batch["stored"].to(self.device)).float(), 1)[:, 0].cpu().numpy()


# ------------------------------------------------------------------ official FLIP-MCL checkpoints (paper authors)
class FlipOfficial(Adapter):
    """docs/model_zoo.md, MCIO 0-shot. Same architecture as custom.model.FlipMCL, so that class runs it."""
    LEFT = {"casia": "C", "msu": "M", "replay": "I", "oulu": "O"}

    def __init__(self, left):
        from custom.model import FlipMCL
        self.name = f"flip_official_no{self.LEFT[left]}"
        self.trained_on = tuple(sorted(set("CMIO") - {self.LEFT[left]})) + ("CA",)
        self.note = (f"FLIP-MCL paper checkpoint, MCIO 0-shot, {self.LEFT[left]} left out "
                     "(trained on the other three + CelebA-Spoof)")
        ck = safe_load(WEIGHTS / "flip_official" / f"{left}_flip_mcl.pth.tar")
        self.net = FlipMCL()
        missing, unexpected = self.net.load_state_dict(ck["state_dict"], strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        self.net.eval()
        self.params_m = sum(p.numel() for p in self.net.model.parameters()) / 1e6

    def to(self, device):
        self.net.to(device)
        return super().to(device)

    def tf(self, mode, bgr, native):
        return ours_224(bgr)

    @torch.no_grad()
    def p_real(self, batch):
        return F.softmax(self.net.forward_eval(batch["stored"].to(self.device)).float(), 1)[:, 1].cpu().numpy()


# ------------------------------------------------------------------ MVP-FAS (ICCV 2025), Protocol 1 checkpoints
class MVPFAS(Adapter):
    """CLIP ViT-B/16 + multi-view slot attention. Their test.py: RGB, ImageNet normalisation, 224, real = last class."""

    def __init__(self, left):
        repo = str(SRC / "MVP-FAS")
        if repo not in sys.path:
            sys.path.insert(0, repo)  # its modules import `models.*` and `utils.visualization`
        from models.MVP_FAS import mspt
        self.name = f"mvpfas_no{left}"
        self.trained_on = tuple(sorted(set("CMIO") - {left}))
        self.note = f"MVP-FAS (ICCV 2025) Protocol 1 checkpoint, {left} left out; no licence file, evaluation only"
        ck = safe_load(WEIGHTS / "mvp_fas/protocol1" / f"MVP_FAS_P1_{left}.pth")
        self.net = mspt(None)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["state_dict"].items()}
        own = self.net.state_dict()
        missing = [k for k in own if k not in sd]
        assert not missing, missing[:5]
        self.net.load_state_dict({k: v for k, v in sd.items() if k in own})
        self.net.float().eval()
        self.params_m = sum(p.numel() for p in self.net.parameters()) / 1e6

    def to(self, device):
        self.net.to(device)
        return super().to(device)

    def tf(self, mode, bgr, native):
        return ours_224(bgr)

    @torch.no_grad()
    def p_real(self, batch):
        out = self.net(batch["stored"].to(self.device))["similarity"]
        return F.softmax(out.float(), -1)[:, -1].cpu().numpy()


# ------------------------------------------------------------------ our own frozen ONNX models (harness self-test)
class OursOnnx(Adapter):
    def __init__(self, which):
        self.name = f"ours_{which}"
        self.dir = FLIP_ROOT / "deploy" / which
        self.shipped_thr = json.loads((self.dir / "model.json").read_text())["threshold"]
        self.note = f"our frozen production {which} (deploy/{which}/model.onnx)"

    def to(self, device, threads=None):
        self.sess = ort_session(self.dir / "model.onnx",
                                "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider", threads)
        return super().to(device)

    def tf(self, mode, bgr, native):
        return ours_224(bgr)

    def p_real(self, batch):
        return self.sess.run(None, {"image": batch["stored"].numpy()})[0]


class OursTorch(Adapter):
    """One of our own training runs (runs/<run>/best.pth), scored like custom.evaluate.predict (bf16 autocast)."""
    trained_on = ("C", "M", "O", "L", "S", "CA")

    def __init__(self, run, name, note):
        import torch
        from custom.model import build_model
        from custom.paths import RUNS
        self.name, self.note = name, note
        ck = torch.load(RUNS / run / "best.pth", map_location="cpu", weights_only=False)   # our own checkpoint
        self.net = build_model(ck["cfg"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.shipped_thr = float(ck["dev_thr"])
        self.params_m = None

    def to(self, device):
        self.net.to(device)
        return super().to(device)

    def tf(self, mode, bgr, native):
        return ours_224(bgr)

    def p_real(self, batch):
        import torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            logits = self.net.forward_eval(batch["stored"].to(self.device))
        return torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()


REGISTRY = {
    "ours_new_FLIP": lambda: OursTorch("Production/production_fp32_i1500/seed0", "ours_new_FLIP",
                                       "our FLIP, full precision, 1500 iterations, seed 0 (E8b)"),
    "MiniFASNet": MiniFAS,
    "hairymax_bin": lambda: Hairymax("bin"),
    "hairymax_print-replay": lambda: Hairymax("print-replay"),
    "resnet18_celeba": HaroonResNet18,
    "tinyvit_celeba": lambda: TinyViT(False),
    "tinyvit_celeba_gray": lambda: TinyViT(True),
    "flip_official_noC": lambda: FlipOfficial("casia"),
    "flip_official_noM": lambda: FlipOfficial("msu"),
    "flip_official_noI": lambda: FlipOfficial("replay"),
    "flip_official_noO": lambda: FlipOfficial("oulu"),
    "mvpfas_noC": lambda: MVPFAS("C"),
    "mvpfas_noM": lambda: MVPFAS("M"),
    "mvpfas_noI": lambda: MVPFAS("I"),
    "mvpfas_noO": lambda: MVPFAS("O"),
    "ours_DINOv2": lambda: OursOnnx("DINOv2"),
    "ours_FLIP": lambda: OursOnnx("FLIP"),
}
