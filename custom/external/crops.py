"""Re-crop faces at each outside model's own crop rule, for the datasets where the un-cropped frame exists.

  python -m custom.external.crops            # builds external/crops/<mode>/<dataset>/*.png (skips existing)

Native crops are possible for CA (CelebA-Spoof zip + its face boxes) and I / N / W (raw files + YuNet, the same
detector and frames as custom/prep/crop_faces.py). C / M / O / L / S and the real-world set only exist as
ready-made face crops, so outside models get those as they are ("off-spec crop").

Crop modes (each copied from the model's own inference code):
  mf2.7, mf4.0  MiniFASNet: box * scale, shrunk/shifted to stay inside the image, resized to 80x80 (not square)
  pad1.5        hairymax: square 1.5 * max(w,h), black padding outside the image, resized to 128
  shift1.6      haroonx02 ResNet-18: square 1.6 * max(w,h), shifted inside the image, bilinear resize to 128
"""
import hashlib
import io
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from custom.data import load_manifest
from custom.paths import FLIP_ROOT

EXT = FLIP_ROOT / "external"
CACHE = EXT / "crops"
NATIVE = ("CA", "I", "N", "W")
MODES = ("mf2.7", "mf4.0", "pad1.5", "shift1.6")


def cache_path(mode, ds, manifest_path):
    return CACHE / mode / ds / (hashlib.sha1(manifest_path.encode()).hexdigest()[:20] + ".png")


# ------------------------------------------------------------------ crop rules (box = x, y, w, h in pixels)
def crop_minifas(bgr, box, scale, out_w=80, out_h=80):
    """Silent-Face-Anti-Spoofing src/generate_patches.py CropImage (same arithmetic)."""
    src_h, src_w = bgr.shape[:2]
    x, y, box_w, box_h = [int(v) for v in box]
    box_w, box_h = max(box_w, 1), max(box_h, 1)
    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_w, new_h = box_w * scale, box_h * scale
    cx, cy = box_w / 2 + x, box_h / 2 + y
    l, t, r, b = cx - new_w / 2, cy - new_h / 2, cx + new_w / 2, cy + new_h / 2
    if l < 0:
        r -= l
        l = 0
    if t < 0:
        b -= t
        t = 0
    if r > src_w - 1:
        l -= r - src_w + 1
        r = src_w - 1
    if b > src_h - 1:
        t -= b - src_h + 1
        b = src_h - 1
    img = bgr[max(int(t), 0): int(b) + 1, max(int(l), 0): int(r) + 1]
    return cv2.resize(img, (out_w, out_h))


def resize_pad(img, size=128):
    """hairymax src/FaceAntiSpoofing.py preprocessing: keep the aspect ratio, pad to a square with black."""
    h, w = img.shape[:2]
    ratio = float(size) / max(h, w)
    sh, sw = int(h * ratio), int(w * ratio)
    img = cv2.resize(img, (sw, sh))
    dw, dh = size - sw, size - sh
    return cv2.copyMakeBorder(img, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT, value=[0, 0, 0])


def crop_pad(bgr, box, inc=1.5, size=128):
    """hairymax video_predict.py increased_crop (square, black padding), then its resize."""
    real_h, real_w = bgr.shape[:2]
    x, y, w, h = [int(v) for v in box]
    l = max(w, h)
    xc, yc = x + w / 2, y + h / 2
    x, y = int(xc - l * inc / 2), int(yc - l * inc / 2)
    x1, y1 = max(x, 0), max(y, 0)
    x2 = real_w if x + l * inc > real_w else x + int(l * inc)
    y2 = real_h if y + l * inc > real_h else y + int(l * inc)
    img = bgr[y1:y2, x1:x2]
    img = cv2.copyMakeBorder(img, y1 - y, max(int(l * inc - y2 + y), 0), x1 - x, max(int(l * inc) - x2 + x, 0),
                             cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return resize_pad(img, size)


def crop_shift(bgr, box, scale=1.6, size=128):
    """haroonx02 model card: square 1.6 * max(w,h) centred on the box, shifted back inside the image, bilinear."""
    H, W = bgr.shape[:2]
    x, y, w, h = box
    side = int(round(min(scale * max(w, h), H, W)))
    l = int(round(min(max(x + w / 2 - side / 2, 0), W - side)))
    t = int(round(min(max(y + h / 2 - side / 2, 0), H - side)))
    return cv2.resize(bgr[t:t + side, l:l + side], (size, size), interpolation=cv2.INTER_LINEAR)


def all_modes(bgr, box):
    return {"mf2.7": crop_minifas(bgr, box, 2.7), "mf4.0": crop_minifas(bgr, box, 4.0),
            "pad1.5": crop_pad(bgr, box), "shift1.6": crop_shift(bgr, box)}


# ------------------------------------------------------------------ where each manifest row came from
def sources_inw(ds, paths):
    """source file -> [(frame index k, manifest path)], using the job lists of custom/prep/crop_faces.py"""
    from custom.prep.crop_faces import JOBS
    jobs = {str(Path(j["out_dir"]) / j["stem"]): j for j in JOBS[ds]()}
    by_src = defaultdict(list)
    for p in paths:
        prefix, k = p[:-len(".jpg")].rsplit("_", 1)
        j = jobs[prefix]
        by_src[(str(j["src"]), j["kind"], j.get("n_frames", 1))].append((int(k), p))
    return [dict(ds=ds, src=s, kind=kind, n_frames=n, items=items) for (s, kind, n), items in by_src.items()]


def work_inw(job):
    from custom.prep.crop_faces import detect, read_video_frames
    if job["kind"] == "video":
        frames = read_video_frames(job["src"], job["n_frames"])
    else:
        frames = [cv2.imread(job["src"])]
    miss = []
    for k, p in job["items"]:
        if all(cache_path(m, job["ds"], p).exists() for m in MODES):
            continue
        bgr = frames[k] if k < len(frames) else None
        box = detect(bgr) if bgr is not None else None
        if box is None:
            miss.append(p)
            continue
        for m, img in all_modes(bgr, box).items():
            cv2.imwrite(str(cache_path(m, job["ds"], p)), img)
    return miss


_zip = None


def _init_zip():
    global _zip
    from custom.prep.chainzip import open_split_zip
    from custom.prep.extract_celeba import ZIP_DIR
    _zip = open_split_zip(str(ZIP_DIR))


def work_ca(p):
    from PIL import Image
    from custom.prep.extract_celeba import PREFIX
    if all(cache_path(m, "CA", p).exists() for m in MODES):
        return []
    split, subj, cls, stem = Path(p).parts[-4:]
    stem = stem.rsplit(".", 1)[0]
    base = f"{PREFIX}Data/{split}/{subj}/{cls}/{stem}"
    try:
        try:
            raw = _zip.read(base + ".jpg")
        except KeyError:
            raw = _zip.read(base + ".png")
        rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
        bb = _zip.read(base + "_BB.txt").split()
    except Exception:
        return [p]
    H, W = rgb.shape[:2]
    box = (float(bb[0]) * W / 224, float(bb[1]) * H / 224, float(bb[2]) * W / 224, float(bb[3]) * H / 224)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for m, img in all_modes(bgr, box).items():
        cv2.imwrite(str(cache_path(m, "CA", p)), img)
    return []


def build(datasets=NATIVE, workers=16):
    for ds in datasets:
        df = load_manifest(ds, ["dev", "test"])
        for m in MODES:
            (CACHE / m / ds).mkdir(parents=True, exist_ok=True)
        paths = df.path.tolist()
        miss = []
        if ds == "CA":
            with ProcessPoolExecutor(workers, initializer=_init_zip) as ex:
                for r in ex.map(work_ca, paths, chunksize=32):
                    miss += r
        else:
            with ProcessPoolExecutor(workers) as ex:
                for r in ex.map(work_inw, sources_inw(ds, paths), chunksize=2):
                    miss += r
        print(f"{ds}: {len(paths)} images, {len(miss)} without a native crop {miss[:2]}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    build()
