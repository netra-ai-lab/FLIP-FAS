"""E8c: rebuild every face crop with the official FLIP / SSDG geometry (landmark-aligned "chips").

  python -m custom.prep.align_faces [--datasets C M ...] [--pad 0.37]

The official MCIO data was cropped with MTCNN's extract_image_chips: a similarity transform fitted on the five
landmarks (eyes, nose, mouth corners), the eye centre placed at (0.5, 0.4) of the chip, and a padding that leaves
background around the face (the paper's figures match padding 0.37: eye distance ~0.31 of the image side; our
stored crops are tighter, ~0.45). Out-of-image areas are black, as in the original.
Landmarks: OpenCV YuNet (same detector as the rest of the pipeline).

Source of the pixels:
  CA            original CelebA-Spoof image from the split zip (real background)
  I, N, W       original frame / photo (real background)
  C, M, O, L, S only ready-made crops exist, so the chip is cut from the stored crop and the missing surround is
                black (for real and attack alike)
No landmarks -> the stored crop is scaled to the same face size without rotation (counted in the summary).

Output: datasets/processed/aligned_p<pad>/<ds>/<sha1>.jpg and manifests_aligned_p<pad>/<ds>.csv (same rows and
columns as manifests/<ds>.csv, new `path`). Train on it with the config key  manifests: manifests_aligned_p037
"""
import argparse
import hashlib
import io
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from custom.paths import MANIFESTS, PROCESSED

MEAN_X = np.array([0.224152, 0.75610125, 0.490127, 0.254149, 0.726104])
MEAN_Y = np.array([0.2119465, 0.2119465, 0.628106, 0.780233, 0.780233])
SIZE = 224
STORED_FILL = 0.9          # typical face-box share of a stored crop (measured 0.8-1.05), for the no-landmark fallback
_det = None


def detect_lm(bgr, near=None):
    """YuNet -> (box xywh, 5x2 landmarks: image-left eye, image-right eye, nose, mouth left, mouth right) or None.
    near=(cx, cy): pick the face closest to that point instead of the best-scoring one."""
    global _det
    if _det is None:
        from custom.prep.crop_faces import YUNET
        _det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.6, 0.3, 5000)
    h, w = bgr.shape[:2]
    s = 640 / max(h, w) if max(h, w) > 640 else (2.0 if max(h, w) < 160 else 1.0)   # tiny crops: detect on 2x
    small = cv2.resize(bgr, (max(int(w * s), 1), max(int(h * s), 1))) if s != 1.0 else bgr


    _det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _det.detect(small)
    if faces is None or len(faces) == 0:
        return None
    if near is None:
        f = max(faces, key=lambda r: r[2] * r[3] * r[-1])
    else:
        f = min(faces, key=lambda r: (r[0] + r[2] / 2 - near[0] * s) ** 2 + (r[1] + r[3] / 2 - near[1] * s) ** 2)
    return np.asarray(f[:4], float) / s, np.asarray(f[4:14], float).reshape(5, 2) / s


def similarity(src, dst):
    """Least-squares similarity (a, b, tx, ty) with x' = a x - b y + tx, y' = b x + a y + ty."""
    A = np.zeros((10, 4))
    A[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(5), np.zeros(5)]
    A[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(5), np.ones(5)]
    return np.linalg.lstsq(A, dst.reshape(-1), rcond=None)[0]


def warp(bgr, M, size):
    sc = float(np.hypot(M[0, 0], M[0, 1]))
    if sc < 0.5:  # large source image: shrink with area averaging first so the warp does not alias
        f = min(1.0, 2 * sc)
        bgr = cv2.resize(bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        M = M.copy()
        M[:, :2] /= f
    return cv2.warpAffine(bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def chip(bgr, pts, pad=0.37, size=SIZE):
    """mxnet_mtcnn_face_detection extract_image_chips(img, points, size, pad), same arithmetic."""
    to = np.c_[(pad + MEAN_X) / (2 * pad + 1) * size, (pad + MEAN_Y) / (2 * pad + 1) * size]
    a, b, _, _ = similarity(pts, to)
    scale, angle = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))
    cx, cy = (pts[0] + pts[1]) / 2
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), -angle, scale)
    M[0, 2] += 0.5 * size - cx
    M[1, 2] += 0.4 * size - cy
    return warp(bgr, M, size)


def chip_from_box(bgr, box, pad=0.37, size=SIZE):
    """No landmarks: same face size as chip() for an upright face (eye distance ~0.42 of the box side)."""
    x, y, w, h = box
    eye = 0.42 * max(w, h)
    scale = (MEAN_X[1] - MEAN_X[0]) / (2 * pad + 1) * size / eye
    M = np.array([[scale, 0, 0.5 * size - scale * (x + w / 2)], [0, scale, 0.47 * size - scale * (y + h / 2)]])
    return warp(bgr, M, size)


def out_path(root, ds, p):
    return str(root / ds / (hashlib.sha1(p.encode()).hexdigest()[:20] + ".jpg"))


def save(img, dst):
    cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def align_any(bgr, pad, near=None, box=None):
    """-> (chip, how) with how in {'lm', 'box', 'whole'}."""
    d = detect_lm(bgr, near)
    if d is not None:
        return chip(bgr, d[1], pad), "lm"
    if box is not None:
        return chip_from_box(bgr, box, pad), "box"
    H, W = bgr.shape[:2]
    s = STORED_FILL * min(H, W)
    return chip_from_box(bgr, ((W - s) / 2, (H - s) / 2, s, s), pad), "whole"


# ------------------------------------------------------------------ workers
def work_stored(a):
    p, dst, pad = a
    if os.path.exists(dst):
        return "skip"
    bgr = cv2.imread(p)
    if bgr is None:
        return "unreadable"
    img, how = align_any(bgr, pad)
    save(img, dst)
    return how


def work_inw(a):
    job, root, pad = a
    from custom.prep.crop_faces import read_video_frames
    todo = [(k, p) for k, p in job["items"] if not os.path.exists(out_path(root, job["ds"], p))]
    if not todo:
        return ["skip"] * len(job["items"])
    frames = read_video_frames(job["src"], job["n_frames"]) if job["kind"] == "video" else [cv2.imread(job["src"])]
    res = []
    for k, p in todo:
        bgr = frames[k] if k < len(frames) else None
        if bgr is None:                                     # should not happen: fall back to the stored crop
            res.append(work_stored((p, out_path(root, job["ds"], p), pad)) + "(stored)")
            continue
        d = detect_lm(bgr)
        if d is None:
            res.append(work_stored((p, out_path(root, job["ds"], p), pad)) + "(stored)")
            continue
        save(chip(bgr, d[1], pad), out_path(root, job["ds"], p))
        res.append("lm")
    return res


_zip = None


def _init_zip():
    global _zip
    from custom.prep.chainzip import open_split_zip
    from custom.prep.extract_celeba import ZIP_DIR
    _zip = open_split_zip(str(ZIP_DIR))


def work_ca(a):
    p, dst, pad = a
    if os.path.exists(dst):
        return "skip"
    from PIL import Image
    from custom.prep.extract_celeba import PREFIX
    split, subj, cls, stem = Path(p).parts[-4:]
    base = f"{PREFIX}Data/{split}/{subj}/{cls}/{stem.rsplit('.', 1)[0]}"
    try:
        try:
            raw = _zip.read(base + ".jpg")
        except KeyError:
            raw = _zip.read(base + ".png")
        bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw)).convert("RGB")), cv2.COLOR_RGB2BGR)
        bb = _zip.read(base + "_BB.txt").split()
    except Exception:
        return work_stored((p, dst, pad)) + "(stored)"
    H, W = bgr.shape[:2]
    box = (float(bb[0]) * W / 224, float(bb[1]) * H / 224, float(bb[2]) * W / 224, float(bb[3]) * H / 224)
    # detect inside a window around the annotated box so the right face is found at a usable resolution
    side = 2.2 * max(box[2], box[3])
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    l, t = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    r, b = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
    d = detect_lm(bgr[t:b, l:r], near=(cx - l, cy - t)) if r - l > 16 and b - t > 16 else None
    if d is not None and abs(d[0][0] + d[0][2] / 2 + l - cx) < box[2] and abs(d[0][1] + d[0][3] / 2 + t - cy) < box[3]:
        save(chip(bgr, d[1] + [l, t], pad), dst)
        return "lm"
    save(chip_from_box(bgr, box, pad), dst)
    return "box"


def build(ds, pad, workers):
    from collections import Counter
    tag = f"p{int(round(pad * 100)):03d}"
    root, mdir = PROCESSED / f"aligned_{tag}", PROCESSED / f"manifests_aligned_{tag}"
    (root / ds).mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFESTS / f"{ds}.csv")
    paths = df.path.tolist()
    if ds == "CA":
        with ProcessPoolExecutor(workers, initializer=_init_zip) as ex:
            res = list(ex.map(work_ca, [(p, out_path(root, ds, p), pad) for p in paths], chunksize=64))
    elif ds in ("I", "N", "W"):
        from custom.external.crops import sources_inw
        with ProcessPoolExecutor(workers) as ex:
            res = sum(ex.map(work_inw, [(j, root, pad) for j in sources_inw(ds, paths)], chunksize=2), [])
    else:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(work_stored, [(p, out_path(root, ds, p), pad) for p in paths], chunksize=64))
    new = [out_path(root, ds, p) for p in paths]
    ok = np.array([os.path.exists(n) for n in new])
    df.assign(path=new)[ok].to_csv(mdir / f"{ds}.csv", index=False)
    print(f"{ds}: {len(paths)} rows, {int(ok.sum())} written; how: {dict(Counter(res))}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["I", "N", "W", "C", "M", "S", "L", "O", "CA"])
    ap.add_argument("--pad", type=float, default=0.37)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    for ds in args.datasets:
        build(ds, args.pad, args.workers)
