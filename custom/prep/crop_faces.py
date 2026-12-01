"""Detect + crop faces for the un-cropped, test-only sets: I (Replay subset), N (NUAA), W (wild videos).

Detector: OpenCV YuNet (stand-in for the paper's MTCNN). Crop: square, 1.2x the detected box, 224x224 JPEG.
Writes manifests/{I,N,W}.csv with split='test'.
"""
import argparse
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from custom.paths import CROPS, DATASETS, MANIFESTS
from custom.prep.crop_util import crop_square

YUNET = str(Path(__file__).resolve().parents[1] / "assets/face_detection_yunet_2023mar.onnx")
VIDEO_EXT = (".mp4", ".mov", ".3gp", ".avi")
_det = None


def detect(bgr):
    """Return (x,y,w,h) of the highest-scoring face or None."""
    global _det
    if _det is None:
        _det = cv2.FaceDetectorYN.create(YUNET, "", (320, 320), 0.6, 0.3, 5000)
    h, w = bgr.shape[:2]
    s = 640 / max(h, w) if max(h, w) > 640 else 1.0     # detect on a downscaled copy
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s != 1.0 else bgr
    _det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _det.detect(small)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3] * r[-1])
    return tuple(float(v) / s for v in f[:4])


def read_video_frames(path, n):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total <= 0:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        idx = np.linspace(0, len(frames) - 1, n).round().astype(int) if frames else []
        return [frames[i] for i in sorted(set(idx))]
    for i in sorted(set(np.linspace(min(6, total - 1), total - 1, n).round().astype(int))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    return frames


def process(job):
    """job = dict(src, kind, label, video_id, subject_id, out_dir, n_frames) -> list of rows"""
    src, out_dir = Path(job["src"]), Path(job["out_dir"])
    if job["kind"] == "video":
        frames = read_video_frames(src, job["n_frames"])
    else:
        im = cv2.imread(str(src))
        frames = [im] if im is not None else []
    rows = []
    for k, bgr in enumerate(frames):
        box = detect(bgr)
        if box is None:
            continue
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        out = out_dir / f"{job['stem']}_{k}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        crop_square(rgb, box, 1.2, 224).save(out, quality=95)
        rows.append(dict(path=str(out), label=job["label"], dataset=job["ds"], split="test",
                         subject_id=job["subject_id"], video_id=job["video_id"], source=job.get("source", "")))
    return rows, (None if rows else str(src))


def slug(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def jobs_replay():
    root = DATASETS / "kaggle/replay-attack-dataset/replay"
    for cls, lab in [("true", 1), ("false", 0)]:
        for f in sorted(os.listdir(root / cls)):
            stem = f.rsplit(".", 1)[0]
            cl = re.search(r"client(\d+)", f)
            yield dict(ds="I", src=root / cls / f, kind="image", label=lab, stem=stem,
                       video_id=f"I/{cls}/{stem}", subject_id=f"I_{cl.group(1) if cl else stem}",
                       out_dir=CROPS / "I" / cls)


def jobs_nuaa(frames_per_group=2):
    root = DATASETS / "kaggle2/nuaaaa/raw"
    groups = defaultdict(list)
    for cls, lab in [("ClientRaw", 1), ("ImposterRaw", 0)]:
        for dp, _, fs in os.walk(root / cls):
            for f in fs:
                if f.endswith(".jpg"):
                    groups[(cls, lab, f.rsplit("_", 1)[0])].append(os.path.join(dp, f))
    for (cls, lab, g), files in sorted(groups.items()):
        files.sort(key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
        pick = sorted({files[0], files[len(files) // 2]})[:frames_per_group]
        for i, p in enumerate(pick):
            yield dict(ds="N", src=p, kind="image", label=lab, stem=f"{g}_{i}",
                       video_id=f"N/{cls}/{g}", subject_id=f"N_{g.split('_')[0]}",
                       out_dir=CROPS / "N" / cls)


def jobs_wild(n_frames=4):
    k2 = DATASETS / "kaggle2"
    seen = set()
    # (a) tapakah68/anti-spoofing : live selfie/video + 3 attack types
    a = k2 / "anti-spoofing"
    for sub, lab in [("live_selfie", 1), ("live_video", 1), ("printouts", 0),
                     ("cut-out printouts", 0), ("replay", 0)]:
        for f in sorted(os.listdir(a / sub)):
            sid = f.split("__")[0].rsplit(".", 1)[0]
            seen.add((sid, sub))
            kind = "video" if f.lower().endswith(VIDEO_EXT) else "image"
            yield dict(ds="W", src=a / sub / f, kind=kind, label=lab, n_frames=n_frames,
                       stem=slug(f"{sub}_{sid}"), video_id=f"W/as/{sub}/{sid}", subject_id=f"W_{sid}",
                       out_dir=CROPS / "W/anti-spoofing", source=f"anti-spoofing/{sub}")
    # (b) trainingdatapro/anti-spoofing-live : selfie + video (all live); skip ids already in (a)
    b = k2 / "anti-spoofing-live/samples"
    for sid in sorted(os.listdir(b)):
        for f in sorted(os.listdir(b / sid)):
            sub = "live_selfie" if f.startswith("live_selfie") else "live_video"
            if (sid, sub) in seen:
                continue
            kind = "video" if f.lower().endswith(VIDEO_EXT) else "image"
            yield dict(ds="W", src=b / sid / f, kind=kind, label=1, n_frames=n_frames,
                       stem=slug(f"{sub}_{sid}"), video_id=f"W/asl/{sub}/{sid}", subject_id=f"W_{sid}",
                       out_dir=CROPS / "W/anti-spoofing-live", source=f"anti-spoofing-live/{sub}")
    # (c) real-vs-fake video classification (train+test, all used as test here)
    c = k2 / "real-vs-fake-anti-spoofing-video-classification"
    for sp in ["train", "test"]:
        for sub, lab in [("real_video", 1), ("attack", 0)]:
            for f in sorted(os.listdir(c / sp / sub)):
                stem = f.rsplit(".", 1)[0]
                yield dict(ds="W", src=c / sp / sub / f, kind="video", label=lab, n_frames=n_frames,
                           stem=f"{sp}_{sub}_{stem}", video_id=f"W/rvf/{sp}/{sub}/{stem}",
                           subject_id=f"W_rvf_{sp}_{stem}", out_dir=CROPS / "W/real-vs-fake",
                           source=f"real-vs-fake/{sub}")
    # (d) axon labs replay display sample
    d = k2 / "liveness-detection-real-and-display-attacks-5k/Axon Labs Replay Display sample"
    for sub, lab in [("Real", 1), ("Screen", 0)]:
        for dp, _, fs in os.walk(d / sub):
            for f in sorted(fs):
                kind = "video" if f.lower().endswith(VIDEO_EXT) else "image"
                stem = slug(f.rsplit(".", 1)[0])
                yield dict(ds="W", src=Path(dp) / f, kind=kind, label=lab, n_frames=n_frames,
                           stem=f"{sub}_{stem}", video_id=f"W/axon/{sub}/{stem}",
                           subject_id=f"W_axon_{stem}", out_dir=CROPS / "W/axon", source=f"axon/{sub}")


JOBS = dict(I=jobs_replay, N=jobs_nuaa, W=jobs_wild)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(JOBS))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        jobs = list(JOBS[ds]())
        rows, misses = [], []
        with ProcessPoolExecutor(args.workers) as ex:
            for r, miss in ex.map(process, jobs, chunksize=4):
                rows += r
                if miss:
                    misses.append(miss)
        df = pd.DataFrame(rows)
        df.to_csv(MANIFESTS / f"{ds}.csv", index=False)
        print(f"\n=== {ds}: {len(jobs)} sources -> {len(df)} crops, {df.video_id.nunique()} videos, "
              f"no-face: {len(misses)} {misses[:3]}")
        print(df.groupby("label").agg(frames=("path", "size"), videos=("video_id", "nunique")).to_string())


if __name__ == "__main__":
    main()
