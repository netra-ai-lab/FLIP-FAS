"""Build CSV manifests for the pre-cropped datasets C, M, O, L, S.

Columns: path,label,dataset,split,subject_id,video_id     (label: 1=real, 0=spoof, as in FLIP)

Frame sampling (per video):
  train      -> up to TRAIN_FRAMES (30) evenly spaced frames
  dev/test   -> 2 frames, FLIP style: frame[6] and frame[6 + n//2]
"""
import argparse
import os
import random
import re
from collections import defaultdict

import pandas as pd

from custom.paths import DATASETS, MANIFESTS

TRAIN_FRAMES = 30
DEV_FRAC = 0.15
SEED = 1234


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def pick_frames(frames, split):
    frames = sorted(frames, key=natural_key)
    n = len(frames)
    if split == "train":
        if n <= TRAIN_FRAMES:
            return frames
        idx = [round(i * (n - 1) / (TRAIN_FRAMES - 1)) for i in range(TRAIN_FRAMES)]
        return [frames[i] for i in sorted(set(idx))]
    if n > 6 + n // 2:
        return [frames[6], frames[6 + n // 2]]
    return sorted({frames[0], frames[n // 2]}, key=natural_key)


def carve_dev(rows, frac=DEV_FRAC, seed=SEED):
    """Move ~frac of train subjects into a dev split (subject-disjoint)."""
    subs = sorted({r["subject_id"] for r in rows if r["split"] == "train"})
    rng = random.Random(seed)
    rng.shuffle(subs)
    k = max(2, round(len(subs) * frac))
    dev = set(subs[:k])
    for r in rows:
        if r["split"] == "train" and r["subject_id"] in dev:
            r["split"] = "dev"
    return rows


def videos_to_rows(videos, ds):
    """videos: dict video_id -> dict(split,label,subject,frames=[abs paths])"""
    rows = []
    for vid, v in videos.items():
        for p in pick_frames(v["frames"], v["split"]):
            rows.append(dict(path=p, label=v["label"], dataset=ds, split=v["split"],
                             subject_id=v["subject"], video_id=vid))
    return rows


# --------------------------------------------------------------------------- C
def build_casia():
    root = DATASETS / "kaggle/casia-fasd/casia-fasd"
    videos = defaultdict(lambda: dict(frames=[]))
    pat = re.compile(r"^s(\d+)v(.+)f(\d+)\.png$")  # skips the fs*/bs* pre-augmented copies
    for split in ["train", "test"]:
        for cls in ["live", "spoof"]:
            d = root / split / cls
            for f in os.listdir(d):
                m = pat.match(f)
                if not m:
                    continue
                subj, v = m.group(1), m.group(2)
                vid = f"C/{split}/{cls}/s{subj}v{v}"
                videos[vid].update(split=split, label=int(cls == "live"), subject=f"C_{split}_{subj}")
                videos[vid]["frames"].append(str(d / f))
    return carve_dev(videos_to_rows(videos, "C"))


# --------------------------------------------------------------------------- M
def build_msu():
    root = DATASETS / "kaggle/msu-mfsd-processed-into-frames/processed"
    videos = {}
    for split in ["train", "test"]:
        for cls in ["real", "attack"]:
            for vname in os.listdir(root / split / cls):
                vd = root / split / cls / vname
                client = re.search(r"client(\d+)", vname).group(1)
                frames = [str(vd / f) for f in os.listdir(vd) if f.endswith(".png")]
                if frames:
                    videos[f"M/{vname}"] = dict(split=split, label=int(cls == "real"),
                                                subject=f"M_{client}", frames=frames)
    return carve_dev(videos_to_rows(videos, "M"))


# --------------------------------------------------------------------------- O
def build_oulu():
    root = DATASETS / "kaggle/oulu-npu-w-depth/processed_3ddfa"
    smap = {"Train_files": "train", "Dev_files": "dev", "Test_files": "test"}
    videos = {}
    for sd, split in smap.items():
        for cls in os.listdir(root / sd):
            for vname in os.listdir(root / sd / cls):
                vd = root / sd / cls / vname
                frames = [str(vd / f) for f in os.listdir(vd)
                          if f.endswith(".jpg") and "_depth" not in f]
                if not frames:
                    continue
                phone, sess, user, typ = vname.split("_")
                videos[f"O/{vname}"] = dict(split=split, label=int(typ == "1"),
                                            subject=f"O_{user}", frames=frames)
    return videos_to_rows(videos, "O")


# --------------------------------------------------------------------------- L
def build_lcc():
    root = DATASETS / "kaggle2/lcc-fasd/LCC_FASD"
    smap = {"LCC_FASD_training": "train", "LCC_FASD_development": "dev", "LCC_FASD_evaluation": "test"}
    videos = {}
    for sd, split in smap.items():
        for cls in ["real", "spoof"]:
            d = root / sd / cls
            for f in os.listdir(d):
                stem = f.rsplit(".", 1)[0]
                m = re.match(r"^(.*_id\d+_s\d+)_\d+$", stem)
                vstem = m.group(1) if m else stem          # eval split: one image = one "video"
                sm = re.search(r"_id(\d+)", stem)
                subj = f"L_{split}_{sm.group(1)}" if sm else f"L_{split}_{stem}"
                vid = f"L/{split}/{cls}/{vstem}"
                v = videos.setdefault(vid, dict(split=split, label=int(cls == "real"),
                                                subject=subj, frames=[]))
                v["frames"].append(str(d / f))
    return videos_to_rows(videos, "L")


# --------------------------------------------------------------------------- S
def build_siw():
    """Kaggle SiW split shares subjects across train/val/test -> pool and re-split by subject."""
    root = DATASETS / "kaggle/anti-spoofing-siw-dataset/SiW"
    videos = {}
    for sp in ["train", "val", "test"]:
        for cls in ["real", "spoof"]:
            d = root / sp / cls
            for f in os.listdir(d):
                m = re.match(r"^(live|spoof)_(\d+)-([\d-]+)_(\d+)\.jpg$", f)
                if not m:
                    continue
                vid = f"S/{m.group(1)}_{m.group(2)}-{m.group(3)}"
                v = videos.setdefault(vid, dict(split=None, label=int(cls == "real"),
                                                subject=f"S_{m.group(2)}", frames=[]))
                v["frames"].append(str(d / f))
    subs = sorted({v["subject"] for v in videos.values()})
    rng = random.Random(SEED)
    rng.shuffle(subs)
    n = len(subs)
    test = set(subs[: round(n * 0.2)])
    dev = set(subs[round(n * 0.2): round(n * 0.35)])
    for v in videos.values():
        v["split"] = "test" if v["subject"] in test else "dev" if v["subject"] in dev else "train"
    return videos_to_rows(videos, "S")


BUILDERS = dict(C=build_casia, M=build_msu, O=build_oulu, L=build_lcc, S=build_siw)


def check_and_summarise(df, ds):
    print(f"\n=== {ds}: {len(df)} frames, {df.video_id.nunique()} videos")
    print(df.groupby(["split", "label"]).agg(frames=("path", "size"), videos=("video_id", "nunique"),
                                             subjects=("subject_id", "nunique")).to_string())
    by = {s: set(g.subject_id) for s, g in df.groupby("split")}
    for a in by:
        for b in by:
            if a < b and by[a] & by[b]:
                raise AssertionError(f"{ds}: subject overlap between {a} and {b}: {sorted(by[a] & by[b])[:5]}")
    missing = [p for p in df.path.sample(min(200, len(df)), random_state=0) if not os.path.exists(p)]
    assert not missing, missing[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(BUILDERS))
    args = ap.parse_args()
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        df = pd.DataFrame(BUILDERS[ds]())
        check_and_summarise(df, ds)
        df.to_csv(MANIFESTS / f"{ds}.csv", index=False)
    print("\nwrote manifests to", MANIFESTS)


if __name__ == "__main__":
    main()
