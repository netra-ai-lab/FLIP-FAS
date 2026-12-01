"""Extract a subject-balanced subset of CelebA-Spoof straight from the split zip, crop faces with the
provided RetinaFace boxes, resize to 224 and save as JPEG. Writes manifests/CA.csv.

Splits: official train -> train (+ ~5% of train subjects carved out as dev); official test -> test.
"""
import argparse
import io
import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool

import pandas as pd
from PIL import Image

from custom.paths import CROPS, DATASETS, MANIFESTS
from custom.prep.chainzip import open_split_zip
from custom.prep.crop_util import crop_square

ZIP_DIR = DATASETS / "hf/CelebA-Spoof_namkuner/data"
PREFIX = "CelebA_Spoof_/CelebA_Spoof/"
OUT = CROPS / "CA"
SPOOF_TYPES = {0: "live", 1: "photo", 2: "poster", 3: "a4", 4: "face_mask", 5: "upper_body_mask",
               6: "region_mask", 7: "pc", 8: "pad", 9: "phone", 10: "3d_mask"}

_zip = None


def _init():
    global _zip
    _zip = open_split_zip(str(ZIP_DIR))


def _work(item):
    name, out_path = item
    if os.path.exists(out_path):
        return out_path, None
    try:
        img = Image.open(io.BytesIO(_zip.read(name))).convert("RGB")
        bb = _zip.read(name.rsplit(".", 1)[0] + "_BB.txt").split()
        W, H = img.size
        x, y, w, h = (float(bb[0]) * W / 224, float(bb[1]) * H / 224,
                      float(bb[2]) * W / 224, float(bb[3]) * H / 224)
        if w < 8 or h < 8:
            return out_path, "tiny_bbox"
        face = crop_square(img, (x, y, w, h), scale=1.2, size=224)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        face.save(out_path, quality=95)
        return out_path, None
    except Exception as e:  # missing bbox or corrupt image
        return out_path, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_subject_train", type=int, default=4)
    ap.add_argument("--per_subject_test", type=int, default=4)
    ap.add_argument("--dev_frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    z = open_split_zip(str(ZIP_DIR))
    names = set(z.namelist())
    labels = {}
    for split in ["train", "test"]:
        meta = json.loads(z.read(PREFIX + f"metas/protocol1/{split}_label.json"))
        for k, v in meta.items():
            labels[k] = v[40]  # spoof type
    z.close()

    groups = defaultdict(list)  # (split, subject, cls) -> [names]
    for n in names:
        if not n.startswith(PREFIX + "Data/") or not n.endswith((".jpg", ".png")):
            continue
        _, split, subj, cls, _ = n[len(PREFIX):].split("/")
        if n.rsplit(".", 1)[0] + "_BB.txt" in names:
            groups[(split, subj, cls)].append(n)

    rng = random.Random(args.seed)
    train_subj = sorted({s for (sp, s, _) in groups if sp == "train"})
    rng.shuffle(train_subj)
    dev_subj = set(train_subj[: int(len(train_subj) * args.dev_frac)])

    rows, jobs = [], []
    for (split, subj, cls), lst in sorted(groups.items()):
        lst = sorted(lst)
        k = args.per_subject_train if split == "train" else args.per_subject_test
        pick = rng.sample(lst, min(k, len(lst)))
        out_split = "dev" if (split == "train" and subj in dev_subj) else split
        for n in pick:
            stem = os.path.basename(n).rsplit(".", 1)[0]
            out = str(OUT / split / subj / cls / f"{stem}.jpg")
            jobs.append((n, out))
            key = n[len(PREFIX):]
            rows.append(dict(path=out, label=int(cls == "live"), dataset="CA", split=out_split,
                             subject_id=f"CA_{subj}", video_id=f"CA/{split}/{subj}/{cls}/{stem}",
                             attack_type=SPOOF_TYPES.get(labels.get(key, -1), "unknown")))
    print(f"extracting {len(jobs)} images with {args.workers} workers")

    failed = {}
    with Pool(args.workers, initializer=_init) as pool:
        for i, (out, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=64)):
            if err:
                failed[out] = err
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)}  failed={len(failed)}", flush=True)

    df = pd.DataFrame(rows)
    df = df[~df.path.isin(failed)]
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFESTS / "CA.csv", index=False)
    print(f"failed: {len(failed)}", list(failed.items())[:5])
    print(df.groupby(["split", "label"]).size().to_string())
    print(df.groupby(["split", "attack_type"]).size().to_string())


if __name__ == "__main__":
    main()
