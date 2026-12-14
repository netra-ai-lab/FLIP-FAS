"""Is the real-world comparison driven by crop style? (diagnostic, 2026-12-04)

  python -m custom.external.rw_cropcheck [--models ...]

In the real-world main group the real faces are tight crops (face box ~0.92 of the image side) while most attack
images are loose (~0.54). A model can use that instead of liveness cues. This script re-crops EVERY image, real
and attack alike, to one rule (square, side = face box / 0.92, YuNet, clipped to the image, resized to 160),
then scores models on the re-cropped set with the usual 30/70 protocol (test parts only).
Images without a detected face keep their stored crop. Nothing is trained or tuned here.
Output: external/rw_norm/ (private crops, git-ignored), results/external/realworld_cropnorm.{json,md}
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from custom.eval_external_realworld import RES, calibrated, main_group, summarise
from custom.eval_realworld import OUT as RW_OUT
from custom.external.crops import EXT

NORM = EXT / "rw_norm"
FILL = 0.92


def norm_path(p):
    return str(NORM / (hashlib.sha1(p.encode()).hexdigest()[:20] + ".png"))


def work(p):
    from custom.prep.crop_faces import detect
    out = norm_path(p)
    im = cv2.imread(p)
    box = detect(im)
    H, W = im.shape[:2]
    ratio = None
    if box is not None:
        x, y, w, h = box
        ratio = max(w, h) / max(H, W)
        side = int(round(min(max(w, h) / FILL, H, W)))
        l = int(round(min(max(x + w / 2 - side / 2, 0), W - side)))
        t = int(round(min(max(y + h / 2 - side / 2, 0), H - side)))
        im = im[t:t + side, l:l + side]
    cv2.imwrite(out, cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA))
    return ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["ours_FLIP", "ours_DINOv2", "flip_official_noI",
                                                    "flip_official_noM", "mvpfas_noC", "MiniFASNet"])
    args = ap.parse_args()
    from custom.eval_external import score
    from custom.external.adapters import REGISTRY
    NORM.mkdir(parents=True, exist_ok=True)
    mf = pd.read_csv(RW_OUT / "manifest.csv")
    mf = mf[mf.group == "main"].reset_index(drop=True)
    rf = NORM / "ratios.csv"
    if not rf.exists():
        with ProcessPoolExecutor(24) as ex:
            ratios = list(ex.map(work, mf.path.tolist(), chunksize=64))
        pd.DataFrame(dict(name=mf.name, label=mf.label, source=mf.source, ratio=ratios)).to_csv(rf, index=False)
    rt = pd.read_csv(rf)
    base = main_group()
    out = {"face_fill_before": {str(k): [float(v.median()), float(v.isna().mean())]
                                for k, v in rt.groupby(["label", "source"]).ratio if len(v) >= 100}}  # big groups only
    # how well does crop tightness alone separate real from attack? (AUC of the face-fill ratio as a "score")
    r = rt.set_index("name").loc[base.name].ratio.fillna(rt.ratio.median()).values
    out["crop_tightness_as_score"] = summarise(calibrated(base, r, 0.5))
    df = mf.assign(path=mf.path.map(norm_path), dataset="RW", video_id=mf.name)
    for n in args.models:
        f = NORM / f"scores_{n}.csv"
        if f.exists():
            sc = pd.read_csv(f)
        else:
            a = REGISTRY[n]().to("cuda")
            sc = score(a, df).rename(columns={"video_id": "name"})[["name", "label", "score"]]
            sc.to_csv(f, index=False)
            del a
        s = sc.set_index("name").loc[base.name].score.values
        out[n] = summarise(calibrated(base, s, 0.5))
        print(n, f"AUC {100 * out[n]['AUC'][0]:.2f}  HTER eer-cal {100 * out[n]['eer/HTER'][0]:.2f}", flush=True)
    (RES / "realworld_cropnorm.json").write_text(json.dumps(out, indent=1))
    before = json.loads((RES / "realworld.json").read_text())
    pm = lambda r, k: f"{100 * r[k][0]:.2f}"
    md = ["# Real-world set: does crop style drive the comparison?", "",
          "Median share of the image side filled by the detected face, stored crops (label 1 = real):", "",
          "| label, source | median face fill | no face found |", "|---|---|---|"]
    md += [f"| {k} | {v[0]:.2f} | {100 * v[1]:.1f} % |" for k, v in out["face_fill_before"].items()]
    c = out["crop_tightness_as_score"]
    md += ["", f"Crop tightness alone, used as a liveness score: AUC {pm(c, 'AUC')}, HTER {pm(c, 'eer/HTER')} "
           "(30/70 protocol, test parts).", "",
           "Same images re-cropped to one rule (face fills 0.92 of the side) for real and attack alike:", "",
           "| model | AUC stored crops | AUC same crop rule | HTER stored crops | HTER same crop rule |", "|---|---|---|---|---|"]
    for n in args.models:
        if n in before:
            md.append(f"| {n} | {pm(before[n], 'AUC')} | {pm(out[n], 'AUC')} | {pm(before[n], 'eer/HTER')} | "
                      f"{pm(out[n], 'eer/HTER')} |")
    (RES / "realworld_cropnorm.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
