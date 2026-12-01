"""Threshold calibration on part of the real-world set, evaluated on the rest (user request, 2026-12-01).

  python -m custom.calibrate_realworld

Uses the stored per-image scores of the frozen ONNX models (results/realworld/production/scores_<model>.csv);
nothing is re-scored or retrained. Only the main group (in-house real vs in-house attacks) is used.

Split: by group, so one person/session never sits in both parts. The group is the ID number in the file name
(e.g. crop__cbc__010635756_face_... -> 010635756, crop__kyc__200166_... -> 200166), the capture date-hour for
image_YYYYMMDD_HHMMSS files, else the file itself. Real and attack images that share an ID go to the same part.
30 % of groups -> calibration, 70 % -> test. Repeated over 20 random splits (mean +- std); split 0 is saved.

Threshold rules, chosen on the calibration part only:
  dev      the original source-dev threshold from model.json (no calibration, reference)
  eer      equal error rate on calibration (APCER = BPCER)
  bpcer5   lowest attack acceptance with at most 5 % of real faces rejected on calibration
  apcer5   lowest real rejection with at most 5 % of attacks accepted on calibration
Output: results/realworld/calibrated/{summary.md, results.json, split0.csv}
"""
import json
import re

import numpy as np
import pandas as pd

from custom.eval_realworld import OUT as RW_OUT
from custom.evaluate import at_threshold, eer_threshold
from custom.export_production import DEPLOY

OUT = RW_OUT / "calibrated"
MODELS = ["FLIP", "DINOv2"]
N_SPLITS, CAL_FRAC = 20, 0.3


def group_of(name):
    m = re.search(r"__(N?\d{6,9})(?:_|\.)", name)
    if m:
        return "id:" + m.group(1).lstrip("N")
    m = re.search(r"image_(\d{8})_(\d{2})", name)
    if m:
        return f"session:{m.group(1)}_{m.group(2)}"
    return "file:" + name


def thr_at_rate(scores, labels, kind, rate):
    """kind=bpcer: highest threshold with BPCER <= rate (fewest attacks accepted);
    kind=apcer: lowest threshold with APCER <= rate (fewest real rejected)."""
    s = np.asarray(scores)
    real, att = np.sort(s[labels == 1]), np.sort(s[labels == 0])
    if kind == "bpcer":  # reject real if score < thr; allow floor(rate * n) rejections
        k = int(np.floor(rate * len(real)))
        return float(real[k]) if k < len(real) else float(real[-1])
    k = int(np.ceil((1 - rate) * len(att)))  # accept attack if score >= thr; allow rate * n acceptances
    return float(np.nextafter(att[k - 1], 1)) if k >= 1 else float(att[0])


def evaluate(test, thr):
    r = at_threshold(test.score.values, test.label.values, thr)
    return {"HTER": (r["APCER"] + r["BPCER"]) / 2, "APCER": r["APCER"], "BPCER": r["BPCER"], "thr": thr}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc = {m: pd.read_csv(RW_OUT / "production" / f"scores_{m}.csv") for m in MODELS}
    base = sc[MODELS[0]]
    keep = base.group == "main"
    base = base[keep].reset_index(drop=True)
    for m in MODELS:
        sc[m] = sc[m][keep].reset_index(drop=True)
        assert (sc[m].name.values == base.name.values).all()
    base["cal_group"] = base.name.map(group_of)
    groups = base.cal_group.unique()
    print(f"main group: {len(base)} images ({int((base.label == 0).sum())} attacks), {len(groups)} split groups; "
          f"groups with both real and attack images: {int((base.groupby('cal_group').label.nunique() > 1).sum())}")

    res = {m: {k: [] for k in ["dev", "eer", "bpcer5", "apcer5"]} for m in MODELS}
    sizes = []
    for i in range(N_SPLITS):
        rng = np.random.default_rng(i)
        cal_g = set(rng.choice(groups, size=int(CAL_FRAC * len(groups)), replace=False))
        is_cal = base.cal_group.isin(cal_g).values
        sizes.append((int(is_cal.sum()), int((base.label.values[is_cal] == 0).sum()),
                      int((~is_cal).sum()), int((base.label.values[~is_cal] == 0).sum())))
        if i == 0:
            base.assign(part=np.where(is_cal, "calibration", "test"))[["name", "cls", "source", "label", "cal_group",
                                                                         "part"]].to_csv(OUT / "split0.csv", index=False)
        for m in MODELS:
            cal, test = sc[m][is_cal], sc[m][~is_cal]
            dev_thr = json.loads((DEPLOY / m / "model.json").read_text())["threshold"]
            res[m]["dev"].append(evaluate(test, dev_thr))
            res[m]["eer"].append(evaluate(test, eer_threshold(cal.score.values, cal.label.values)[0]))
            res[m]["bpcer5"].append(evaluate(test, thr_at_rate(cal.score.values, cal.label.values, "bpcer", 0.05)))
            res[m]["apcer5"].append(evaluate(test, thr_at_rate(cal.score.values, cal.label.values, "apcer", 0.05)))
    (OUT / "results.json").write_text(json.dumps({"splits": N_SPLITS, "cal_frac": CAL_FRAC, "sizes": sizes,
                                                  "results": res}, indent=1))

    names = {"dev": "source-dev threshold (no calibration)", "eer": "EER on calibration",
             "bpcer5": "real rejected <= 5 % on calibration", "apcer5": "attacks accepted <= 5 % on calibration"}
    ms = lambda v: f"{100 * np.mean(v):.2f} ± {100 * np.std(v):.2f}"
    s0 = np.mean(sizes, 0).astype(int)
    lines = ["# Real-world set: thresholds calibrated on 30 % of it, evaluated on the other 70 %", "",
             f"Main group only. Split by person/session ID, {N_SPLITS} random splits, mean ± std over splits. "
             f"Per split about {s0[0]} calibration images ({s0[1]} attacks) and {s0[2]} test images ({s0[3]} attacks).",
             "Scores are the stored ONNX scores of the frozen models; only the threshold changes.", "",
             "| model | threshold rule | threshold | HTER (test) | APCER: attacks accepted | BPCER: real rejected |",
             "|---|---|---|---|---|---|"]
    for k in names:
        for m in MODELS:
            r = res[m][k]
            lines.append(f"| {m} | {names[k]} | {np.mean([x['thr'] for x in r]):.3f} | {ms([x['HTER'] for x in r])} | "
                         f"{ms([x['APCER'] for x in r])} | {ms([x['BPCER'] for x in r])} |")
    md = "\n".join(lines)
    (OUT / "summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
