"""Outside models on the private real-world set, reported on the 70 % test parts only.

  python -m custom.eval_external_realworld [--models ...]

Protocol = custom/calibrate_realworld.py: main group, split by person/session ID, 30 % calibration / 70 % test,
the same 20 random splits. Each outside model is scored once on the images (stored 160x160 crops, prepared the
model's way; no native-scale crop exists for this set). Our two frozen models are NOT re-scored: their stored
ONNX scores (results/realworld/production/scores_<model>.csv) go through the same code for the comparison rows.
Thresholds are chosen on the calibration part; every number in the output is from the test part.
Output: external/eval/<model>/scores_realworld.csv (private, git-ignored), results/external/realworld.{json,md}
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from custom.calibrate_realworld import CAL_FRAC, N_SPLITS, evaluate, group_of, thr_at_rate
from custom.eval_realworld import OUT as RW_OUT
from custom.evaluate import eer_threshold
from custom.export_production import DEPLOY
from custom.paths import FLIP_ROOT

RES = FLIP_ROOT / "results" / "external"
RULES = {"shipped": "published threshold (no calibration)", "eer": "EER on calibration",
         "bpcer5": "real rejected <= 5 % on calibration", "apcer5": "attacks accepted <= 5 % on calibration"}


def main_group():
    """Main-group rows in the order calibrate_realworld uses, with the split group of each image."""
    base = pd.read_csv(RW_OUT / "production" / "scores_FLIP.csv")
    base = base[base.group == "main"].reset_index(drop=True)
    base["cal_group"] = base.name.map(group_of)
    return base


def calibrated(base, scores, shipped_thr):
    """scores: array aligned with base. Returns {rule: {metric: [value per split]}} + AUC per split, test parts."""
    groups = base.cal_group.unique()
    df = pd.DataFrame(dict(score=np.asarray(scores, float), label=base.label.values))
    res = {k: [] for k in RULES}
    auc = []
    for i in range(N_SPLITS):
        rng = np.random.default_rng(i)
        cal_g = set(rng.choice(groups, size=int(CAL_FRAC * len(groups)), replace=False))
        is_cal = base.cal_group.isin(cal_g).values
        cal, test = df[is_cal], df[~is_cal]
        auc.append(float(roc_auc_score(test.label, test.score)))
        res["shipped"].append(evaluate(test, shipped_thr))
        res["eer"].append(evaluate(test, eer_threshold(cal.score.values, cal.label.values)[0]))
        res["bpcer5"].append(evaluate(test, thr_at_rate(cal.score.values, cal.label.values, "bpcer", 0.05)))
        res["apcer5"].append(evaluate(test, thr_at_rate(cal.score.values, cal.label.values, "apcer", 0.05)))
    return {"AUC": auc, **res}


def summarise(r):
    out = {"AUC": [float(np.mean(r["AUC"])), float(np.std(r["AUC"]))]}
    for k in RULES:
        for m in ["HTER", "APCER", "BPCER", "thr"]:
            v = [x[m] for x in r[k]]
            out[f"{k}/{m}"] = [float(np.mean(v)), float(np.std(v))]
    return out


def score_model(name, base):
    from custom.eval_external import EXT, score
    from custom.external.adapters import REGISTRY
    f = EXT / "eval" / name / "scores_realworld.csv"
    a = REGISTRY[name]()
    if f.exists():
        sc = pd.read_csv(f)
    else:
        mf = pd.read_csv(RW_OUT / "manifest.csv")
        mf = mf[mf.group == "main"].reset_index(drop=True)
        df = mf.assign(dataset="RW", video_id=mf.name)       # one image = one video; "RW" has no native crops
        pv = score(a.to("cuda"), df)
        sc = pv.rename(columns={"video_id": "name"})[["name", "label", "score"]]
        f.parent.mkdir(parents=True, exist_ok=True)
        sc.to_csv(f, index=False)
    sc = sc.set_index("name").loc[base.name]
    assert (sc.label.values == base.label.values).all()
    return sc.score.values, float(a.shipped_thr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    from custom.eval_external import EXT
    done = sorted(p.parent.name for p in (EXT / "eval").glob("*/results.json"))
    models = args.models or [m for m in done if not m.startswith("ours_")]
    base = main_group()
    RES.mkdir(parents=True, exist_ok=True)
    out_f = RES / "realworld.json"
    out = json.loads(out_f.read_text()) if out_f.exists() else {}
    for m in ["FLIP", "DINOv2"]:                              # ours: stored scores, not re-scored
        s = pd.read_csv(RW_OUT / "production" / f"scores_{m}.csv")
        s = s[s.group == "main"].reset_index(drop=True)
        thr = json.loads((DEPLOY / m / "model.json").read_text())["threshold"]
        out[f"ours_{m}"] = summarise(calibrated(base, s.score.values, thr))
    for name in models:
        try:
            scores, thr = score_model(name, base)
            out[name] = summarise(calibrated(base, scores, thr))
            print(f"{name}: AUC {100 * out[name]['AUC'][0]:.2f}  HTER eer-cal {100 * out[name]['eer/HTER'][0]:.2f}  "
                  f"shipped {100 * out[name]['shipped/HTER'][0]:.2f}", flush=True)
        except Exception as e:
            print(f"{name}: FAILED {e!r}"[:300], flush=True)
        out_f.write_text(json.dumps(out, indent=1))
    out_f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
