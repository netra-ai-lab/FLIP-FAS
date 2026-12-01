"""Few-shot threshold calibration study (CPU only, uses saved per-video scores).

For a held-out target: draw k real + k spoof videos from the target test set, set the threshold at the EER
of that small sample, and measure HTER on the remaining videos. Repeated `reps` times.
This answers: "how many labelled samples from our own camera do we need to fix the operating point?"

  python -m custom.calibration                    # all finished LODO runs, target test set
"""
import argparse
import json

import numpy as np
import pandas as pd

from custom.evaluate import at_threshold, eer_threshold
from custom.paths import FLIP_ROOT, RUNS


def study(scores, labels, dev_thr, ks=(5, 10, 25, 50), reps=300, seed=0):
    rng = np.random.default_rng(seed)
    real, spoof = np.where(labels == 1)[0], np.where(labels == 0)[0]
    d = at_threshold(scores, labels, dev_thr)
    out = {"dev_thr": d["ACER"], "dev_thr_APCER": d["APCER"], "dev_thr_BPCER": d["BPCER"]}
    thr_o, _ = eer_threshold(scores, labels)
    out["oracle_eer_thr"] = at_threshold(scores, labels, thr_o)["ACER"]
    for k in ks:
        if k >= len(real) or k >= len(spoof):
            continue
        h, ap, bp = [], [], []
        for _ in range(reps):
            r, s = rng.choice(real, k, replace=False), rng.choice(spoof, k, replace=False)
            cal = np.concatenate([r, s])
            thr, _ = eer_threshold(scores[cal], labels[cal])
            rest = np.setdiff1d(np.arange(len(labels)), cal)
            m = at_threshold(scores[rest], labels[rest], thr)
            h.append(m["ACER"]), ap.append(m["APCER"]), bp.append(m["BPCER"])
        out[f"k={k}"] = float(np.mean(h))
        out[f"k={k}_APCER"], out[f"k={k}_BPCER"] = float(np.mean(ap)), float(np.mean(bp))
        out[f"k={k}_p90"] = float(np.percentile(h, 90))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="LODO")
    a = ap.parse_args()
    rows = []
    for res in sorted(RUNS.glob(f"{a.protocol}/*/seed*/results.json")):
        cfg, seed = res.parts[-3], res.parts[-2]
        r = json.loads(res.read_text())
        target = cfg.split("_")[1]
        for t in [target, "I", "N", "W"]:
            f = res.parent / "artifacts" / f"scores_best_{t}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            m = study(df.score.values, df.label.values, r["dev_thr_best"])
            rows.append(dict(config=cfg, seed=seed, test=t, **m))
    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c not in ("config", "seed", "test")]
    s = df.groupby(["config", "test"])[cols].mean() * 100
    s["n_seeds"] = df.groupby(["config", "test"]).size()
    out = FLIP_ROOT / "results"
    out.mkdir(exist_ok=True)
    s.round(2).to_csv(out / f"calibration_{a.protocol}.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("HTER % on remaining target videos (mean over seeds; p90 = 90th percentile over draws)")
        print(s.round(1).to_string())


if __name__ == "__main__":
    main()
