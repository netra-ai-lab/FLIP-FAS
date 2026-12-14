"""Checks on the DINOv2 gap that need no training: they only read stored metrics and score files.

  python -m custom.analysis_free        -> results/analysis_free.md

1. Training length: held-out and unseen HTER of dino_ft (and FLIP) at every 500 iterations (metrics.jsonl).
2. Score fusion: mean of FLIP and DINOv2 P(real) per video. LODO (stored test scores, threshold-free metrics),
   production ONNX models (threshold from the fused source-dev scores, external/eval/ours_*/), and the
   real-world set (stored ONNX scores, 30/70 protocol, test parts only).
3. Ranking vs threshold: how much of each model's HTER comes from the dev threshold not transferring
   (HTER at dev threshold minus HTER at the test set's own EER threshold).
"""
import json

import numpy as np
import pandas as pd

from custom.evaluate import compute_metrics, eer_threshold
from custom.paths import FLIP_ROOT, RUNS

DOM = ["C", "M", "O", "L", "S"]
UNSEEN = ["I", "N", "W"]
SEEDS = [0, 1, 2]
RECIPES = {"FLIP": "lodo_{T}_fp16", "DINOv2": "dino_ft_lodo_{T}"}
EXT_EVAL = FLIP_ROOT / "external" / "eval"
pct = lambda v: f"{100 * v:.2f}"


def curve():
    rows = []
    for model, pat in RECIPES.items():
        for T in DOM:
            for s in SEEDS:
                f = RUNS / "LODO" / pat.format(T=T) / f"seed{s}" / "metrics.jsonl"
                if not f.exists():
                    continue
                for l in map(json.loads, f.read_text().splitlines()):
                    if f"test_{T}/HTER_devthr" not in l:
                        continue
                    rows.append(dict(model=model, T=T, seed=s, step=l["step"], held=l[f"test_{T}/HTER_devthr"],
                                     held_auc=l[f"test_{T}/AUC"],
                                     unseen=np.mean([l[f"test_{u}/HTER_devthr"] for u in UNSEEN]),
                                     unseen_auc=np.mean([l[f"test_{u}/AUC"] for u in UNSEEN])))
    df = pd.DataFrame(rows)
    g = df.groupby(["model", "step"])[["held", "held_auc", "unseen", "unseen_auc"]].mean().reset_index()
    lines = ["| model | iteration | held-out HTER | unseen I/N/W HTER | held-out AUC | unseen AUC |", "|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r.model} | {int(r.step)} | {pct(r.held)} | {pct(r.unseen)} | {pct(r.held_auc)} | {pct(r.unseen_auc)} |")
    # per-run best step on the unseen sets, to see how consistent an early stop would be
    d = df[df.model == "DINOv2"]
    best = d.loc[d.groupby(["T", "seed"]).unseen.idxmin()].step.value_counts().sort_index()
    return lines, g, {int(k): int(v) for k, v in best.items()}


def lodo_scores(pat, T, s, t):
    f = RUNS / "LODO" / pat.format(T=T) / f"seed{s}" / "artifacts" / f"scores_best_{t}.csv"
    return pd.read_csv(f)[["video_id", "label", "score"]]


def fusion_lodo():
    rows = []
    for T in DOM:
        for s in SEEDS:
            for t in [T] + UNSEEN:
                a, b = lodo_scores(RECIPES["FLIP"], T, s, t), lodo_scores(RECIPES["DINOv2"], T, s, t)
                m = a.merge(b, on=["video_id", "label"], suffixes=("_f", "_d"))
                assert len(m) == len(a) == len(b)
                for name, sc in [("FLIP", m.score_f), ("DINOv2", m.score_d), ("mean of both", (m.score_f + m.score_d) / 2)]:
                    r = compute_metrics(sc, m.label)
                    rows.append(dict(model=name, T=T, seed=s, test="held-out" if t == T else t, AUC=r["AUC"],
                                     EER=r["HTER_eerthr"], TPR=r["TPR@FPR1"]))
    df = pd.DataFrame(rows)
    df["kind"] = np.where(df.test == "held-out", "held-out (C/M/O/L/S)", "unseen (I/N/W)")
    g = df.groupby(["kind", "model"])[["AUC", "EER", "TPR"]].mean().reset_index()
    lines = ["| test sets | scores | AUC | HTER at test-EER threshold | TPR@FPR=1% |", "|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r.kind} | {r.model} | {pct(r.AUC)} | {pct(r.EER)} | {pct(r.TPR)} |")
    per = df[df.test == "held-out"].groupby(["T", "model"]).AUC.mean().unstack()
    return lines, per


def fusion_production():
    f, d = EXT_EVAL / "ours_FLIP", EXT_EVAL / "ours_DINOv2"
    if not (f / "results.json").exists() or not (d / "results.json").exists():
        return ["(run `python -m custom.eval_external --models ours_FLIP ours_DINOv2` first)"]
    rd = lambda p, t: pd.read_csv(p / f"scores_{t}.csv")[["video_id", "label", "score"]]
    dev = rd(f, "dev").merge(rd(d, "dev"), on=["video_id", "label"], suffixes=("_f", "_d"))
    thr = {"FLIP": eer_threshold(dev.score_f.values, dev.label.values)[0],
           "DINOv2": eer_threshold(dev.score_d.values, dev.label.values)[0],
           "mean of both": eer_threshold(((dev.score_f + dev.score_d) / 2).values, dev.label.values)[0]}
    tests = ["C", "M", "O", "L", "S", "CA", "I", "N", "W"]
    out = {k: {} for k in thr}
    for t in tests:
        m = rd(f, t).merge(rd(d, t), on=["video_id", "label"], suffixes=("_f", "_d"))
        for k, sc in [("FLIP", m.score_f), ("DINOv2", m.score_d), ("mean of both", (m.score_f + m.score_d) / 2)]:
            out[k][t] = compute_metrics(sc, m.label, dev_thr=thr[k])
    lines = ["| scores | dev threshold | " + " | ".join(tests) + " | mean I/N/W | mean AUC I/N/W |",
             "|---|---|" + "---|" * (len(tests) + 2)]
    for k in thr:
        lines.append(f"| {k} | {thr[k]:.3f} | " + " | ".join(pct(out[k][t]["HTER_devthr"]) for t in tests)
                     + f" | {pct(np.mean([out[k][t]['HTER_devthr'] for t in UNSEEN]))}"
                     + f" | {pct(np.mean([out[k][t]['AUC'] for t in UNSEEN]))} |")
    return lines


def fusion_realworld():
    from custom.eval_external_realworld import calibrated, main_group, summarise
    from custom.eval_realworld import OUT as RW_OUT
    base = main_group()
    sc = {}
    for m in ["FLIP", "DINOv2"]:
        s = pd.read_csv(RW_OUT / "production" / f"scores_{m}.csv")
        sc[m] = s[s.group == "main"].score.values
    sc["mean of both"] = (sc["FLIP"] + sc["DINOv2"]) / 2
    lines = ["| scores | AUC | HTER, EER threshold from calibration | attacks accepted at <= 5 % real rejected | real rejected at <= 5 % attacks accepted |",
             "|---|---|---|---|---|"]
    for k, v in sc.items():
        r = summarise(calibrated(base, v, 0.5))
        pm = lambda key: f"{100 * r[key][0]:.2f} ± {100 * r[key][1]:.2f}"
        lines.append(f"| {k} | {pm('AUC')} | {pm('eer/HTER')} | {pm('bpcer5/APCER')} | {pm('apcer5/BPCER')} |")
    return lines


def decomposition():
    rows = []
    for model, pat in RECIPES.items():
        for T in DOM:
            for s in SEEDS:
                r = json.loads((RUNS / "LODO" / pat.format(T=T) / f"seed{s}" / "results.json").read_text())["best"]
                for t, m in r.items():
                    rows.append(dict(model=model, test="held-out" if t == T else t, dev=m["HTER_devthr"],
                                     eer=m["HTER_eerthr"], auc=m["AUC"]))
    g = pd.DataFrame(rows).groupby(["test", "model"])[["dev", "eer", "auc"]].mean().reset_index()
    lines = ["| test set | model | HTER at dev threshold | HTER at own EER threshold | lost to threshold transfer | AUC |",
             "|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r.test} | {r.model} | {pct(r.dev)} | {pct(r.eer)} | {pct(r.dev - r.eer)} | {pct(r.auc)} |")
    return lines


def main():
    c_lines, _, best = curve()
    f_lines, per = fusion_lodo()
    md = ["# DINOv2 gap: checks that need no training", "",
          "All numbers are read from stored metrics and score files (LODO: 5 targets x seeds 0-2). HTER in %.", "",
          "## 1. Does stopping earlier help?", "",
          "Mean over the 15 LODO runs at each periodic test evaluation (test sets capped at 1000 videos, threshold = "
          "that iteration's source-dev EER threshold).", "", *c_lines, "",
          f"Iteration with the lowest unseen HTER, counted over the 15 DINOv2 runs: {best}", "",
          "## 2. Averaging FLIP and DINOv2 scores", "",
          "### LODO (same split and seed for both models; no dev scores are stored, so threshold-free metrics)", "",
          *f_lines, "", "Held-out AUC per target:", "",
          "| target | " + " | ".join(per.columns) + " |", "|---|" + "---|" * len(per.columns),
          *[f"| {t} | " + " | ".join(pct(v) for v in r.values) + " |" for t, r in per.iterrows()], "",
          "### Production ONNX models (HTER at the EER threshold of the pooled source-dev scores)", "",
          *fusion_production(), "",
          "### Real-world set (stored ONNX scores, 30 % calibration / 70 % test, 20 splits, test parts only)", "",
          *fusion_realworld(), "",
          "## 3. Ranking or threshold?", "",
          "LODO, best checkpoint, mean over targets and seeds. 'Lost to threshold transfer' is the part of the HTER "
          "that a threshold fitted to the test set itself would remove.", "", *decomposition(), ""]
    out = FLIP_ROOT / "results" / "analysis_free.md"
    out.write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
