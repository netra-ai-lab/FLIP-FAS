"""Final evaluation of frozen production models on the reserved real-world set (datasets/realworld/data).

Nothing here is tuned on this data: each model uses the threshold chosen on its source dev splits
(stored in best.pth). Every unique image is scored once (exact duplicates by content hash are
dropped; an image present in both real/ and fake/ is excluded as mislabelled).

  python -m custom.eval_realworld            # FLIP production_fp16 + DINOv2 dino_ft_production, seeds 0-2

Groups:
  main       in-house real (true, cbc, kyc, hard, office_real) vs in-house attacks (everything in fake/
             except tpdne and dataset*)                       -> headline APCER / BPCER / HTER / AUC
  deepfake   tpdne (AI-generated faces) vs in-house real      -> reported separately
  public     dataset*/dataset2* images (unknown public source) -> reported separately
Output: results/realworld/{manifest.csv, scores_<model>_seed<s>.csv, summary.json, summary.md}
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from custom.checkpoint import ignore_signals_in_worker
from custom.data import EvalDataset
from custom.evaluate import at_threshold, compute_metrics, predict
from custom.model import build_model
from custom.paths import DATASETS, FLIP_ROOT, RUNS

ROOT = DATASETS / "realworld" / "data"
OUT = FLIP_ROOT / "results" / "realworld"
MODELS = {"FLIP": "production_fp16", "DINOv2": "dino_ft_production"}
SELECTED = {"FLIP": 1, "DINOv2": 2}  # lowest source-dev HTER among seeds 0-2


def source_of(name):
    s = re.sub(r"^crop__", "", name)
    src = re.sub(r"\d+$", "", s.split("__")[0]).rstrip("_")
    return src or "other"


def build_manifest():
    rows, seen = [], {}
    for cls, label in [("real", 1), ("fake", 0)]:
        for p in sorted((ROOT / cls).iterdir()):
            h = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append(dict(path=str(p), name=p.name, label=label, cls=cls, source=source_of(p.name), md5=h))
    df = pd.DataFrame(rows)
    n0 = len(df)
    conflict = set(df.groupby("md5").cls.nunique().loc[lambda s: s > 1].index)
    df = df[~df.md5.isin(conflict)]
    df = df.drop_duplicates(["md5", "cls"]).reset_index(drop=True)
    pub = df.source.str.startswith("dataset")
    df["group"] = np.where(pub, "public", np.where(df.source == "tpdne", "deepfake", "main"))
    df["video_id"] = "RW/" + df.cls + "/" + df.name  # every image is its own scoring unit
    print(f"manifest: {n0} files -> {len(df)} unique ({len(conflict)} conflicting hash(es) excluded)")
    return df


def score(model_key, seed, df):
    ck = torch.load(RUNS / "Production" / MODELS[model_key] / f"seed{seed}" / "best.pth", map_location="cpu",
                    weights_only=False)
    model = build_model(ck["cfg"]).cuda()
    model.load_state_dict(ck["state_dict"])
    loader = DataLoader(EvalDataset(df), batch_size=128, num_workers=8, pin_memory=True,
                        worker_init_fn=ignore_signals_in_worker)
    pv = predict(model, loader, amp=True)
    names = pd.factorize(df.video_id)[1]
    pv["video_id"] = names[pv.video_idx.values]
    out = df.merge(pv[["video_id", "score"]], on="video_id")
    del model
    torch.cuda.empty_cache()
    return out, float(ck["dev_thr"])


def metrics(s, thr):
    res = {}
    real_main = s[(s.label == 1) & (s.group == "main")]
    main = s[s.group == "main"]
    res["main"] = compute_metrics(main.score, main.label, dev_thr=thr)
    for g in ["deepfake", "public"]:
        att = s[(s.group == g) & (s.label == 0)]
        both = pd.concat([real_main, att])
        res[g] = {"n_attacks": len(att), "APCER": at_threshold(att.score, att.label, thr)["APCER"],
                  "AUC_vs_main_real": float(roc_auc_score(both.label, both.score))}
        rp = s[(s.group == g) & (s.label == 1)]
        if len(rp):
            res[g].update(n_real=len(rp), BPCER=at_threshold(rp.score, rp.label, thr)["BPCER"])
    res["per_source"] = {}
    for (cls, src), g in s.groupby(["cls", "source"]):
        if len(g) >= 5:
            r = at_threshold(g.score, g.label, thr)
            res["per_source"][f"{cls}/{src}"] = {"n": len(g), ("BPCER" if cls == "real" else "APCER"):
                                                  r["BPCER"] if cls == "real" else r["APCER"]}
    res["thr"] = thr
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_manifest()
    df.to_csv(OUT / "manifest.csv", index=False)
    summary = {}
    for mk in MODELS:
        for seed in [0, 1, 2]:
            s, thr = score(mk, seed, df)
            s[["name", "cls", "source", "group", "label", "score"]].to_csv(OUT / f"scores_{mk}_seed{seed}.csv", index=False)
            summary[f"{mk}/seed{seed}"] = metrics(s, thr)
            m = summary[f"{mk}/seed{seed}"]["main"]
            print(f"{mk} seed{seed} thr {thr:.3f} | main HTER {m['HTER_devthr']*100:.2f} APCER {m['APCER']*100:.2f} "
                  f"BPCER {m['BPCER']*100:.2f} AUC {m['AUC']*100:.2f}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    pct = lambda v: f"{100 * v:.2f}"
    lines = ["# Real-world evaluation (frozen production models, source-dev thresholds)", "",
             f"Unique images: real {int((df.label == 1).sum())}, fake {int((df.label == 0).sum())}. "
             f"Selected seeds: FLIP {SELECTED['FLIP']}, DINOv2 {SELECTED['DINOv2']} (lowest source-dev HTER).", "",
             "| model | main HTER | APCER (attacks accepted) | BPCER (real rejected) | AUC | TPR@FPR1% | deepfake APCER | deepfake AUC | public APCER |",
             "|---|---|---|---|---|---|---|---|---|"]
    for mk in MODELS:
        for label, keys in [(f"{mk} (seed {SELECTED[mk]})", [f"{mk}/seed{SELECTED[mk]}"]),
                            (f"{mk} mean ± std, 3 seeds", [f"{mk}/seed{i}" for i in range(3)])]:
            def ms(get):
                v = np.array([get(summary[k]) for k in keys]) * 100
                return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
            lines.append(f"| {label} | {ms(lambda r: r['main']['HTER_devthr'])} | {ms(lambda r: r['main']['APCER'])} | "
                         f"{ms(lambda r: r['main']['BPCER'])} | {ms(lambda r: r['main']['AUC'])} | "
                         f"{ms(lambda r: r['main']['TPR@FPR1'])} | {ms(lambda r: r['deepfake']['APCER'])} | "
                         f"{ms(lambda r: r['deepfake']['AUC_vs_main_real'])} | {ms(lambda r: r['public']['APCER'])} |")
    lines += ["", "## Per source (selected seeds): BPCER for real sources, APCER for attack sources", "",
              "| source | n | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
    ps = {mk: summary[f"{mk}/seed{SELECTED[mk]}"]["per_source"] for mk in MODELS}
    for src in sorted(next(iter(ps.values()))):
        v = [next(iter(ps[mk][src][k] for k in ps[mk][src] if k != "n")) for mk in MODELS]
        lines.append(f"| {src} | {ps['FLIP'][src]['n']} | " + " | ".join(pct(x) for x in v) + " |")
    md = "\n".join(lines)
    (OUT / "summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
    os._exit(0)
