"""Recipe selection on the real-world DEVELOPMENT part (allowed by the user on 2026-12-04).

  python -m custom.rw_select --runs Production/flip_cmoca_production/seed0 [...]

The main group is split once by person/session ID: the 30 % calibration groups of split 0 of
custom/calibrate_realworld.py are the development part (DEV). Everything this script prints is computed on
DEV only. The other 70 % of the groups (HOLD) are never read here: they stay the judge for final candidates.
Nothing is trained on either part. Each run is scored once on the main-group images; scores are cached in
external/eval/dev/<run>/scores_realworld.csv (private, git-ignored).
Reference rows come from stored scores: our FLIP seeds, our frozen ONNX models, outside models.
Output: results/rw_select.md (numbers only, no file or person names).
"""
import argparse

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from custom.calibrate_realworld import CAL_FRAC
from custom.checkpoint import ignore_signals_in_worker
from custom.data import EvalDataset
from custom.eval_external_realworld import main_group
from custom.eval_realworld import OUT as RW_OUT
from custom.evaluate import compute_metrics, predict
from custom.model import build_model
from custom.paths import FLIP_ROOT, RUNS

DEV_DIR = FLIP_ROOT / "external" / "eval" / "dev"
REFS = {"ours FLIP seed0": RW_OUT / "scores_FLIP_seed0.csv", "ours FLIP seed1 (frozen)": RW_OUT / "scores_FLIP_seed1.csv",
        "ours FLIP seed2": RW_OUT / "scores_FLIP_seed2.csv", "ours DINOv2 soup (ONNX)": RW_OUT / "production/scores_DINOv2.csv",
        **{f"official FLIP-MCL no{t}": FLIP_ROOT / f"external/eval/flip_official_no{t}/scores_realworld.csv" for t in "CMIO"},
        "MiniFASNet": FLIP_ROOT / "external/eval/MiniFASNet/scores_realworld.csv"}


def dev_mask(base):
    groups = base.cal_group.unique()
    rng = np.random.default_rng(0)                            # = split 0 of calibrate_realworld
    cal_g = set(rng.choice(groups, size=int(CAL_FRAC * len(groups)), replace=False))
    return base.cal_group.isin(cal_g).values


RW_ALIGN = FLIP_ROOT / "external" / "rw_align_p037"          # private, git-ignored


def _align_one(a):
    from custom.prep.align_faces import work_stored
    return work_stored(a)


def aligned_paths(paths):
    """Real-world images re-cut with the official chip geometry (custom/prep/align_faces.py), built once."""
    import hashlib
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    RW_ALIGN.mkdir(parents=True, exist_ok=True)
    out = [str(RW_ALIGN / (hashlib.sha1(p.encode()).hexdigest()[:20] + ".jpg")) for p in paths]
    todo = [(p, o, 0.37) for p, o in zip(paths, out) if not Path(o).exists()]
    if todo:
        with ProcessPoolExecutor(32) as ex:
            print("[rw_select] aligned copies:", dict(Counter(ex.map(_align_one, todo, chunksize=64))), flush=True)
    return out


def score_run(run, base, aligned=False):
    f = DEV_DIR / run.replace("/", "__") / ("scores_realworld_aligned.csv" if aligned else "scores_realworld.csv")
    if f.exists():
        return pd.read_csv(f).set_index("name").loc[base.name].score.values
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":  # GPU unusable (e.g. driver update pending a reboot): fp32 on CPU, cached under another name
        f = f.with_name(f.stem + "_cpu.csv")   # so a later GPU run re-scores with the usual bf16 path
        if f.exists():
            return pd.read_csv(f).set_index("name").loc[base.name].score.values
        print(f"[rw_select] no usable GPU: scoring {run} on CPU in fp32", flush=True)
    ck = torch.load(RUNS / run / "best.pth", map_location="cpu", weights_only=False)   # our own checkpoint
    model = build_model(ck["cfg"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    mf = pd.read_csv(RW_OUT / "manifest.csv")
    mf = mf[mf.group == "main"].reset_index(drop=True)
    if aligned:
        mf = mf.assign(path=aligned_paths(mf.path.tolist()))
    loader = DataLoader(EvalDataset(mf), batch_size=128, num_workers=8, pin_memory=dev == "cuda",
                        worker_init_fn=ignore_signals_in_worker)
    pv = predict(model, loader, device=dev, amp=dev == "cuda")
    pv["video_id"] = pd.factorize(mf.video_id)[1][pv.video_idx.values]
    sc = mf.merge(pv[["video_id", "score"]], on="video_id")[["name", "label", "score"]]
    f.parent.mkdir(parents=True, exist_ok=True)
    sc.to_csv(f, index=False)
    del model
    torch.cuda.empty_cache()
    return sc.set_index("name").loc[base.name].score.values


def row(label, s, y):
    m = compute_metrics(s, y)
    return f"| {label} | {100 * roc_auc_score(y, s):.2f} | {100 * m['HTER_eerthr']:.2f} | {100 * m['TPR@FPR1']:.1f} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--aligned", nargs="*", default=[], help="runs to score ALSO on aligned copies of the images")
    args = ap.parse_args()
    base = main_group()
    dev = dev_mask(base)
    y = base.label.values[dev]
    md = ["# Real-world development part (30 % of persons/sessions, fixed): recipe selection", "",
          f"{int(dev.sum())} images ({int(y.sum())} real, {int((1 - y).sum())} attack). The other 70 % is not read here.", "",
          "| model | AUC | EER (HTER at own EER threshold) | TPR@FPR=1 % |", "|---|---|---|---|"]
    for k, f in REFS.items():
        if f.exists():
            s = pd.read_csv(f)
            s = s[s.group == "main"] if "group" in s else s
            md.append(row(k, s.set_index("name").loc[base.name].score.values[dev], y))
    for i, r in enumerate(args.runs):
        lab = args.labels[i] if args.labels else r
        md.append(row(f"**{lab}**", score_run(r, base)[dev], y))
        if r in args.aligned:
            md.append(row(f"**{lab}, images aligned too**", score_run(r, base, aligned=True)[dev], y))
    (FLIP_ROOT / "results" / "rw_select.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
