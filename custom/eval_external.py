"""Score outside (third-party) pretrained anti-spoofing models the way we score our own.

  python -m custom.external.crops                       # once: native-scale crops for CA / I / N / W
  python -m custom.eval_external --models MiniFASNet resnet18_celeba ...   (default: every loadable model)
  python -m custom.eval_external --smoke                # 50 videos per set, nothing written

Same data and metrics as the end of custom/train.py (custom/evaluate.py, video level = mean P(real) over the
frames of a video). Test sets: the Production list, test splits in full.
An outside model has no source-dev split of ours, so three threshold views are stored per test set:
  threshold-free   AUC, EER, HTER at the test set's own EER threshold, TPR@FPR=1 %
  our rule         HTER / APCER / BPCER at the EER threshold of the pooled Production dev split (as train.py)
  as shipped       the same at the threshold the model is published with
Output: external/eval/<model>/{results.json, scores_<T>.csv}   (git-ignored; summary by custom.external.summary)
"""
import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from custom.data import build_eval_loader, load_manifest
from custom.evaluate import at_threshold, compute_metrics, eer_threshold
from custom.external.adapters import REGISTRY
from custom.external.crops import EXT, NATIVE, cache_path

OUT = EXT / "eval"
TESTS = ["C", "M", "O", "L", "S", "CA", "I", "N", "W"]
DEV = ["C", "M", "O", "L", "S", "CA"]


class ExtDataset(Dataset):
    """Rows of our manifests, prepared the adapter's way. Returns ({mode: tensor}, label, video index)."""

    def __init__(self, df, adapter, native=NATIVE):
        self.paths, self.ds = df.path.tolist(), df.dataset.tolist()
        self.labels = df.label.astype(int).tolist()
        self.video_codes, self.video_names = pd.factorize(df.video_id)
        self.a, self.native = adapter, set(native)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p, ds, out = self.paths[i], self.ds[i], {}
        for mode in self.a.modes:
            nat = mode != "stored" and ds in self.native
            f = str(cache_path(mode, ds, p)) if nat else p
            img = cv2.imread(f)
            if img is None:
                raise FileNotFoundError(f)
            out[mode] = self.a.tf(mode, img, nat)
        return out, self.labels[i], int(self.video_codes[i])


def score(adapter, df, batch_size=128, workers=12):
    """Per-video frame like train.scored_frame: video_idx, label, score, n_frames, video_id, dataset."""
    ds = ExtDataset(df, adapter)
    ps, ys, vs = [], [], []
    for x, y, v in DataLoader(ds, batch_size=batch_size, num_workers=workers):
        ps.append(np.asarray(adapter.p_real(x), dtype=np.float64))
        ys.append(y.numpy())
        vs.append(v.numpy())
    fr = pd.DataFrame(dict(video_idx=np.concatenate(vs), label=np.concatenate(ys), score=np.concatenate(ps)))
    pv = fr.groupby("video_idx").agg(label=("label", "mean"), score=("score", "mean"),
                                     n_frames=("score", "size")).reset_index()
    pv["label"] = pv.label.round().astype(int)
    pv["video_id"] = ds.video_names[pv.video_idx.values]
    pv["dataset"] = pv.video_id.str.split("/").str[0]
    return pv


def cap(df, n, seed=0):
    vids = df.drop_duplicates("video_id")[["video_id", "label"]]
    keep = []
    for _, g in vids.groupby("label"):
        keep += g.sample(min(len(g), n // 2), random_state=seed).video_id.tolist()
    return df[df.video_id.isin(set(keep))].reset_index(drop=True)


def run(name, tests, smoke=False):
    out = OUT / name
    if not smoke and (out / "results.json").exists():
        print(f"{name}: done, skipping", flush=True)
        return
    t0 = time.time()
    a = REGISTRY[name]().to("cuda")
    # pooled Production dev, capped at 600 videos per dataset: the same frame as train.evaluate_dev uses
    dev_df = build_eval_loader(DEV, "dev", max_videos_per_ds=600)[1]
    if smoke:
        dev_df = pd.concat([cap(g, 50) for _, g in dev_df.groupby("dataset")], ignore_index=True)
    dev = score(a, dev_df)
    thr, _ = eer_threshold(dev.score.values, dev.label.values)
    dm = compute_metrics(dev.score, dev.label, dev_thr=thr)
    res = {"model": name, "note": a.note, "trained_on": list(a.trained_on), "crop_modes": list(a.modes),
           "native_crop_sets": [t for t in NATIVE if any(m != "stored" for m in a.modes)],
           "shipped_thr": float(a.shipped_thr), "params_m": a.params_m,
           "best_iter": -1, "best_dev_HTER": dm["HTER_eerthr"], "dev_thr_best": thr, "dev": dm, "best": {}}
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        dev.to_csv(out / "scores_dev.csv", index=False)
    for t in tests:
        df = load_manifest(t, "test")
        if smoke:
            df = cap(df, 50)
        pv = score(a, df)
        m = compute_metrics(pv.score, pv.label, dev_thr=thr)
        s = at_threshold(pv.score.values, pv.label.values, a.shipped_thr)
        m.update(HTER_shipped=s["ACER"], APCER_shipped=s["APCER"], BPCER_shipped=s["BPCER"])
        res["best"][t] = m
        if not smoke:
            pv.to_csv(out / f"scores_{t}.csv", index=False)
    res["last"] = res["best"]
    if not smoke:
        (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    msg = " | ".join(f"{t}: AUC {100 * m['AUC']:.1f} HTER {100 * m['HTER_devthr']:.1f}/{100 * m['HTER_shipped']:.1f}"
                     for t, m in res["best"].items())
    print(f"{name}: dev thr {thr:.3f} (dev HTER {100 * dm['HTER_eerthr']:.1f}) | {msg}  [HTER = our rule / as shipped]"
          f"  ({time.time() - t0:.0f}s)", flush=True)
    del a
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[n for n in REGISTRY])
    ap.add_argument("--tests", nargs="+", default=TESTS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    failed = {}
    for n in args.models:
        try:
            run(n, args.tests, args.smoke)
        except Exception as e:  # a model that cannot be loaded is reported, not silently dropped
            failed[n] = repr(e)[:300]
            print(f"{n}: FAILED {failed[n]}", flush=True)
    if failed and not args.smoke:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "failed.json").write_text(json.dumps(failed, indent=1))
