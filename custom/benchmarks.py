"""Official benchmark protocols on the data already on disk (2026-12-08). Nothing is trained or tuned here.

  python -m custom.benchmarks prep      # CelebA-Spoof full official test list -> crops + manifests/CAF.csv
  python -m custom.benchmarks score     # every model on CAF and on OULU dev + test (GPU)
  python -m custom.benchmarks report    # results/benchmarks/summary.md (+ .json)

1. CelebA-Spoof intra-dataset test: all 67,170 images of metas/intra_test/test_label.json (official release).
   Each image is one sample. Metrics: AUC, EER, real accepted at 1 % / 0.1 % of attacks accepted.
   Every model except MiniFASNet was trained on CelebA-Spoof training images, which is what "intra-dataset" means.
2. OULU-NPU protocols 1-4 (official Train/Dev/Test lists in datasets/kaggle/oulu-npu-w-depth/Protocols).
   As the official rule: threshold = EER point on the protocol's Dev list, then on its Test list
   APCER = worst of print / replay, BPCER, ACER = their mean; protocols 3 and 4: mean and std over the 6 folds.
   Caveats: (a) models are scored as they are, NOT retrained on each protocol's Train list, so a model trained on
   OULU has seen the conditions a protocol holds out; (b) our OULU copy is an unofficial one with the background
   blacked out and two frames per video, so the numbers are not comparable with published ones.
Outside models use their own crop rule on CelebA-Spoof (un-cropped images exist) and the stored crop on OULU.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from custom.paths import DATASETS, FLIP_ROOT, MANIFESTS

BENCH = FLIP_ROOT / "external" / "eval" / "bench"
RES = FLIP_ROOT / "results" / "benchmarks"
PROTO = DATASETS / "kaggle/oulu-npu-w-depth/Protocols"
# display name -> (registry name, trained on CelebA-Spoof, trained on OULU-NPU)
MODELS = {
    "Our new FLIP": ("ours_new_FLIP", True, True),
    "Our DINOv2": ("ours_DINOv2", True, True),
    "Official FLIP-MCL (no OULU)": ("flip_official_noO", True, False),
    "Official FLIP-MCL (no CASIA)": ("flip_official_noC", True, True),
    "Official FLIP-MCL (no MSU)": ("flip_official_noM", True, True),
    "Official FLIP-MCL (no Replay)": ("flip_official_noI", True, True),
    "MVP-FAS (no OULU)": ("mvpfas_noO", True, False),
    "MVP-FAS (no CASIA)": ("mvpfas_noC", True, True),
    "MVP-FAS (no MSU)": ("mvpfas_noM", True, True),
    "MVP-FAS (no Replay)": ("mvpfas_noI", True, True),
    "MiniFASNet": ("MiniFASNet", False, False),
    "ResNet-18": ("resnet18_celeba", True, False),
    "hairymax": ("hairymax_print-replay", True, False),
    "Tiny ViT": ("tinyvit_celeba", True, False),
}


# ------------------------------------------------------------------ prep
def prep(workers=24):
    from custom.external import crops
    from custom.prep import extract_celeba as ec
    from custom.prep.chainzip import open_split_zip
    z = open_split_zip(str(ec.ZIP_DIR))
    meta = json.loads(z.read(ec.PREFIX + "metas/intra_test/test_label.json"))
    z.close()
    rows, jobs = [], []
    for key, v in meta.items():                     # key = Data/test/<subject>/<live|spoof>/<file>
        _, split, subj, cls, fn = key.split("/")
        stem = fn.rsplit(".", 1)[0]
        out = str(ec.OUT / split / subj / cls / f"{stem}.jpg")
        jobs.append((ec.PREFIX + key, out))
        rows.append(dict(path=out, label=int(v[43] == 0), dataset="CA", split="test", subject_id=f"CA_{subj}",
                         video_id=f"CA/{split}/{subj}/{cls}/{stem}", attack_type=ec.SPOOF_TYPES.get(v[40], "unknown")))
    assert all((r["label"] == 1) == ("/live/" in r["path"]) for r in rows)
    failed = {}
    with Pool(workers, initializer=ec._init) as pool:
        for i, (out, err) in enumerate(pool.imap_unordered(ec._work, jobs, chunksize=64)):
            if err:
                failed[out] = err
            if i % 10000 == 0:
                print(f"  our crop {i}/{len(jobs)} failed={len(failed)}", flush=True)
    df = pd.DataFrame(rows)
    df = df[~df.path.isin(failed)].reset_index(drop=True)
    for m in crops.MODES:
        (crops.CACHE / m / "CA").mkdir(parents=True, exist_ok=True)
    miss = []
    with Pool(workers, initializer=crops._init_zip) as pool:
        for i, r in enumerate(pool.imap_unordered(crops.work_ca, df.path.tolist(), chunksize=64)):
            miss += r
            if i % 10000 == 0:
                print(f"  model crops {i}/{len(df)} missing={len(miss)}", flush=True)
    df = df[~df.path.isin(set(miss))]
    df.to_csv(MANIFESTS / "CAF.csv", index=False)
    print(f"CAF: {len(df)} images ({int(df.label.sum())} real), failed {len(failed)}, no model crop {len(miss)}")


# ------------------------------------------------------------------ score
def score_all(models):
    import torch
    from custom.data import load_manifest
    from custom.eval_external import score
    from custom.external.adapters import REGISTRY
    sets = {"CAF": load_manifest("CAF", "test"), "O": load_manifest("O", ["dev", "test"])}
    for disp, (reg, _, _) in MODELS.items():
        if models and reg not in models:
            continue
        out = BENCH / reg
        if all((out / f"scores_{k}.csv").exists() for k in sets):
            continue
        try:
            a = REGISTRY[reg]().to("cuda")
            out.mkdir(parents=True, exist_ok=True)
            for k, df in sets.items():
                if not (out / f"scores_{k}.csv").exists():
                    score(a, df)[["video_id", "label", "score"]].to_csv(out / f"scores_{k}.csv", index=False)
            print(f"{disp}: scored", flush=True)
            del a
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"{disp}: FAILED {e!r}"[:300], flush=True)


# ------------------------------------------------------------------ report
def tpr_at(s, y, fpr):
    att = np.sort(s[y == 0])[::-1]
    k = int(np.floor(fpr * len(att)))               # attacks allowed through
    thr = att[k] if k < len(att) else -np.inf       # accept if score > thr
    return float((s[y == 1] > thr).mean())


def celeba(sc):
    from sklearn.metrics import roc_auc_score
    from custom.evaluate import compute_metrics
    s, y = sc.score.values, sc.label.values
    return dict(AUC=float(roc_auc_score(y, s)), EER=float(compute_metrics(s, y)["HTER_eerthr"]),
                TPR1=tpr_at(s, y, 0.01), TPR01=tpr_at(s, y, 0.001), n=len(s))


def oulu_list(path):
    rows = [l.strip().split(",") for l in open(path) if l.strip()]
    return pd.DataFrame(dict(video_id=["O/" + r[1] for r in rows], kind=[int(r[0]) for r in rows]))


def oulu(sc):
    from custom.evaluate import eer_threshold
    sc = sc.set_index("video_id")
    out = {}
    for p in [1, 2, 3, 4]:
        folds = [""] if p < 3 else [f"_{i}" for i in range(1, 7)]
        acc = []
        for f in folds:
            dev, test = oulu_list(PROTO / f"Protocol_{p}/Dev{f}.txt"), oulu_list(PROTO / f"Protocol_{p}/Test{f}.txt")
            missing = [v for v in pd.concat([dev, test]).video_id if v not in sc.index]
            assert len(missing) <= 0.02 * (len(dev) + len(test)), (p, f, len(missing), missing[:3])
            dev, test = dev[dev.video_id.isin(sc.index)], test[test.video_id.isin(sc.index)]
            ds = sc.loc[dev.video_id].score.values
            thr = eer_threshold(ds, (dev.kind.values > 0).astype(int))[0]
            ts, k = sc.loc[test.video_id].score.values, test.kind.values
            ap = max(float((ts[k == a] >= thr).mean()) for a in sorted(set(k[k < 0])))
            bp = float((ts[k > 0] < thr).mean())
            acc.append((ap, bp, (ap + bp) / 2))
        a = np.array(acc)
        out[p] = dict(APCER=[float(a[:, 0].mean()), float(a[:, 0].std())], BPCER=[float(a[:, 1].mean()), float(a[:, 1].std())],
                      ACER=[float(a[:, 2].mean()), float(a[:, 2].std())])
    return out


def report():
    RES.mkdir(parents=True, exist_ok=True)
    res = {}
    for disp, (reg, on_ca, on_o) in MODELS.items():
        d = BENCH / reg
        if (d / "scores_CAF.csv").exists() and (d / "scores_O.csv").exists():
            res[disp] = dict(celeba=celeba(pd.read_csv(d / "scores_CAF.csv")), oulu=oulu(pd.read_csv(d / "scores_O.csv")),
                             trained_on_celeba=on_ca, trained_on_oulu=on_o)
    (RES / "summary.json").write_text(json.dumps(res, indent=1))
    n = next(iter(res.values()))["celeba"]["n"]
    md = ["# Official benchmark protocols (data already on disk)", "",
          f"## 1. CelebA-Spoof intra-dataset test ({n:,} images, official list)", "",
          "Higher AUC and acceptance are better, lower EER is better. `*` = not trained on CelebA-Spoof.", "",
          "| model | AUC % | EER % | real accepted at 1 % attacks accepted | real accepted at 0.1 % attacks accepted |",
          "|---|---|---|---|---|"]
    for k, r in sorted(res.items(), key=lambda kv: kv[1]["celeba"]["EER"]):
        c = r["celeba"]
        md.append(f"| {k}{'' if r['trained_on_celeba'] else ' *'} | {100 * c['AUC']:.2f} | {100 * c['EER']:.2f} | "
                  f"{100 * c['TPR1']:.1f} | {100 * c['TPR01']:.1f} |")
    md += ["", "## 2. OULU-NPU protocols 1-4 (ACER %, lower is better)", "",
           "Threshold from each protocol's Dev list, error on its Test list. Protocols 3 and 4: mean ± std over 6 folds.",
           "`+` = the model was trained on OULU-NPU, so the held-out conditions are not new to it. Unofficial copy of "
           "the data (background blacked out), so not comparable with published numbers.", "",
           "| model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 |", "|---|---|---|---|---|"]
    f = lambda v, sd: f"{100 * v[0]:.1f}" + (f" ± {100 * v[1]:.1f}" if sd else "")
    for k, r in sorted(res.items(), key=lambda kv: np.mean([kv[1]["oulu"][p]["ACER"][0] for p in (1, 2, 3, 4)])):
        o = r["oulu"]
        md.append(f"| {k}{' +' if r['trained_on_oulu'] else ''} | " + " | ".join(f(o[p]["ACER"], p > 2) for p in (1, 2, 3, 4)) + " |")
    md += ["", "APCER / BPCER % behind those ACER values:", "", "| model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 |",
           "|---|---|---|---|---|"]
    for k, r in res.items():
        o = r["oulu"]
        md.append(f"| {k} | " + " | ".join(f"{100 * o[p]['APCER'][0]:.1f} / {100 * o[p]['BPCER'][0]:.1f}" for p in (1, 2, 3, 4)) + " |")
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prep", "score", "report"])
    ap.add_argument("--models", nargs="*", default=[])
    args = ap.parse_args()
    {"prep": prep, "score": lambda: score_all(args.models), "report": report}[args.step]()
