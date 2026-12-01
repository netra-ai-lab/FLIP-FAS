"""Aggregate results.json over seeds -> results/summary.{csv,md}; push mean/std to MLflow parent runs."""
import argparse
import fnmatch
import json

import numpy as np
import pandas as pd
import yaml

from custom import tracking
from custom.paths import FLIP_ROOT, RUNS

METRICS = ["HTER_devthr", "HTER_eerthr", "AUC", "TPR@FPR1", "APCER", "BPCER"]


def collect(ckpt="best", patterns=None):
    rows = []
    for f in sorted(RUNS.glob("*/*/seed*/results.json")):
        proto, name, seed = f.parts[-4], f.parts[-3], f.parts[-2]
        if proto == "Smoke" or (patterns and not any(fnmatch.fnmatch(name, p) for p in patterns)):
            continue
        res = json.loads(f.read_text())
        cfg_file = f.parent / "config.yaml"
        family = yaml.safe_load(cfg_file.read_text()).get("family", "FLIP-MCL") if cfg_file.exists() else "FLIP-MCL"
        for test, m in res[ckpt].items():
            rows.append(dict(protocol=proto, family=family, config=name, seed=seed, test=test,
                             best_iter=res["best_iter"], **{k: m.get(k, np.nan) for k in METRICS}))
    return pd.DataFrame(rows)


def summarise(df):
    g = df.groupby(["protocol", "family", "config", "test"])
    agg = g[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = g.size()
    return agg.reset_index()


def to_markdown(s):
    lines = []
    for proto, sp in s.groupby("protocol"):
        lines += [f"\n### {proto}\n", "| config | test set | HTER % (dev thr) | HTER % (test-EER thr, paper) | AUC % | TPR@FPR=1% | APCER % | BPCER % | seeds |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in sp.iterrows():
            f = lambda m: "n/a" if np.isnan(r[f"{m}_mean"]) else f"{100*r[f'{m}_mean']:.2f} ± {100*np.nan_to_num(r[f'{m}_std']):.2f}"
            lines.append(f"| {r.config} | {r.test} | {f('HTER_devthr')} | {f('HTER_eerthr')} | {f('AUC')} | "
                         f"{f('TPR@FPR1')} | {f('APCER')} | {f('BPCER')} | {r.n_seeds} |")
    return "\n".join(lines)


def push_to_mlflow(s):
    mlflow = tracking.init_mlflow()
    from mlflow.tracking import MlflowClient
    client = MlflowClient()
    for (proto, family, name), sp in s.groupby(["protocol", "family", "config"]):
        exp = mlflow.get_experiment_by_name(tracking.experiment_name(proto, family))
        if exp is None:
            continue
        runs = client.search_runs([exp.experiment_id], f"tags.parent_key = '{name}'",
                                  order_by=["attributes.start_time DESC"], max_results=1)
        if not runs:
            continue
        rid = runs[0].info.run_id
        for _, r in sp.iterrows():
            for m in METRICS:
                for st in ["mean", "std"]:
                    v = r[f"{m}_{st}"]
                    if np.isfinite(v):
                        client.log_metric(rid, tracking.safe_key(f"agg_{r.test}/{m}_{st}"), float(v))
            client.set_tag(rid, "n_seeds", str(int(r.n_seeds)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--no_mlflow", action="store_true")
    ap.add_argument("--configs", nargs="+", help="only these config names (glob patterns, e.g. 'dino_*')")
    a = ap.parse_args()
    df = collect(a.ckpt, a.configs)
    if df.empty:
        print("no results yet")
        return
    s = summarise(df)
    out = FLIP_ROOT / "results"
    out.mkdir(exist_ok=True)
    tag = a.ckpt + ("_subset" if a.configs else "")  # a filtered report never overwrites the full one
    df.to_csv(out / f"per_seed_{tag}.csv", index=False)
    s.to_csv(out / f"summary_{tag}.csv", index=False)
    md = to_markdown(s)
    (out / f"summary_{tag}.md").write_text(f"# Results ({a.ckpt} checkpoint, video-level)\n" + md + "\n")
    print(md)
    if not a.no_mlflow:
        try:
            push_to_mlflow(s)
        except Exception as e:
            print("mlflow push failed:", e)


if __name__ == "__main__":
    main()
