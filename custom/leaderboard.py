"""One leaderboard from stored scores only (nothing is re-scored, no GPU).

    python -m custom.leaderboard            -> results/leaderboard.md

Boards: real-world hold-out (70 %), CelebA-Spoof official test, public unseen sets (I, N, W),
OULU-NPU protocols 1-4.  One checkpoint per model family; all checkpoints are in
results/benchmarks/summary.md.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from custom.calibrate_realworld import thr_at_rate
from custom.eval_external_realworld import main_group
from custom.evaluate import at_threshold, eer_threshold
from custom.paths import FLIP_ROOT, RUNS
from custom.rw_select import DEV_DIR, dev_mask

E = FLIP_ROOT / "external" / "eval"
RW = FLIP_ROOT / "results" / "realworld"
NEW = "Production/production_fp32_i1500/seed0"

# name: (real-world scores, public results.json, name in benchmarks summary, trained on I, what it is)
MODELS = {
    "Our new FLIP": (DEV_DIR / "Production__production_fp32_i1500__seed0/scores_realworld.csv",
                     RUNS / NEW / "results.json", "Our new FLIP", False, "ours, CLIP ViT-B/16"),
    "Our DINOv2": (RW / "production/scores_DINOv2.csv", E / "ours_DINOv2/results.json", "Our DINOv2", False,
                   "ours, DINOv2 ViT-B/14"),
    "Official FLIP-MCL": (E / "flip_official_noI/scores_realworld.csv", E / "flip_official_noI/results.json",
                          "Official FLIP-MCL (no Replay)", False, "paper checkpoint, CLIP ViT-B/16"),
    "MVP-FAS": (E / "mvpfas_noC/scores_realworld.csv", E / "mvpfas_noC/results.json", "MVP-FAS (no CASIA)", True,
                "paper checkpoint, CLIP ViT-B/16"),
    "MiniFASNet": (E / "MiniFASNet/scores_realworld.csv", E / "MiniFASNet/results.json", "MiniFASNet", False,
                   "Silent-Face, 0.9 M parameters"),
    "ResNet-18": (E / "resnet18_celeba/scores_realworld.csv", E / "resnet18_celeba/results.json", "ResNet-18", False,
                  "public CelebA-Spoof model"),
    "hairymax": (E / "hairymax_print-replay/scores_realworld.csv", E / "hairymax_print-replay/results.json",
                 "hairymax", False, "public CelebA-Spoof model, 0.5 M parameters"),
    "Tiny ViT": (E / "tinyvit_celeba/scores_realworld.csv", E / "tinyvit_celeba/results.json", "Tiny ViT", False,
                 "public CelebA-Spoof model, 0.5 M parameters"),
}


def collect():
    base = main_group()
    dev = dev_mask(base)
    y = base.label.values
    bench = json.loads((FLIP_ROOT / "results/benchmarks/summary.json").read_text())
    rows = {}
    for name, (rw, pub, bname, on_i, what) in MODELS.items():
        s = pd.read_csv(rw)
        s = s[s.group == "main"] if "group" in s else s
        s = s.set_index("name").loc[base.name].score.values
        r = at_threshold(s[~dev], y[~dev], eer_threshold(s[dev], y[dev])[0])
        r5 = at_threshold(s[~dev], y[~dev], thr_at_rate(s[dev], y[dev], "bpcer", 0.05))
        p = json.loads(pub.read_text())["best"]
        b = bench[bname]
        rows[name] = dict(
            what=what,
            rw_auc=100 * roc_auc_score(y[~dev], s[~dev]), rw_hter=50 * (r["APCER"] + r["BPCER"]),
            rw_apcer=100 * r["APCER"], rw_bpcer=100 * r["BPCER"], rw_apcer5=100 * r5["APCER"],
            ca_auc=100 * b["celeba"]["AUC"], ca_eer=100 * b["celeba"]["EER"], ca_tpr1=100 * b["celeba"]["TPR1"],
            ca_tpr01=100 * b["celeba"]["TPR01"], on_ca=b["trained_on_celeba"],
            I=None if on_i else 100 * p["I"]["HTER_devthr"], N=100 * p["N"]["HTER_devthr"],
            W=100 * p["W"]["HTER_devthr"],
            oulu=[100 * b["oulu"][k]["ACER"][0] for k in "1234"], on_o=b["trained_on_oulu"])
        rows[name]["nw"] = (rows[name]["N"] + rows[name]["W"]) / 2
        rows[name]["o_mean"] = float(np.mean(rows[name]["oulu"]))
    n = (int((~dev).sum()), int(y[~dev].sum()), int((1 - y[~dev]).sum()))
    return rows, n


def ranks(rows, key, reverse=False):
    order = sorted(rows, key=lambda k: rows[k][key], reverse=reverse)
    return {k: i + 1 for i, k in enumerate(order)}, order


def b(name, text):
    return f"**{text}**" if name.startswith("Our") else str(text)


def main():
    rows, (n, n_real, n_att) = collect()
    r_rw, o_rw = ranks(rows, "rw_hter")
    r_ca, o_ca = ranks(rows, "ca_eer")
    r_nw, o_nw = ranks(rows, "nw")
    r_o, o_o = ranks(rows, "o_mean")
    md = ["# Leaderboard: our models against outside models", "",
          "Lower error is better everywhere; higher AUC is better. Our models are in bold. "
          "Built by `python -m custom.leaderboard` from stored scores.", "",
          "## Overall", "",
          "Rank on each board (1 = best). Sorted by the real-world rank.", "",
          "| Model | Real-world | CelebA-Spoof test | Public unseen (N, W) | OULU-NPU | What it is |",
          "|---|---|---|---|---|---|"]
    for k in o_rw:
        v = rows[k]
        md.append(f"| {b(k, k)} | {r_rw[k]} ({v['rw_hter']:.1f} % HTER) | {r_ca[k]} ({v['ca_eer']:.1f} % EER) | "
                  f"{r_nw[k]} ({v['nw']:.1f} % HTER) | {r_o[k]} ({v['o_mean']:.1f} % ACER) | {v['what']} |")

    md += ["", "## Board 1: our real-world data", "",
           f"Hold-out part: {n:,} images ({n_real:,} real, {n_att:,} attack), 70 % of persons/sessions. "
           "Each model's threshold is set on the other 30 % and applied here unchanged. "
           "No model was trained on this data.", "",
           "| Rank | Model | AUC % | HTER % | Attacks accepted % | Real faces rejected % | "
           "Attacks accepted % when 5 % of real faces are rejected |", "|---|---|---|---|---|---|---|"]
    for k in o_rw:
        v = rows[k]
        md.append(f"| {r_rw[k]} | {b(k, k)} | {v['rw_auc']:.2f} | {b(k, format(v['rw_hter'], '.2f'))} | "
                  f"{v['rw_apcer']:.1f} | {v['rw_bpcer']:.1f} | {v['rw_apcer5']:.1f} |")

    md += ["", "## Board 2: CelebA-Spoof official test (standard benchmark)", "",
           "67,165 images, the dataset's official intra-dataset test list. `*` = not trained on CelebA-Spoof.", "",
           "| Rank | Model | AUC % | EER % | Real faces accepted % at 1 % attacks accepted | "
           "Real faces accepted % at 0.1 % attacks accepted |", "|---|---|---|---|---|---|"]
    for k in o_ca:
        v = rows[k]
        md.append(f"| {r_ca[k]} | {b(k, k)}{'' if v['on_ca'] else ' *'} | {v['ca_auc']:.2f} | "
                  f"{b(k, format(v['ca_eer'], '.2f'))} | {v['ca_tpr1']:.1f} | {v['ca_tpr01']:.1f} |")

    md += ["", "## Board 3: public datasets no model was trained on", "",
           "HTER % at the threshold from our development split. I = Replay-Attack, N = NUAA, W = in-the-wild set. "
           "Ranked by the mean of N and W, the two sets every model can be tested on fairly.", "",
           "| Rank | Model | N | W | Mean N, W | I |", "|---|---|---|---|---|---|"]
    for k in o_nw:
        v = rows[k]
        i = "trained on it" if v["I"] is None else f"{v['I']:.1f}"
        md.append(f"| {r_nw[k]} | {b(k, k)} | {v['N']:.1f} | {v['W']:.1f} | {b(k, format(v['nw'], '.1f'))} | {i} |")

    md += ["", "## Board 4: OULU-NPU protocols 1-4 (internal comparison only)", "",
           "ACER %. `+` = trained on OULU-NPU, so the test is not new to the model. Our copy of the data is not the "
           "official release, so these numbers cannot be compared with published ones.", "",
           "| Rank | Model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 | Mean |", "|---|---|---|---|---|---|---|"]
    for k in o_o:
        v = rows[k]
        md.append(f"| {r_o[k]} | {b(k, k)}{' +' if v['on_o'] else ''} | " + " | ".join(f"{x:.1f}" for x in v["oulu"])
                  + f" | {b(k, format(v['o_mean'], '.1f'))} |")

    md += ["", "## Notes", "",
           "- Our new FLIP = full precision, 1,500 steps, seed 0 (`runs/" + NEW + "`). "
           "Our DINOv2 = the exported DINOv2 model.",
           "- Official FLIP-MCL and MVP-FAS each publish four checkpoints. The one used here is the one that scored "
           "best on the 30 % real-world part (FLIP-MCL: trained without Replay-Attack; MVP-FAS: trained without "
           "CASIA). All four of each are in `results/benchmarks/summary.md`.",
           "- Outside-model numbers are our reproduction with our pipeline, not the authors' reported numbers.",
           "- Standard cross-dataset test (train on three of OULU / CASIA / Replay / MSU, test on the fourth) is "
           "missing: it needs the officially licensed copies of those datasets."]
    out = FLIP_ROOT / "results" / "leaderboard.md"
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
