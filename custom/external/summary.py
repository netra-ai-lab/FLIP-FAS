"""Tables for the outside-model benchmark: results/external/summary.md (+ summary.csv).

  python -m custom.external.summary            # reads external/eval/*/results.json, results/external/realworld.json
  python -m custom.external.summary --speed    # also measures CPU latency (4 threads, one face) -> speed.json

Marks:  * = the model was trained on this dataset (not a fair test)
        ~ = no un-cropped frames exist for this set, so the model got our ready-made face crop instead of its own
            crop rule (a handicap for models that expect a wide crop)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from custom.external.crops import EXT, NATIVE
from custom.paths import FLIP_ROOT

RES = FLIP_ROOT / "results" / "external"
TESTS = ["C", "M", "O", "L", "S", "CA", "I", "N", "W"]
ORDER = ["ours_FLIP", "ours_DINOv2", "flip_official_noC", "flip_official_noM", "flip_official_noI", "flip_official_noO",
         "mvpfas_noC", "mvpfas_noM", "mvpfas_noI", "mvpfas_noO", "MiniFASNet", "hairymax_bin",
         "hairymax_print-replay", "resnet18_celeba", "tinyvit_celeba", "tinyvit_celeba_gray"]
OURS_TRAINED = ["C", "M", "O", "L", "S", "CA"]


def load():
    res = {}
    for f in (EXT / "eval").glob("*/results.json"):
        r = json.loads(f.read_text())
        if r["model"].startswith("ours_"):
            r["trained_on"] = OURS_TRAINED
        res[r["model"]] = r
    return {k: res[k] for k in ORDER if k in res}


def mark(r, t):
    m = "*" if t in r["trained_on"] else ""
    if any(c != "stored" for c in r["crop_modes"]) and t not in NATIVE:
        m += "~"
    return m


def table(res, key, title):
    lines = [f"### {title}", "", "| model | " + " | ".join(TESTS) + " | mean N, W |", "|---|" + "---|" * (len(TESTS) + 1)]
    for n, r in res.items():
        cells = [f"{100 * r['best'][t][key]:.1f}{mark(r, t)}" for t in TESTS]
        clean = np.mean([r["best"][t][key] for t in ["N", "W"]])
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {100 * clean:.1f} |")
    return lines + [""]


def speed(models):
    """Median ms for one face on CPU with 4 threads (model only, input already prepared)."""
    import torch
    from custom.external.adapters import REGISTRY
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    out = {}
    for n in models:
        a = REGISTRY[n]()
        try:
            a.to("cpu", threads=4)
        except TypeError:
            a.to("cpu")
        img = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
        batch = {m: a.tf(m, img, False)[None] for m in a.modes}
        t = []
        for i in range(60):
            t0 = time.perf_counter()
            a.p_real(batch)
            t.append(time.perf_counter() - t0)
        out[n] = 1000 * float(np.median(t[10:]))
        print(n, f"{out[n]:.1f} ms", flush=True)
    (RES / "speed.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    res = load()
    if args.speed:
        speed([n for n in res if not n.startswith(("mvpfas", "flip_official"))])
    sp = json.loads((RES / "speed.json").read_text()) if (RES / "speed.json").exists() else {}
    ours_sp = json.loads((FLIP_ROOT / "results/realworld/production/speed.json").read_text())
    rw = json.loads((RES / "realworld.json").read_text()) if (RES / "realworld.json").exists() else {}
    failed = json.loads((EXT / "eval/failed.json").read_text()) if (EXT / "eval/failed.json").exists() else {}

    md = ["# Outside pretrained models, scored with our pipeline", "",
          "Video-level scores (mean P(real) over a video's frames), test splits in full, metrics from custom/evaluate.py.",
          "`*` = the model was trained on this dataset, so the cell is not a fair test. "
          "`~` = the model got our ready-made face crop, not its own crop rule (no un-cropped frames exist for that set).",
          "N and W are the cleanest public comparison: nobody trained on them and every model gets its own crop.", "",
          "## Models", "", "| model | what it is | parameters (M) | CPU ms per face (4 threads) | published threshold on P(real) |",
          "|---|---|---|---|---|"]
    for n, r in res.items():
        which = n.split("_", 1)[1] if n.startswith("ours_") else None
        ms = ours_sp.get(which, {}).get("onnx_cpu_4t", {}).get("median_ms") if which else sp.get(n)
        if ms is None and n.startswith(("flip_official", "mvpfas")):
            ms_s = "about as ours_FLIP (same CLIP ViT-B/16)"
        else:
            ms_s = f"{ms:.1f}" if ms is not None else "n/a"
        pm = f"{r['params_m']:.1f}" if r.get("params_m") else ("86" if which else "n/a")
        md.append(f"| {n} | {r['note']} | {pm} | {ms_s} | {r['shipped_thr']:.3f} |")
    md += ["", "## Public test sets", ""]
    md += table(res, "AUC", "AUC % (threshold-free)")
    md += table(res, "HTER_eerthr", "HTER % at each test set's own EER threshold (paper protocol, optimistic)")
    md += table(res, "HTER_devthr", "HTER % at our rule: EER threshold of the pooled source-dev split (C, M, O, L, S, CA dev)")
    md += table(res, "HTER_shipped", "HTER % at the model's published threshold")
    md += table(res, "TPR@FPR1", "Real faces accepted when at most 1 % of attacks are accepted (TPR@FPR=1 %)")
    if rw:
        md += ["## Private real-world set (70 % test parts, 20 splits, mean ± std)", "",
               "Main group, split by person/session; thresholds are fitted on the 30 % calibration part only. "
               "Every outside model got the stored 160x160 crop (`~`). Our two models use their stored scores (not re-scored).", "",
               "| model | AUC | HTER, EER threshold from calibration | HTER at published threshold | attacks accepted at <= 5 % real rejected | real rejected at <= 5 % attacks accepted |",
               "|---|---|---|---|---|---|"]
        pm = lambda r, k: f"{100 * r[k][0]:.2f} ± {100 * r[k][1]:.2f}"
        for n in ORDER:
            if n in rw:
                r = rw[n]
                md.append(f"| {n} | {pm(r, 'AUC')} | {pm(r, 'eer/HTER')} | {pm(r, 'shipped/HTER')} | "
                          f"{pm(r, 'bpcer5/APCER')} | {pm(r, 'apcer5/BPCER')} |")
        md.append("")
    if failed:
        md += ["## Not scored", ""] + [f"- {k}: {v}" for k, v in failed.items()] + [""]
    (RES / "summary.md").write_text("\n".join(md))
    rows = [dict(model=n, test=t, trained_on=t in r["trained_on"], own_crop="~" not in mark(r, t), **{
        k: r["best"][t].get(k) for k in ["AUC", "EER", "HTER_eerthr", "HTER_devthr", "HTER_shipped", "APCER", "BPCER",
                                         "TPR@FPR1", "n_real", "n_spoof"]}) for n, r in res.items() for t in TESTS]
    pd.DataFrame(rows).to_csv(RES / "summary.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
