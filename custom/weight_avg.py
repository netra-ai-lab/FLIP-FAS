"""Weight-space averaging of finished fine-tuning runs (no training; the deployed model stays one ViT).

  python -m custom.weight_avg --rung dino_ft                    # LODO: soup of seeds 0-2 (alpha 1.0)
  python -m custom.weight_avg --rung dino_ft --protocol Production   # the deployable soup

Seed soup (Wortsman et al. 2022): average the weights of the seed runs, which all start from the same
pretrained DINOv2. WiSE-FT (Wortsman et al. 2022): move the averaged backbone back towards the pretrained
weights,  theta = theta_pre + alpha * (theta_soup - theta_pre),  alpha = 1 is the plain soup. The linear head
is the soup's head. Both target robustness to domain shift without changing inference cost.

Same evaluation as the end of custom/train.py: the threshold is the EER threshold on the (capped) source dev
split, the test sets are scored in full at video level. Each variant is written like a training run,
runs/<protocol>/<rung>_soup_a<NN>_<suffix>/seed0/{config.yaml, results.json, best.pth, artifacts/}, so
custom.compare, custom.report and anything that loads a run's best.pth read it (seed0 there means "soup of the seeds listed in config.yaml: soup_of_seeds").
Re-running skips variants that already have results.json, so it can be stopped and restarted at any time.
"""
import argparse
import json
import os
import time

import torch
import yaml

from custom.compare import row
from custom.data import build_eval_loader
from custom.evaluate import plot_roc_hist
from custom.model import build_model
from custom.paths import FLIP_ROOT, RUNS
from custom.train import evaluate_dev, evaluate_tests

DOMAINS = ["C", "M", "O", "L", "S"]


def soup(state_dicts):
    out = {}
    for k, v in state_dicts[0].items():
        out[k] = torch.stack([sd[k].float() for sd in state_dicts]).mean(0).to(v.dtype) if v.is_floating_point() else v
    return out


def wise(soup_sd, pre_sd, alpha):
    if alpha == 1.0:
        return soup_sd
    return {k: (pre_sd[k].float() + alpha * (v.float() - pre_sd[k].float())).to(v.dtype)
            if k.startswith("backbone.") and v.is_floating_point() else v for k, v in soup_sd.items()}


def run_config(name, protocol, seeds, alphas):
    src_dirs = [RUNS / protocol / name / f"seed{s}" for s in seeds]
    done = lambda a, f: (RUNS / protocol / variant_name(name, a) / "seed0" / f).exists()
    todo = [a for a in alphas if not (done(a, "results.json") and done(a, "best.pth"))]
    if not todo:
        print(f"{name}: all variants done")
        return
    cks = [torch.load(d / "best.pth", map_location="cpu", weights_only=False) for d in src_dirs]
    cfg = cks[0]["cfg"]
    model = build_model(cfg).cuda()  # fresh model = pretrained DINOv2 backbone (head unused)
    pre_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    soup_sd = soup([c["state_dict"] for c in cks])
    amp = cfg.get("amp", True)
    dev_loader, dev_df = build_eval_loader(cfg["dev"], "dev", max_videos_per_ds=cfg.get("dev_max_videos_per_ds"))
    tests = {t: build_eval_loader([t], "test") for t in cfg["tests"]}
    for a in todo:
        t0 = time.time()
        vname = variant_name(name, a)
        out = RUNS / protocol / vname / "seed0"
        (out / "artifacts").mkdir(parents=True, exist_ok=True)
        sd = wise(soup_sd, pre_sd, a)
        model.load_state_dict(sd)
        vcfg = {**cfg, "name": vname, "seed": 0, "soup_of": name, "soup_of_seeds": list(seeds), "wise_alpha": a,
                "source_best_iters": [int(c["iter"]) for c in cks]}
        if done(a, "results.json"):  # evaluated earlier, before the weights were saved: save them only
            thr = json.loads((out / "results.json").read_text())["dev_thr_best"]
            torch.save({"state_dict": sd, "iter": -1, "dev_thr": thr, "cfg": vcfg}, out / "best.pth")
            print(f"{vname}: saved best.pth (thr {thr:.3f} from results.json)", flush=True)
            continue
        dm, thr, _, _ = evaluate_dev(model, dev_loader, dev_df, amp)
        tr, frames = evaluate_tests(model, tests, thr, amp)
        for t, pv in frames.items():
            pv.to_csv(out / "artifacts" / f"scores_best_{t}.csv", index=False)
            plot_roc_hist(pv.score, pv.label, f"{vname} -> {t}", out / "artifacts" / f"roc_{t}.png", thr)
        torch.save({"state_dict": sd, "iter": -1, "dev_thr": thr, "cfg": vcfg}, out / "best.pth")
        (out / "config.yaml").write_text(yaml.safe_dump(vcfg, sort_keys=False))
        res = {"best_iter": -1, "best_dev_HTER": dm["HTER_eerthr"], "dev_thr_best": thr, "dev": dm,
               "best": tr, "last": tr}
        (out / "results.json").write_text(json.dumps(res, indent=1))
        msg = " | ".join(f"{t}: HTER {100 * m['HTER_devthr']:.2f} AUC {100 * m['AUC']:.2f}" for t, m in tr.items())
        print(f"{vname}: dev HTER {100 * dm['HTER_eerthr']:.2f} thr {thr:.3f} | {msg}  ({time.time() - t0:.0f}s)",
              flush=True)
    del model
    torch.cuda.empty_cache()


def variant_name(name, a):
    if "_lodo_" not in name and "_production" not in name:   # e.g. production_fp32_i1500
        return f"{name}_soup_a{round(a * 100):03d}"
    i = name.index("_lodo_") if "_lodo_" in name else name.index("_production")
    return f"{name[:i]}_soup_a{round(a * 100):03d}{name[i:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="dino_ft")
    ap.add_argument("--protocol", default="LODO", choices=["LODO", "Production"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--alphas", nargs="+", type=float, default=[1.0],
                    help="1.0 = plain seed soup (the plan); <1 adds WiSE-FT, dropped after it hurt on C")
    a = ap.parse_args()
    names = [f"{a.rung}_lodo_{t}" for t in DOMAINS] if a.protocol == "LODO" else [f"{a.rung}_production"]
    for n in names:
        run_config(n, a.protocol, a.seeds, a.alphas)
    if a.protocol != "LODO":
        return

    rows = [row("FLIP fp16 (E0), mean of 3 seeds", "lodo_{T}_fp16", a.seeds),
            row(f"{a.rung} (E1), mean of 3 single-seed models", f"{a.rung}_lodo_{{T}}", a.seeds)]
    rows += [row(f"{a.rung} seed soup" + ("" if al == 1.0 else f" + WiSE-FT alpha {al:g}"),
                 variant_name(f"{a.rung}_lodo_{{T}}", al), [0]) for al in a.alphas]
    rows = [r for r in rows if r]
    f = lambda v: f"{v:.2f}"
    base = rows[1]
    lines = ["# Weight averaging screen (LODO, HTER % at the source-dev threshold)", "",
             f"Decision rule: keep if mean held-out HTER improves on {base['label']} by > 1.5 pp and mean unseen "
             "(I/N/W) HTER is not worse.", "",
             "| model | " + " | ".join(f"held-out {t}" for t in DOMAINS) + " | **mean held-out** | unseen I | unseen N "
             "| unseen W | mean unseen | held-out AUC |", "|---|" + "---|" * 11]
    for r in rows:
        d = "" if r is base or r is rows[0] else f" ({r['primary'] - base['primary']:+.2f})"
        lines.append(f"| {r['label']} | " + " | ".join(f(r["held"][t]) for t in DOMAINS) + f" | **{f(r['primary'])}{d}** | "
                     + " | ".join(f(r["unseen"][u]) for u in ["I", "N", "W"]) + f" | {f(r['secondary'])} | {f(r['auc'])} |")
    md = "\n".join(lines)
    p = FLIP_ROOT / "results" / f"weight_avg_{a.rung}.md"
    p.write_text(md + "\n")
    print(md, f"\n-> {p}", sep="\n")


if __name__ == "__main__":
    main()
    os._exit(0)
