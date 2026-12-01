"""Compare recipes on the LODO screen: one row per recipe, best checkpoint, HTER at the source-dev threshold.

  python -m custom.compare                                  # every DINO rung found vs the FLIP fp16 baseline, seed 0
  python -m custom.compare --seeds 0 1 2                    # mean over seeds
  python -m custom.compare --recipes flip_fp16=lodo_{T}_fp16 dino_ft=dino_ft_lodo_{T}

Primary score  = mean HTER over the 5 held-out targets (each LODO run scored on the domain it never saw).
Secondary      = mean HTER over the unseen sets I, N, W (averaged over the 5 LODO runs), and mean held-out AUC.
Decision rule (README): keep a change only if the primary score improves by more than ~1.5 pp.
"""
import argparse
import json

import numpy as np

from custom.paths import FLIP_ROOT, RUNS

DOMAINS = ["C", "M", "O", "L", "S"]
UNSEEN = ["I", "N", "W"]
DEFAULT = {"flip_fp16 (E0)": "lodo_{T}_fp16", "dino_ft (E1)": "dino_ft_lodo_{T}", "dino_aug (E2)": "dino_aug_lodo_{T}",
           "dino_apl (E3)": "dino_apl_lodo_{T}", "dino_proto (E4)": "dino_proto_lodo_{T}"}


def load(name, seeds):
    out = []
    for s in seeds:
        f = RUNS / "LODO" / name / f"seed{s}" / "results.json"
        if f.exists():
            out.append(json.loads(f.read_text())["best"])
    return out


def row(label, pattern, seeds):
    held, held_auc, unseen, n = {}, [], {u: [] for u in UNSEEN}, 0
    for t in DOMAINS:
        rs = load(pattern.format(T=t), seeds)
        n += len(rs)
        if rs:
            held[t] = np.mean([r[t]["HTER_devthr"] for r in rs]) * 100
            held_auc.append(np.mean([r[t]["AUC"] for r in rs]) * 100)
            for u in UNSEEN:
                unseen[u] += [r[u]["HTER_devthr"] * 100 for r in rs if u in r]
    if not held:
        return None
    full = len(held) == len(DOMAINS)
    return dict(label=label, held=held, primary=np.mean(list(held.values())) if full else np.nan,
                unseen={u: np.mean(v) for u, v in unseen.items() if v},
                secondary=np.mean([np.mean(v) for v in unseen.values() if v]) if full else np.nan,
                auc=np.mean(held_auc) if full else np.nan, n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--recipes", nargs="+", help="label=pattern with {T} for the held-out domain")
    ap.add_argument("--out", default="compare_screen")
    a = ap.parse_args()
    recipes = dict(r.split("=", 1) for r in a.recipes) if a.recipes else DEFAULT
    rows = [r for r in (row(k, v, a.seeds) for k, v in recipes.items()) if r]
    f = lambda v: "–" if v is None or np.isnan(v) else f"{v:.2f}"
    lines = [f"# Recipe comparison (LODO, best checkpoint, HTER % at source-dev threshold, seeds {' '.join(map(str, a.seeds))})", "",
             "| recipe | " + " | ".join(f"held-out {t}" for t in DOMAINS) + " | **primary: mean held-out** | "
             + " | ".join(f"unseen {u}" for u in UNSEEN) + " | secondary: mean unseen | held-out AUC | runs |",
             "|---|" + "---|" * (len(DOMAINS) + len(UNSEEN) + 4)]
    base = rows[0]["primary"] if rows else np.nan
    for r in rows:
        d = "" if r is rows[0] or np.isnan(r["primary"]) else f" ({r['primary'] - base:+.2f})"
        lines.append(f"| {r['label']} | " + " | ".join(f(r["held"].get(t)) for t in DOMAINS)
                     + f" | **{f(r['primary'])}{d}** | " + " | ".join(f(r["unseen"].get(u)) for u in UNSEEN)
                     + f" | {f(r['secondary'])} | {f(r['auc'])} | {r['n']} |")
    md = "\n".join(lines)
    out = FLIP_ROOT / "results" / f"{a.out}_seeds{''.join(map(str, a.seeds))}.md"
    out.write_text(md + "\n")
    print(md)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
