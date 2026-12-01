"""Zero-shot CLIP baseline (prompt ensemble, no training): a lower bound for every test set.
  python -m custom.zeroshot --tests C M O L S CA I N W
"""
import argparse
import json

from custom.data import build_eval_loader
from custom.evaluate import compute_metrics
from custom.model import FlipMCL
from custom.paths import RUNS
from custom.train import scored_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="+", default=["C", "M", "O", "L", "S", "CA", "I", "N", "W"])
    ap.add_argument("--max_videos_per_ds", type=int, default=1000)
    a = ap.parse_args()
    model = FlipMCL().cuda().eval()
    res = {}
    for t in a.tests:
        loader, df = build_eval_loader([t], "test", max_videos_per_ds=a.max_videos_per_ds)
        pv = scored_frame(model, loader, df, amp=True)
        res[t] = compute_metrics(pv.score, pv.label, dev_thr=0.5)
        print(t, {k: round(v, 4) for k, v in res[t].items() if isinstance(v, float)}, flush=True)
    out = RUNS / "ZeroShot"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
