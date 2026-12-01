"""Status of the active (or given) training queue.   python -m custom.status [queue.txt]"""
import json
import os
import sys
import time
from pathlib import Path

import yaml

from custom.paths import FLIP_ROOT, MLFLOW_URI, RUNS


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def parse_queue(q):
    seeds, cfgs = None, []
    for line in Path(q).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("seeds:"):
            seeds = [int(s) for s in line[6:].split()]
        else:
            cfgs.append(line)
    return cfgs, seeds or [0, 1, 2]


def fmt_dur(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m"


def main():
    qdir = RUNS / "queues"
    q = sys.argv[1] if len(sys.argv) > 1 else (qdir / "active").read_text().strip() if (qdir / "active").exists() else None
    if not q:
        print("No active queue. Start one with: bash custom/scripts/resume.sh custom/queues/<name>.txt")
        return
    cfgs, seeds = parse_queue(FLIP_ROOT / q)
    runner = not _lock_free(qdir / "runner.lock")
    stop = (qdir / "STOP").exists()
    rows, n = [], {"done": 0, "running": 0, "paused": 0, "pending": 0, "failed": 0}
    remaining_iters, speeds = 0, []
    for c in cfgs:
        cfg = yaml.safe_load((FLIP_ROOT / c).read_text())
        for s in seeds:
            d = RUNS / cfg["protocol"] / cfg["name"] / f"seed{s}"
            p = json.loads((d / "progress.json").read_text()) if (d / "progress.json").exists() else {}
            it, iters = p.get("iter", 0), cfg["iters"]
            if (d / "results.json").exists():
                st, info = "done", f"best dev HTER {100 * p.get('best_dev_HTER', float('nan')):.2f}" if p else ""
            elif p.get("state") == "running" and alive(p.get("pid")):
                st = "running"
                sp = p.get("it_per_s")
                if sp:
                    speeds.append(sp)
                info = f"{p.get('phase')} @ {it}/{iters}" + (f", {sp:.2f} it/s" if sp else "")
            elif (d / "ckpt.pth").exists() or p.get("state") == "paused":
                st, info = "paused", f"{p.get('phase', 'train')} @ {it}/{iters}"
            elif p and p.get("state") == "running":
                st, info = "failed", f"process gone at iter {it}; will resume from last checkpoint"
            else:
                st, info = "pending", ""
            if st != "done":
                remaining_iters += iters - it
            n[st] += 1
            rows.append((cfg["name"], s, st, info))
    print(f"queue {q}   runner: {'ACTIVE' if runner else 'stopped'}{'  (pause requested)' if stop and runner else ''}")
    w = max(len(r[0]) for r in rows) + 2
    for name, s, st, info in rows:
        print(f"  {name:<{w}} seed{s}  {st:<8} {info}")
    print("  " + "  ".join(f"{k} {v}" for k, v in n.items() if v))
    if remaining_iters and speeds:
        gpus = max(1, len(speeds))
        eta = remaining_iters / (sum(speeds) / len(speeds)) / gpus
        print(f"  ETA ~{fmt_dur(eta)} of training on {gpus} GPU(s), plus final evaluations")
    if not runner and (n["paused"] or n["pending"] or n["failed"]):
        active = (qdir / "active").read_text().strip() if (qdir / "active").exists() else None
        print("  continue with: bash custom/scripts/resume.sh" + ("" if active == q else f" {q}"))
    print(f"  MLflow: {MLFLOW_URI}")
    try:
        import subprocess
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,temperature.gpu,power.draw,utilization.gpu,fan.speed",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        st = (qdir / "settings.sh").read_text() if (qdir / "settings.sh").exists() else ""
        for line in q.strip().splitlines():
            i, t, pw, u, fan = [x.strip() for x in line.split(",")]
            cap = next((l.split("=")[1] for l in st.splitlines() if l.startswith(f"MAX_TEMP_{i}=")), None)
            print(f"  GPU {i}: {t} C (cap {cap + ' C' if cap else 'none'}), {float(pw):.0f} W, util {u}%, fan {fan}%")
    except Exception:
        pass


def _lock_free(path):
    import fcntl
    if not path.exists():
        return True
    with open(path) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return True
        except OSError:
            return False


if __name__ == "__main__":
    main()
