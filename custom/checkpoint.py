"""Pause/resume support for long training queues.

- save_atomic(): writes to <path>.tmp and then os.replace()s it, so a crash mid-save never corrupts the
  last good checkpoint.
- GracefulStop: SIGTERM/SIGINT set a flag. The training loop finishes its step, saves and exits with
  EXIT_PAUSED. A second signal falls back to the default (immediate) behaviour.
- RNG capture/restore, config hashing and the small progress.json that status.py reads.
"""
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

EXIT_PAUSED = 75  # EX_TEMPFAIL: "try again later"


def save_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def cfg_hash(cfg):
    return hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()[:12]


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def ignore_signals_in_worker(*_):
    """DataLoader worker_init_fn: only the main process reacts to Ctrl-C / SIGTERM, so a pause never
    kills workers mid-batch (which would crash the main process before it can save)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


class GracefulStop:
    def __init__(self):
        self.requested = False
        self.signame = None
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self._handler)

    def _handler(self, signum, frame):
        if self.requested:  # second signal: stop waiting
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            return
        self.requested = True
        self.signame = signal.Signals(signum).name
        print(f"\n[pause] {self.signame} received: will save a checkpoint and exit after the current step",
              flush=True)

    def __call__(self):
        return self.requested


class Interrupted(Exception):
    """Raised from inside an evaluation loop when a pause was requested."""


class Progress:
    """runs/.../seedN/progress.json: a small, frequently updated status file for status.py."""

    def __init__(self, out_dir, iters):
        self.path = Path(out_dir) / "progress.json"
        self.iters = iters
        self.t_start, self.it_start = time.time(), None
        self.data = {}

    def update(self, **kw):
        self.data.update(kw, iters=self.iters, updated=time.time(), pid=os.getpid())
        it = self.data.get("iter")
        if it is not None:
            if self.it_start is None:
                self.it_start, self.t_start = it, time.time()
            elif it > self.it_start:
                self.data["it_per_s"] = (it - self.it_start) / max(time.time() - self.t_start, 1e-6)
        write_json_atomic(self.data, self.path)
