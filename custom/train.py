"""Train a face anti-spoofing model on arbitrary source domains, select on source dev, test on target/unseen sets.

  python -m custom.train --config custom/configs/lodo_M_fp16.yaml --seed 0
  python -m custom.train --config custom/configs/dino_ft_lodo_M.yaml --seed 0 --iters 50 --eval_every 25 --smoke

Models: `model: flip_mcl` (default, custom/model.py) or `model: dino` (custom/models_dino.py).

Pause / resume: SIGTERM or Ctrl-C saves runs/.../seedN/ckpt.pth and exits with code 75. Starting the same
command again continues from that checkpoint (same MLflow run). A full checkpoint is also written every
`ckpt_minutes` (default 10), so a hard power-off loses at most that much. --no_resume starts over.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from custom import tracking
from custom.checkpoint import (EXIT_PAUSED, GracefulStop, Interrupted, Progress, cfg_hash, rng_state,
                               save_atomic, set_rng_state)
from custom.data import build_eval_loader, build_train_stream
from custom.evaluate import compute_metrics, eer_threshold, plot_roc_hist, predict
from custom.model import build_model
from custom.paths import RUNS


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class Meter:
    def __init__(self):
        self.sum, self.n = {}, {}

    def add(self, **kw):
        for k, v in kw.items():
            self.sum[k] = self.sum.get(k, 0.0) + float(v)
            self.n[k] = self.n.get(k, 0) + 1

    def avg(self, reset=True):
        out = {k: self.sum[k] / self.n[k] for k in self.sum}
        if reset:
            self.sum, self.n = {}, {}
        return out


class Logger:
    """Writes metrics.jsonl and mirrors to MLflow (if enabled); never crashes training on log errors.
    On resume, rows after the checkpoint step are dropped so the file has no duplicates."""

    def __init__(self, out_dir, mlflow=None, resume_step=None):
        path = out_dir / "metrics.jsonl"
        if resume_step is not None and path.exists():
            keep = []
            for l in path.read_text(errors="replace").splitlines():
                try:  # a hard power-off can leave a torn or NUL-filled last line: drop it
                    if json.loads(l)["step"] <= resume_step:
                        keep.append(l)
                except (ValueError, KeyError, TypeError):
                    pass
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(l + "\n" for l in keep))
            os.replace(tmp, path)
        self.f = open(path, "a")
        self.mlflow = mlflow

    def log(self, step, metrics):
        self.f.write(json.dumps(dict(step=step, time=time.time(), **metrics)) + "\n")
        self.f.flush()
        if self.mlflow:
            try:
                self.mlflow.log_metrics({tracking.safe_key(k): float(v) for k, v in metrics.items()
                                         if v is not None and np.isfinite(v)}, step=step)
            except Exception as e:  # server hiccup -> keep training
                print("mlflow log failed:", e)


def scored_frame(model, loader, df, amp, should_stop=None):
    pv = predict(model, loader, amp=amp, should_stop=should_stop)
    names = pd.factorize(df.video_id)[1]
    pv["video_id"] = names[pv.video_idx.values]
    pv["dataset"] = pv.video_id.str.split("/").str[0]
    return pv


def evaluate_dev(model, dev_loader, dev_df, amp, should_stop=None):
    pv = scored_frame(model, dev_loader, dev_df, amp, should_stop)
    thr, _ = eer_threshold(pv.score.values, pv.label.values)
    m = compute_metrics(pv.score, pv.label, dev_thr=thr)
    per = {}
    for ds, g in pv.groupby("dataset"):
        if g.label.nunique() == 2:
            per[f"dev_{ds}/AUC"] = compute_metrics(g.score, g.label)["AUC"]
    return m, thr, per, pv


def evaluate_tests(model, tests, dev_thr, amp, should_stop=None):
    res, frames = {}, {}
    for name, (loader, df) in tests.items():
        pv = scored_frame(model, loader, df, amp, should_stop)
        res[name] = compute_metrics(pv.score, pv.label, dev_thr=dev_thr)
        frames[name] = pv
    return res, frames


TEST_KEYS = ["HTER_devthr", "HTER_eerthr", "AUC", "EER", "TPR@FPR1", "APCER", "BPCER", "ACER"]


class ThermalGovernor:
    """Keeps this process's GPU at or below `max_temp` degC by sleeping between training steps.
    Set per GPU in runs/queues/settings.sh (MAX_TEMP_<gpu>=75) -> env FAS_MAX_TEMP. Off when unset."""

    def __init__(self, max_temp):
        self.max = float(max_temp) if max_temp else None
        self.sleep, self.temp = 0.0, None

    def step(self, it):
        if self.max is None:
            return
        if it % 10 == 0:
            try:
                self.temp = torch.cuda.temperature()
            except Exception:
                self.max = None
                return
            # symmetric integral control: the sleep grows above the cap and shrinks below it at the same rate
            # (the old rule shrank it only below cap - 3 and by 10 ms per check, so after one hot spike it stayed
            # high for thousands of steps: 0.64 it/s on a power-capped GPU 1 sitting at 74 C, 2026-11-30)
            self.sleep = min(3.0, max(0.0, self.sleep + 0.03 * (self.temp - self.max)))
        if self.sleep > 0:
            time.sleep(self.sleep)


def build_scheduler(opt, cfg):
    sc = cfg.get("sched")
    if not sc:
        return None
    warm, total = int(sc.get("warmup", 0)), cfg["iters"]
    floor = float(sc.get("min_ratio", 0.0))

    def make(start, n):  # warmup + cosine over steps [start, start + n)
        def f(step):  # step = number of optimizer steps taken so far
            if step < start:
                return 0.0
            s = step - start
            if s < warm:
                return (s + 1) / warm
            t = (s - warm) / max(1, n - warm)
            return floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * min(1.0, t)))
        return f
    lp = int(cfg.get("dino", {}).get("lp_iters", 0)) if cfg.get("model") == "dino" else 0
    if not lp:
        return torch.optim.lr_scheduler.LambdaLR(opt, make(0, total))
    # LP-FT: head on the normal schedule; backbone at lr 0 for the first lp steps, then its own warmup + cosine
    return torch.optim.lr_scheduler.LambdaLR(
        opt, [make(0, total) if g.get("kind") == "head" else make(lp, total - lp) for g in opt.param_groups])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--eval_every", type=int)
    ap.add_argument("--test_every", type=int)
    ap.add_argument("--parent_run_id")
    ap.add_argument("--out_dir")
    ap.add_argument("--no_mlflow", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="log to <family>/Smoke, small eval caps")
    ap.add_argument("--no_resume", action="store_true", help="ignore (and move aside) an existing ckpt.pth")
    ap.add_argument("--force_resume", action="store_true", help="resume even if the config changed")
    ap.add_argument("--ckpt_minutes", type=float, default=10.0)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    for k in ["iters", "eval_every", "test_every"]:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.smoke:
        cfg["protocol"], cfg["dev_max_videos_per_ds"], cfg["test_max_videos_per_ds"] = "Smoke", 100, 100
    cfg["seed"] = args.seed
    out_dir = Path(args.out_dir or RUNS / cfg["protocol"] / cfg["name"] / f"seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stop = GracefulStop()
    progress = Progress(out_dir, cfg["iters"])
    h = cfg_hash(cfg)

    # ---------------------------------------------------------------- resume?
    ck_path, state = out_dir / "ckpt.pth", None
    if ck_path.exists():
        if args.no_resume:
            ck_path.rename(out_dir / f"ckpt.discarded_{int(time.time())}.pth")
        else:
            state = torch.load(ck_path, map_location="cpu", weights_only=False)
            if state["cfg_hash"] != h and not args.force_resume:
                sys.exit(f"{ck_path}: config changed since this checkpoint (hash {state['cfg_hash']} -> {h}). "
                         f"Use --force_resume to continue anyway or --no_resume to start over.")
            print(f"[resume] {ck_path} at iter {state['iter']} (phase {state['phase']})", flush=True)
    if (out_dir / "results.json").exists() and state is None and not args.no_resume:
        print(f"{out_dir}/results.json exists: this run is already finished.")
        return
    start_it = state["iter"] if state else 0
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    set_seed(args.seed)
    if os.environ.get("FAS_DETERMINISTIC") == "1":  # slower; for reproducibility tests only
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp = cfg.get("amp", True)

    # ---------------------------------------------------------------- data
    if cfg.get("manifests"):  # alternative crop set (custom/prep/align_faces.py); read by data.load_manifest
        os.environ["FAS_MANIFESTS"] = str(cfg["manifests"])
    if cfg.get("manifests_extra"):
        os.environ["FAS_MANIFESTS_EXTRA"] = ",".join(cfg["manifests_extra"])
    stream = build_train_stream(cfg, args.seed, start_it)
    counts = dict(stream.counts)
    dev_loader, dev_df = build_eval_loader(cfg["dev"], "dev", max_videos_per_ds=cfg.get("dev_max_videos_per_ds"))
    tests = {t: build_eval_loader([t], "test", max_videos_per_ds=cfg.get("test_max_videos_per_ds"))
             for t in cfg["tests"]}
    counts.update({"n_dev_videos": dev_df.video_id.nunique()})
    counts.update({f"n_test_{t}_videos": df.video_id.nunique() for t, (_, df) in tests.items()})
    print(json.dumps(counts, indent=1))

    # ---------------------------------------------------------------- model
    model = build_model(cfg).cuda()
    if cfg.get("init_from"):  # E11: start from another FLIP-MCL checkpoint (a resume overwrites this below)
        from custom.external.adapters import safe_load
        print("init_from:", cfg["init_from"], model.load_state_dict(safe_load(Path(__file__).resolve().parents[1] / cfg["init_from"])["state_dict"]),
              flush=True)
    if cfg.get("model", "flip_mcl") == "flip_mcl":
        for p in model.parameters():
            p.requires_grad = True
    opt_cls = torch.optim.Adam if cfg.get("optimizer", "adam") == "adam" else torch.optim.AdamW
    opt = opt_cls(model.param_groups(cfg), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = build_scheduler(opt, cfg)
    w = cfg.get("loss_weights", {"cls": 1.0, "simclr": 1.0, "mse": 1.0})
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    counts["n_trainable_params"] = n_train
    print(f"trainable params: {n_train/1e6:.1f}M", flush=True)

    best = dict(score=(np.inf, -np.inf), it=0, thr=0.5)
    thr = 0.5
    if state is not None and state["phase"] == "train":
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if sched is not None and state.get("sched") is not None:
            sched.load_state_dict(state["sched"])
        set_rng_state(state["rng"])
    if state is not None:
        best, thr = state["best"], state["last_thr"]
        best["score"] = tuple(best["score"])

    # ---------------------------------------------------------------- mlflow
    mlflow, run_id = None, state.get("mlflow_run_id") if state else None
    if not args.no_mlflow:
        try:
            mlflow = tracking.init_mlflow()
            mlflow.enable_system_metrics_logging()
            if run_id:
                mlflow.start_run(run_id=run_id)
                mlflow.set_tag("resumed_at_iter", str(start_it))
            else:
                exp_id = tracking.get_experiment_id(cfg)
                parent = args.parent_run_id or tracking.get_or_create_parent(cfg)
                mlflow.start_run(experiment_id=exp_id, run_name=f"{cfg['name']}-seed{args.seed}", tags={
                    "mlflow.parentRunId": parent, "role": "seed", "protocol": cfg["protocol"],
                    "family": cfg.get("family", "FLIP-MCL"), "model": cfg.get("model", "flip_mcl"),
                    "target": str(cfg.get("target", "all")), "sources": ",".join(cfg["sources"]),
                    "seed": str(args.seed), "code_hash": tracking.code_hash(),
                    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "out_dir": str(out_dir)})
                mlflow.log_params({**tracking.flatten(cfg), **counts})
                mlflow.log_artifact(str(out_dir / "config.yaml"))
                run_id = mlflow.active_run().info.run_id
        except Exception as e:
            print("MLflow disabled:", e)
            mlflow = None
    log = Logger(out_dir, mlflow, resume_step=start_it if state else None)

    # ---------------------------------------------------------------- checkpoint helpers
    last_save = [time.time()]

    def save_ckpt(it, phase="train", redo_eval_at=None):
        obj = {"iter": it, "phase": phase, "best": best, "last_thr": thr, "mlflow_run_id": run_id,
               "cfg_hash": h, "cfg": cfg, "redo_eval_at": redo_eval_at, "saved": time.time()}
        if phase == "train":
            obj.update(model=model.state_dict(), opt=opt.state_dict(),
                       sched=sched.state_dict() if sched is not None else None, rng=rng_state())
        t = time.time()
        save_atomic(obj, ck_path)
        last_save[0] = time.time()
        print(f"[ckpt] iter {it} saved in {time.time() - t:.1f}s", flush=True)

    def pause_and_exit(it, phase="train", redo_eval_at=None):
        save_ckpt(it, phase, redo_eval_at)
        progress.update(state="paused", phase=phase, iter=it)
        print(f"[pause] paused at iter {it} ({phase}); run the same command to resume", flush=True)
        if mlflow:
            try:
                mlflow.end_run(status="KILLED")
            except Exception:
                pass
        sys.exit(EXIT_PAUSED)

    def do_eval(it):
        """Dev check (+ capped test check). Raises Interrupted if a pause is requested mid-way."""
        nonlocal best, thr
        dm, thr_new, per, _ = evaluate_dev(model, dev_loader, dev_df, amp, stop)
        thr = thr_new
        score = (dm["HTER_devthr"], dm.get("AUC", 0))
        is_best = score[0] < best["score"][0] or (score[0] == best["score"][0] and score[1] > best["score"][1])
        if is_best:
            best = dict(score=score, it=it, thr=thr)
            save_atomic({"state_dict": model.state_dict(), "iter": it, "dev_thr": thr, "cfg": cfg},
                        out_dir / "best.pth")
        log.log(it, {"dev/HTER": dm["HTER_devthr"], "dev/AUC": dm.get("AUC"), "dev/EER": dm.get("EER"),
                     "dev/thr": thr, "best/dev_HTER": best["score"][0], "best/iter": best["it"], **per})
        print(f"  [dev] it {it} HTER {dm['HTER_devthr']*100:.2f} AUC {dm.get('AUC', 0)*100:.2f} "
              f"(best {best['score'][0]*100:.2f} @ {best['it']})", flush=True)
        if it % cfg.get("test_every", cfg["eval_every"]) == 0 or it == cfg["iters"]:
            tr, _ = evaluate_tests(model, tests, thr, amp, stop)
            log.log(it, {f"test_{t}/{k}": r[k] for t, r in tr.items() for k in TEST_KEYS if k in r})
            print("  [test] " + " | ".join(f"{t}: HTER {r.get('HTER_devthr', np.nan)*100:.2f} "
                                           f"AUC {r.get('AUC', np.nan)*100:.2f}" for t, r in tr.items()), flush=True)

    # ---------------------------------------------------------------- train
    phase = state["phase"] if state else "train"
    if phase == "train":
        if state is not None and state.get("redo_eval_at"):
            try:
                do_eval(state["redo_eval_at"])
            except Interrupted:
                pause_and_exit(start_it, redo_eval_at=state["redo_eval_at"])
        meter, t0, it0 = Meter(), time.time(), start_it
        governor = ThermalGovernor(os.environ.get("FAS_MAX_TEMP"))
        if governor.max is not None:
            print(f"[thermal] keeping GPU at <= {governor.max:.0f} C", flush=True)
        progress.update(state="running", phase="train", iter=start_it, mlflow_run_id=run_id)
        for it in range(start_it + 1, cfg["iters"] + 1):
            model.train()
            batch = {k: v.cuda(non_blocking=True) for k, v in next(stream).items()
                     if k in ("x", "v1", "v2", "y")}
            y = batch["y"]
            if hasattr(model, "set_iter"):
                model.set_iter(it)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits, aux = model.training_step(batch)
            l_cls = F.cross_entropy(logits.float(), y, label_smoothing=float(cfg.get("label_smoothing", 0.0)))
            loss = w.get("cls", 1.0) * l_cls
            for k, v in aux.items():
                loss = loss + w.get(k, 1.0) * v
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            model.after_step()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at iter {it}")
            governor.step(it)

            meter.add(**{"loss/cls": l_cls.item(), **{f"loss/{k}": v.item() for k, v in aux.items()},
                         "loss/total": loss.item(), "train/acc": (logits.argmax(1) == y).float().mean().item()})
            if it % 10 == 0:
                m = meter.avg()
                m["lr"] = opt.param_groups[0]["lr"]
                if any(g.get("kind") == "head" for g in opt.param_groups):  # dino: head lr too (LP-FT check)
                    m["lr_head"] = next(g["lr"] for g in opt.param_groups if g.get("kind") == "head")
                m["speed/it_per_s"] = (it - it0) / (time.time() - t0)
                m["gpu/mem_GB"] = torch.cuda.max_memory_allocated() / 1e9
                if governor.max is not None:
                    m["gpu/temp_C"], m["gpu/throttle_sleep_ms"] = governor.temp or 0, governor.sleep * 1000
                log.log(it, m)
                losses = " ".join(f"{k[5:]} {v:.4f}" for k, v in m.items() if k.startswith("loss/") and k != "loss/total")
                print(f"it {it:5d} | {losses} acc {m['train/acc']:.3f} | {m['speed/it_per_s']:.2f} it/s", flush=True)
                progress.update(state="running", phase="train", iter=it, best_dev_HTER=best["score"][0])

            if it % cfg["eval_every"] == 0 or it == cfg["iters"]:
                try:
                    do_eval(it)
                except Interrupted:
                    pause_and_exit(it, redo_eval_at=it)
            if stop():
                pause_and_exit(it)
            if time.time() - last_save[0] > args.ckpt_minutes * 60 and it < cfg["iters"]:
                save_ckpt(it)

        save_atomic({"state_dict": model.state_dict(), "iter": cfg["iters"], "dev_thr": thr, "cfg": cfg},
                    out_dir / "last.pth")
        save_ckpt(cfg["iters"], phase="final")

    # ---------------------------------------------------------------- final eval (full, uncapped test sets)
    progress.update(state="running", phase="final", iter=cfg["iters"])
    full_tests = {t: build_eval_loader([t], "test") for t in cfg["tests"]} if not args.smoke else tests
    results = {"best_iter": best["it"], "best_dev_HTER": best["score"][0], "dev_thr_best": best["thr"]}
    art = out_dir / "artifacts"
    art.mkdir(exist_ok=True)
    try:
        for tag, ckpt_file in [("last", out_dir / "last.pth"), ("best", out_dir / "best.pth")]:
            sd = torch.load(ckpt_file, map_location="cuda", weights_only=False)
            model.load_state_dict(sd["state_dict"])
            dev_thr = sd["dev_thr"]
            tr, frames = evaluate_tests(model, full_tests, dev_thr, amp, stop)
            results[tag] = tr
            for t, pv in frames.items():
                pv.to_csv(art / f"scores_{tag}_{t}.csv", index=False)
                if tag == "best":
                    plot_roc_hist(pv.score, pv.label, f"{cfg['name']} seed{args.seed} -> {t}",
                                  art / f"roc_{t}.png", dev_thr)
    except Interrupted:
        pause_and_exit(cfg["iters"], phase="final")
    (out_dir / "results.json").write_text(json.dumps(results, indent=1))

    summary = {f"final_{tag}_{t}/{k}": results[tag][t][k]
               for tag in ["best", "last"] for t in cfg["tests"] for k in TEST_KEYS if k in results[tag][t]}
    log.log(cfg["iters"], summary)
    print(json.dumps({t: {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}
                      for t, r in results["best"].items()}, indent=1))
    if mlflow:
        try:
            mlflow.log_artifact(str(out_dir / "results.json"))
            mlflow.log_artifact(str(out_dir / "metrics.jsonl"))
            mlflow.log_artifacts(str(art), "eval")
            mlflow.set_tag("checkpoint_best", str(out_dir / "best.pth"))
            mlflow.end_run()
        except Exception as e:
            print("mlflow final logging failed:", e)
    ck_path.unlink(missing_ok=True)  # weights live on in best.pth / last.pth
    progress.update(state="done", phase="done", iter=cfg["iters"], best_dev_HTER=best["score"][0])


def run():
    """Entry point. Exits with os._exit() once everything is flushed: DataLoader workers ignore SIGTERM (so a
    pause can't kill them mid-batch), which would make the normal interpreter shutdown hang while joining
    them. Orphaned workers exit by themselves within seconds (PyTorch's parent-process watchdog)."""
    import traceback
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    try:
        import mlflow
        if mlflow.active_run() is not None:
            mlflow.end_run(status="FINISHED" if code == 0 else "KILLED" if code == EXIT_PAUSED else "FAILED")
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    run()
