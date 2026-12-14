"""Generate the experiment-ladder configs and screening queues, so every rung differs by one thing only.

  python custom/scripts/make_configs.py            # (re)writes custom/configs/dino_*.yaml + custom/queues/*.txt

Rungs (see custom/README.md, "Experiments"):
  dino_ft     E1  DINOv2-B/14-reg4, full fine-tune, CE on CLS
  dino_aug    E2  + FAS-Aug-lite (p 0.2) + PDA live-patch mask (p 0.2)
  dino_apl    E3  E1 + Attention-weighted Patch Loss (rebased on E1: E2 failed the keep rule on 2026-11-20)
  dino_proto  E4  + bonafide-centric prototype loss (on top of PROTO_BASE)
  dino_lpft   E5a E1 + LP-FT: head alone for 500 iterations, then full fine-tune (gentler: less feature distortion)
  dino_llrd   E5b E1 + layer-wise lr decay 0.75 (early layers barely move)
  dino_lora   E5c E1 with the backbone frozen + LoRA r=8 on attn qkv/proj (lr 3e-4; merged into the weights
                  for deployment, so the deployed model is the same size)
  dino_teacherL E6t E1 recipe on DINOv2-L/14-reg4 (304M, gradient checkpointing): distillation teacher only, never deployed
  dino_kd     E6  E1 + knowledge distillation from the matching dino_teacherL run (same sources), T=2, weight 1
"""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["C", "M", "O", "L", "S"]
UNSEEN = ["I", "N", "W"]

BASE = {
    "family": "DINO",
    "model": "dino",
    "iters": 4000, "eval_every": 100, "test_every": 500,
    "batch_per_class": 3,
    "optimizer": "adamw", "lr": 5.0e-6, "lr_head": 5.0e-5, "weight_decay": 0.05,
    "sched": {"type": "cosine", "warmup": 200, "min_ratio": 0.0},
    "grad_clip": 1.0,
    "amp": True,
    "loader": "stream", "views": 1, "loader_workers": 8,
    "aug": {"flip": True, "rotate": 10, "brightness": 0.2, "fas_aug_p": 0.0},
    "dino": {"arch": "vit_base_patch14_reg4_dinov2.lvd142m", "pda_p": 0.0, "apl": False, "proto": False},
    "loss_weights": {"cls": 1.0, "apl": 1.0, "proto": 1.0},
    "dev_max_videos_per_ds": 600, "test_max_videos_per_ds": 1000,
    "seeds": [0, 1, 2],
}

AUG = {"aug.fas_aug_p": 0.2, "dino.pda_p": 0.2}
RUNGS = {
    "dino_ft": {},
    "dino_aug": {**AUG},
    "dino_apl": {"dino.apl": True},  # E2 (AUG) dropped: screen 11.51 vs E1 7.76
}
PROTO_BASE = "dino_ft"  # best of E1-E3 on the seed-0 screen: E1 7.76, E2 11.51, E3 8.26
RUNGS["dino_proto"] = {**RUNGS[PROTO_BASE], "dino.proto": True}
# E5: gentler fine-tuning, each on top of E1 (the kept recipe), screened together
RUNGS["dino_lpft"] = {"dino.lp_iters": 500}
RUNGS["dino_llrd"] = {"dino.llrd": 0.75}
RUNGS["dino_lora"] = {"dino.lora_r": 8, "lr": 3.0e-4}
# E6: distillation. One ViT-L teacher per LODO target (trained on that target's sources only) + one production teacher.
RUNGS["dino_teacherL"] = {"dino.arch": "vit_large_patch14_reg4_dinov2.lvd142m", "dino.grad_ckpt": True}
RUNGS["dino_kd"] = {"dino.teacher": "runs/{protocol}/dino_teacherL_{suffix}/seed0/best.pth", "dino.kd_T": 2.0,
                    "loss_weights.kd": 1.0}
# E7 (2026-12-04): one change each on top of E1, aimed at unseen and low-quality data
RUNGS["dino_tb2"] = {"dino.train_blocks": 2}                     # keep the pretrained backbone: last 2 blocks only
RUNGS["dino_q"] = {"aug.quality_p": 0.5}                         # low-resolution / blur / JPEG augmentation
RUNGS["dino_crop"] = {"aug.crop_scale": [0.6, 1.0]}              # crop / scale jitter (also evaluation-style resize)
RUNGS["dino_reg"] = {"label_smoothing": 0.1, "dino.drop_path": 0.1}  # less over-confidence
IDS = {"dino_ft": "E1", "dino_aug": "E2", "dino_apl": "E3", "dino_proto": "E4",
       "dino_lpft": "E5a", "dino_llrd": "E5b", "dino_lora": "E5c", "dino_teacherL": "E6t", "dino_kd": "E6",
       "dino_tb2": "E7a", "dino_q": "E7b", "dino_crop": "E7c", "dino_reg": "E7d"}
GROUPS = {"e5_finetune": ["dino_lpft", "dino_llrd", "dino_lora"],
          "e7_robust": ["dino_tb2", "dino_q", "dino_crop", "dino_reg"]}  # extra combined screen queues


def set_path(d, dotted, v):
    *head, last = dotted.split(".")
    for k in head:
        d = d[k]
    d[last] = v


def make(rung, overrides, protocol, target=None):
    c = copy.deepcopy(BASE)
    for k, v in overrides.items():
        set_path(c, k, v)
    if protocol == "LODO":
        src = [d for d in DOMAINS if d != target] + ["CA"]
        head = {"name": f"{rung}_lodo_{target}", "protocol": "LODO", "target": target,
                "sources": src, "dev": list(src), "tests": [target] + UNSEEN}
    else:
        src = DOMAINS + ["CA"]
        head = {"name": f"{rung}_production", "protocol": "Production", "target": "all",
                "sources": src, "dev": list(src), "tests": src + UNSEEN}
    if c["dino"].get("teacher"):
        suffix = head["name"][len(rung) + 1:]  # lodo_C / production
        c["dino"]["teacher"] = c["dino"]["teacher"].format(protocol=head["protocol"], suffix=suffix)
    return {**head, **c}


def main():
    cdir, qdir = ROOT / "configs", ROOT / "queues"
    qdir.mkdir(exist_ok=True)
    screens = {}
    for rung, ov in RUNGS.items():
        i = IDS[rung]
        doc = f"# generated by custom/scripts/make_configs.py: rung {i} ({rung})\n"
        paths = []
        for t in DOMAINS:
            cfg = make(rung, ov, "LODO", t)
            p = cdir / f"{cfg['name']}.yaml"
            p.write_text(doc + yaml.safe_dump(cfg, sort_keys=False))
            paths.append(p)
        cfg = make(rung, ov, "Production")
        (cdir / f"{cfg['name']}.yaml").write_text(doc + yaml.safe_dump(cfg, sort_keys=False))
        rel = [str(p.relative_to(ROOT.parent)) for p in paths]
        screens[rung] = rel
        (qdir / f"{i.lower()}_{rung}_screen.txt").write_text(
            f"# {i} screen: {rung}, 5 LODO targets, seed 0\nseeds: 0\n" + "\n".join(rel) + "\n")
        (qdir / f"{i.lower()}_{rung}_full.txt").write_text(
            f"# {i} full protocol: {rung}, 5 LODO targets + production, 3 seeds\nseeds: 0 1 2\n"
            + "\n".join(rel + [f"custom/configs/{rung}_production.yaml"]) + "\n")
    for gname, rungs in GROUPS.items():
        # interleave targets so a partial screen already covers every rung
        rel = [screens[r][k] for k in range(len(DOMAINS)) for r in rungs]
        (qdir / f"{gname}_screen.txt").write_text(
            f"# {gname} screen: {', '.join(rungs)}; 5 LODO targets each, seed 0\nseeds: 0\n" + "\n".join(rel) + "\n")
    # E6 queue: 5 LODO teachers, then the 5 students (with 2 GPUs a student starts only after its teacher, which is
    # 5 jobs earlier, has finished; the student also refuses to start without the teacher's results.json), then the
    # production teacher (needed only if E6 is kept).
    # LCC (L) student last: its teacher runs on whichever GPU is free and can be the slowest (power-capped GPU 1)
    kd = [p for p in screens["dino_kd"] if not p.endswith("_L.yaml")] + [p for p in screens["dino_kd"] if p.endswith("_L.yaml")]
    rel = (screens["dino_teacherL"] + kd[:-1] + ["custom/configs/dino_teacherL_production.yaml", kd[-1]])
    (qdir / "e6_distill_screen.txt").write_text(
        "# e6 distillation screen: ViT-L teachers (5 LODO), ViT-B students (5 LODO), production teacher; seed 0\n"
        "seeds: 0\n" + "\n".join(rel) + "\n")
    # E7f: FLIP-MCL fp16 recipe + the same quality augmentation (deterministic stream loader)
    rel = []
    for t in DOMAINS + ["production"]:
        src = cdir / ("production_fp16.yaml" if t == "production" else f"lodo_{t}_fp16.yaml")
        cfg = yaml.safe_load(src.read_text())
        cfg.update(name="flip_q_production" if t == "production" else f"flip_q_lodo_{t}", loader="stream",
                   loader_workers=8, aug={"quality_p": 0.5})
        p = cdir / f"{cfg['name']}.yaml"
        p.write_text("# generated by custom/scripts/make_configs.py: rung E7f (flip_q)\n" + yaml.safe_dump(cfg, sort_keys=False))
        if t != "production":
            rel.append(str(p.relative_to(ROOT.parent)))
    (qdir / "e7f_flip_q_screen.txt").write_text("# E7f screen: FLIP fp16 + quality augmentation, 5 LODO targets, seed 0\n"
                                                "seeds: 0\n" + "\n".join(rel) + "\n")
    print("wrote", ", ".join(RUNGS), "->", cdir, qdir)


if __name__ == "__main__":
    main()
