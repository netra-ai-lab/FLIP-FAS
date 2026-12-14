"""DINOv2-with-registers face anti-spoofing model, after Feng et al. 2026 (arXiv 2604.19196).

Config (`model: dino`, options under `dino:`):
  arch          timm name (default vit_base_patch14_reg4_dinov2.lvd142m; L/14 and g/14 also exist)
  pda_p         Patch-wise Data Augmentation probability per spoof image (live-patch mask, 14 px patches)
  pda_mask_p    share of patches swapped in a PDA image (default 0.5)
  apl           Attention-weighted Patch Loss on patch tokens (L2-constrained softmax, CLS-attention weights)
  apl_alpha     feature norm for the L2-constrained softmax (default 16)
  proto         bonafide-centric prototype loss (real features of all domains near one prototype)
  proto_margins [m_live, m_spoof] on squared distance between unit vectors (default [0.5, 1.6])
  lora_r        >0: freeze the backbone and train LoRA adapters on attn.qkv / attn.proj
  train_blocks  >0: freeze the backbone except its last N blocks + final norm (ignored with LoRA)
  llrd          layer-wise lr decay for the backbone (1.0 = off)
  lp_iters      LP-FT (Kumar et al. 2022): iterations 1..lp_iters train the head only (backbone under no_grad,
                its lr held at 0 by build_scheduler), then the whole model is fine-tuned with its own warmup
  grad_ckpt     gradient checkpointing (for ViT-L)
  teacher       path (relative to the FLIP root) of a finished teacher run's best.pth: adds the knowledge-distillation
                loss aux["kd"] = T^2 * KL(softmax(teacher/T) || softmax(student/T)) on the same augmented batch. The
                teacher is frozen, loaded lazily at the first training step and never saved with the student, so the
                student checkpoint and the deployed model are unchanged. Its sources/protocol must match this run's.
  kd_T          distillation temperature (default 2)

Interface shared with FlipMCL: training_step(batch) -> (logits [B,2], {aux_loss: tensor}),
forward_eval(x) -> logits, param_groups(cfg), after_step(). Class 1 = real.
"""
import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale


class DinoFAS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        o = cfg.get("dino", {})
        self.o = o
        self.backbone = timm.create_model(o.get("arch", "vit_base_patch14_reg4_dinov2.lvd142m"), pretrained=True,
                                          img_size=224, num_classes=0,
                                          drop_path_rate=float(o.get("drop_path", 0.0)))
        bb = self.backbone
        D = bb.num_features
        self.npre = bb.num_prefix_tokens
        self.patch = bb.patch_embed.patch_size[0]
        self.grid = bb.patch_embed.grid_size[0]
        self.head = nn.Linear(D, 2)
        self.lp_iters, self._it = int(o.get("lp_iters", 0)), 0
        self.teacher_path, self.kd_T, self._teacher = o.get("teacher"), float(o.get("kd_T", 2.0)), []
        if self.teacher_path:
            tp = self._resolve(self.teacher_path)
            if not (tp.parent / "results.json").exists():
                raise FileNotFoundError(f"teacher run not finished: {tp.parent} has no results.json")
            self._run_sources, self._run_protocol = list(cfg.get("sources", [])), cfg.get("protocol")

        self.pda_p, self.pda_mask_p = float(o.get("pda_p", 0.0)), float(o.get("pda_mask_p", 0.5))
        self.apl = bool(o.get("apl", False))
        if self.apl:
            self.patch_head = nn.Linear(D, 2)
            self.apl_alpha = float(o.get("apl_alpha", 16.0))
            self._cls_attn = None
            bb.blocks[-1].norm1.register_forward_hook(self._capture_cls_attn)
        self.proto = bool(o.get("proto", False))
        if self.proto:
            self.proto_proj = nn.Linear(D, 256)
            self.prototype = nn.Parameter(F.normalize(torch.randn(256), dim=0))
            self.m_live, self.m_spoof = o.get("proto_margins", [0.5, 1.6])

        # what is trainable
        if o.get("lora_r", 0):
            for p in bb.parameters():
                p.requires_grad = False
            for blk in bb.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, o["lora_r"], o.get("lora_alpha", 16), o.get("lora_dropout", 0.05))
                blk.attn.proj = LoRALinear(blk.attn.proj, o["lora_r"], o.get("lora_alpha", 16), o.get("lora_dropout", 0.05))
        elif o.get("train_blocks", 0):
            for p in bb.parameters():
                p.requires_grad = False
            for m in list(bb.blocks[-o["train_blocks"]:]) + [bb.norm]:
                for p in m.parameters():
                    p.requires_grad = True
        if o.get("grad_ckpt", False):
            bb.set_grad_checkpointing(True)

    # ------------------------------------------------------------------ pieces
    @torch.no_grad()
    def _capture_cls_attn(self, module, inp, out):
        """CLS -> patch attention of the last block (mean over heads, renormalised over patches)."""
        attn = self.backbone.blocks[-1].attn
        B, N, _ = out.shape
        qkv = attn.qkv(out).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
        a = ((q[:, :, :1] * attn.scale) @ k.transpose(-2, -1)).float().softmax(-1)  # B,H,1,N
        w = a[:, :, 0, self.npre:].mean(1)
        self._cls_attn = w / w.sum(-1, keepdim=True)

    def _pda(self, x, y):
        """Live Patch Mask: some spoof images get random patches from a live image in the batch.
        Image label stays spoof; patch labels mark the swapped patches as live."""
        B, g, p = x.shape[0], self.grid, self.patch
        patch_y = y[:, None].expand(B, g * g).clone()
        live, spoof = (y == 1).nonzero().flatten(), (y == 0).nonzero().flatten()
        if len(live) == 0 or len(spoof) == 0:
            return x, patch_y
        sel = spoof[torch.rand(len(spoof), device=x.device) < self.pda_p]
        if len(sel) == 0:
            return x, patch_y
        donors = live[torch.randint(len(live), (len(sel),), device=x.device)]
        m = torch.rand(len(sel), g, g, device=x.device) < self.pda_mask_p
        pix = m.repeat_interleave(p, 1).repeat_interleave(p, 2)[:, None]
        x = x.clone()
        x[sel] = torch.where(pix, x[donors], x[sel])
        patch_y[sel] = m.flatten(1).long()
        return x, patch_y

    def _apl_loss(self, patches, patch_y):
        f = F.normalize(patches.float(), dim=-1) * self.apl_alpha  # L2-constrained softmax features
        logits = self.patch_head(f)
        ce = F.cross_entropy(logits.reshape(-1, 2), patch_y.reshape(-1), reduction="none").view(patch_y.shape)
        return (ce * self._cls_attn).sum(1).mean()

    def _proto_loss(self, cls, y):
        z = F.normalize(self.proto_proj(cls.float()), dim=-1)
        d = ((z - F.normalize(self.prototype, dim=0)) ** 2).sum(-1)
        real = y == 1
        loss = cls.new_zeros((), dtype=torch.float32)
        if real.any():
            loss = loss + F.relu(d[real] - self.m_live).mean()
        if (~real).any():
            loss = loss + F.relu(self.m_spoof - d[~real]).mean()
        return loss

    @staticmethod
    def _resolve(p):
        from custom.paths import FLIP_ROOT
        p = Path(p)
        return p if p.is_absolute() else FLIP_ROOT / p

    def _get_teacher(self, device):
        """Frozen teacher, kept in a list so it is not a submodule (not in state_dict, param_groups or .train())."""
        if not self._teacher:
            tp = self._resolve(self.teacher_path)
            ck = torch.load(tp, map_location="cpu", weights_only=False)
            tcfg = ck["cfg"]
            if list(tcfg["sources"]) != self._run_sources or tcfg["protocol"] != self._run_protocol:
                raise ValueError(f"teacher {tp} was trained on {tcfg['protocol']} {tcfg['sources']}, "
                                 f"this run uses {self._run_protocol} {self._run_sources}")
            t = DinoFAS({**tcfg, "dino": {**tcfg.get("dino", {}), "grad_ckpt": False}})
            t.load_state_dict(ck["state_dict"])
            t.eval().requires_grad_(False).to(device)
            self._teacher.append(t)
            print(f"[kd] teacher {tp} ({tcfg['dino'].get('arch')}, iter {ck['iter']}), T={self.kd_T}", flush=True)
        return self._teacher[0]

    # ------------------------------------------------------------------ interface
    def set_iter(self, it):
        self._it = it

    def training_step(self, batch):
        x, y = batch["x"], batch["y"]
        patch_y = None
        if self.pda_p > 0:
            x, patch_y = self._pda(x, y)
        with torch.set_grad_enabled(self._it > self.lp_iters):  # LP phase: head only
            feats = self.backbone.forward_features(x)
        cls = feats[:, 0]
        logits = self.head(cls)
        aux = {}
        if self.apl:
            if patch_y is None:
                patch_y = y[:, None].expand(-1, feats.shape[1] - self.npre)
            aux["apl"] = self._apl_loss(feats[:, self.npre:], patch_y)
        if self.proto:
            aux["proto"] = self._proto_loss(cls, y)
        if self.teacher_path:
            t_logits = self._get_teacher(x.device).forward_eval(x)  # no_grad, same (augmented) batch
            T = self.kd_T
            aux["kd"] = F.kl_div(F.log_softmax(logits.float() / T, -1), F.softmax(t_logits.float() / T, -1),
                                 reduction="batchmean") * T * T
        return logits, aux

    @torch.no_grad()
    def forward_eval(self, x):
        return self.head(self.backbone.forward_features(x)[:, 0])

    def after_step(self):
        pass

    def param_groups(self, cfg):
        """Head-type params at lr_head; backbone at lr (x llrd^(depth - layer)); no decay on norms/biases/tokens."""
        lr, lr_head, wd = cfg["lr"], cfg.get("lr_head", cfg["lr"] * 10), cfg.get("weight_decay", 0.05)
        llrd = float(self.o.get("llrd", 1.0))
        depth = len(self.backbone.blocks)
        groups = {}

        def add(key, p, glr, gwd):
            g = groups.setdefault(key, {"params": [], "lr": glr, "weight_decay": gwd,
                                        "kind": "head" if key[0] == "head" else "backbone"})
            g["params"].append(p)

        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_wd = p.ndim <= 1 or any(t in n for t in ("pos_embed", "cls_token", "reg_token", "prototype"))
            if not n.startswith("backbone."):
                add(("head", no_wd), p, lr_head, 0.0 if no_wd else wd)
                continue
            if ".blocks." in n:
                layer = int(n.split(".blocks.")[1].split(".")[0]) + 1
            elif any(t in n for t in ("patch_embed", "pos_embed", "cls_token", "reg_token")):
                layer = 0
            else:
                layer = depth
            add((layer, no_wd), p, lr * llrd ** (depth - layer), 0.0 if no_wd else wd)
        return list(groups.values())
