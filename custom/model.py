"""FLIP-MCL (Srivatsan et al., ICCV 2023), adapted from code/FLIP/fas.py::flip_mcl.

Same architecture and losses. Changes vs. the official code:
  * text prompts are tokenized once (buffer) instead of every forward
  * prompt "views" are split with replace=False (official code samples with replacement, so the two
    text views could overlap and be unbalanced)
  * vectorised text-view construction (no per-sample python loop)
  * CLIP weights kept in fp32 by default (official code kept CUDA weights in fp16, where lr=1e-6 Adam
    updates mostly underflow); fp16_weights=True emulates the original behaviour: fp32 master weights,
    but every tensor that clip.model.convert_weights() would store in fp16 is rounded to fp16 precision
    after each optimizer step (call round_fp16_()), so sub-ulp updates are lost exactly as in the original,
    without fp16 Adam states (which underflow to 0 and give inf/NaN updates)
  * forward_eval() caches the class text embeddings when not training
"""
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/FLIP for `clip` + prompt templates
import clip  # noqa: E402
from prompt_templates import real_templates, spoof_templates  # noqa: E402


class FlipMCL(nn.Module):
    def __init__(self, in_dim=512, ssl_mlp_dim=4096, ssl_emb_dim=256, temperature=0.1,
                 clip_name="ViT-B/16", fp16_weights=False, backend="openai", pretrained=None):
        super().__init__()
        self._renorm = None
        if backend == "open_clip":  # E10 backbone screen: any OpenCLIP image-text model (CLIP or SigLIP family)
            import open_clip
            self.model = open_clip.create_model(clip_name, pretrained=pretrained, device="cpu")
            tokenize = open_clip.get_tokenizer(clip_name)
            pc = open_clip.get_model_preprocess_cfg(self.model)
            from custom.data import MEAN, STD   # the loaders normalise with these; convert to the model's own stats
            m0, s0 = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
            m1, s1 = torch.tensor(pc["mean"]).view(1, 3, 1, 1), torch.tensor(pc["std"]).view(1, 3, 1, 1)
            self.register_buffer("_rn_scale", s0 / s1, persistent=False)
            self.register_buffer("_rn_shift", (m0 - m1) / s1, persistent=False)
            self._renorm = True
            in_dim = self.model.encode_text(tokenize(["a"])).shape[-1]
        else:
            self.model, _ = clip.load(clip_name, device="cpu")  # cpu load -> fp32 weights
            tokenize = clip.tokenize
        self.fp16_weights = fp16_weights
        self._fp16_params = self._collect_fp16_params() if fp16_weights else []
        self.image_mlp = nn.Sequential(OrderedDict([
            ("layer1", nn.Linear(in_dim, ssl_mlp_dim)),
            ("bn1", nn.BatchNorm1d(ssl_mlp_dim)),
            ("relu1", nn.ReLU(inplace=True)),
            ("layer2", nn.Linear(ssl_mlp_dim, ssl_mlp_dim)),
            ("bn2", nn.BatchNorm1d(ssl_mlp_dim)),
            ("relu2", nn.ReLU(inplace=True)),
            ("layer3", nn.Linear(ssl_mlp_dim, ssl_emb_dim)),
        ]))
        self.temperature = temperature
        self.teacher_path, self._teacher = None, []   # set by build_model (cfg key `teacher`); list keeps it out of state_dict
        self.register_buffer("spoof_tokens", tokenize(spoof_templates), persistent=False)
        self.register_buffer("real_tokens", tokenize(real_templates), persistent=False)
        self._eval_text = None

    # ------------------------------------------------------------------ helpers
    def _collect_fp16_params(self):
        """Exactly the tensors clip.model.convert_weights() converts to fp16."""
        out = []
        for m in self.model.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                out += [m.weight] + ([m.bias] if m.bias is not None else [])
            if isinstance(m, nn.MultiheadAttention):
                for a in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                    t = getattr(m, a, None)
                    if t is not None:
                        out.append(t)
            for a in ["text_projection", "proj"]:
                t = getattr(m, a, None)
                if isinstance(t, torch.Tensor):
                    out.append(t)
        uniq = {id(t): t for t in out}
        return list(uniq.values())

    @torch.no_grad()
    def round_fp16_(self):
        for p in self._fp16_params:
            p.copy_(p.half().float())

    def _img(self, x):
        if self._renorm:
            x = x * self._rn_scale.to(x.dtype) + self._rn_shift.to(x.dtype)
        return self.model.encode_image(x)

    def _class_text(self):
        """per-template embeddings: spoof [Ps,512], real [Pr,512]"""
        return self.model.encode_text(self.spoof_tokens), self.model.encode_text(self.real_tokens)

    def _logits(self, image_features, text_features):
        image_features = F.normalize(image_features.float(), dim=-1)
        text_features = F.normalize(text_features.float(), dim=-1)
        return self.model.logit_scale.exp().float() * image_features @ text_features.t()

    def info_nce(self, z1, z2):
        """SimCLR NT-Xent, identical to the official info_nce_loss."""
        b = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2], 0).float(), dim=1)
        sim = z @ z.t()
        mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, float("-inf"))
        targets = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
        return F.cross_entropy(sim / self.temperature, targets)

    def _text_views(self, per_template, n):
        """For n samples, split templates randomly into two disjoint halves and average each."""
        P = per_template.shape[0]
        perm = torch.rand(n, P, device=per_template.device).argsort(dim=1)
        m1 = torch.zeros(n, P, device=per_template.device).scatter_(1, perm[:, : P // 2], 1.0)
        m2 = 1.0 - m1
        pt = per_template.float()
        return (m1 @ pt) / m1.sum(1, keepdim=True), (m2 @ pt) / m2.sum(1, keepdim=True)

    # ------------------------------------------------------------------ forward
    def forward(self, x, x_v1, x_v2, labels):
        """Returns cls_logits [B,2] (0=spoof,1=real), loss_simclr, loss_mse."""
        self._eval_text = None
        spoof_t, real_t = self._class_text()
        text_features = torch.stack([spoof_t.mean(0), real_t.mean(0)], 0)

        b = x.shape[0]
        feats = self._img(torch.cat([x, x_v1, x_v2], 0))
        f, a1, a2 = feats[:b], feats[b:2 * b], feats[2 * b:]

        cls_logits = self._logits(f, text_features)

        # image SSL branch
        loss_simclr = self.info_nce(self.image_mlp(a1.float()), self.image_mlp(a2.float()))

        # image-view / text-view similarity consistency (MSE)
        s1, s2 = self._text_views(spoof_t, b)
        r1, r2 = self._text_views(real_t, b)
        is_real = labels.view(-1, 1).bool()
        t1, t2 = torch.where(is_real, r1, s1), torch.where(is_real, r2, s2)
        cos1 = F.cosine_similarity(F.normalize(a1.float(), dim=-1), F.normalize(t1, dim=-1))
        cos2 = F.cosine_similarity(F.normalize(a2.float(), dim=-1), F.normalize(t2, dim=-1))
        loss_mse = F.mse_loss(cos1, cos2)
        return cls_logits, loss_simclr, loss_mse

    @torch.no_grad()
    def forward_eval(self, x):
        if self._eval_text is None or self.training:
            spoof_t, real_t = self._class_text()
            self._eval_text = torch.stack([spoof_t.mean(0), real_t.mean(0)], 0)
        return self._logits(self._img(x), self._eval_text)

    def train(self, mode=True):
        self._eval_text = None
        return super().train(mode)

    # ------------------------------------------------------------------ shared training interface
    def training_step(self, batch):
        logits, loss_simclr, loss_mse = self(batch["x"], batch["v1"], batch["v2"], batch["y"])
        aux = {"simclr": loss_simclr, "mse": loss_mse}
        if self.teacher_path:  # E11: match a frozen FLIP-MCL teacher's P(real) on the clean view
            if not self._teacher:
                from custom.external.adapters import safe_load
                t = FlipMCL()
                t.load_state_dict(safe_load(self.teacher_path)["state_dict"])
                self._teacher.append(t.to(logits.device).eval().requires_grad_(False))
            with torch.no_grad():
                pt = F.softmax(self._teacher[0].forward_eval(batch["x"]).float(), 1)
            aux["kd"] = -(pt * F.log_softmax(logits.float(), 1)).sum(1).mean()
        return logits, aux

    def after_step(self):
        if self.fp16_weights:
            self.round_fp16_()

    def param_groups(self, cfg):
        return [{"params": list(self.parameters())}]


def build_model(cfg):
    kind = cfg.get("model", "flip_mcl")
    if kind == "flip_mcl":
        m = FlipMCL(in_dim=512, ssl_mlp_dim=cfg.get("ssl_mlp_dim", 4096), ssl_emb_dim=cfg.get("ssl_emb_dim", 256),
                       temperature=cfg.get("temperature", 0.1), fp16_weights=cfg.get("fp16_weights", False),
                       clip_name=cfg.get("clip_name", "ViT-B/16"), backend=cfg.get("clip_backend", "openai"),
                       pretrained=cfg.get("clip_pretrained"))
        if cfg.get("teacher"):
            m.teacher_path = str(Path(__file__).resolve().parents[1] / cfg["teacher"])
        return m
    if kind == "dino":
        from custom.models_dino import DinoFAS
        return DinoFAS(cfg)
    raise ValueError(f"unknown model: {kind}")
