"""Manifest-driven datasets/loaders replacing the hard-coded src1..src5 loaders of the official code."""
import os
import random
import zlib

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from custom.checkpoint import ignore_signals_in_worker
from custom.paths import MANIFESTS

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # FLIP uses ImageNet stats


def load_manifest(ds, split=None):
    # FAS_MANIFESTS=<folder under datasets/processed> selects another crop set (config key `manifests`, set by
    # train.py), e.g. manifests_aligned_p037 from custom/prep/align_faces.py. Default: manifests/.
    mdir = MANIFESTS.parent / os.environ["FAS_MANIFESTS"] if os.environ.get("FAS_MANIFESTS") else MANIFESTS
    df = pd.read_csv(mdir / f"{ds}.csv")
    if split is not None:
        splits = [split] if isinstance(split, str) else list(split)
        df = df[df.split.isin(splits)]
        # FAS_MANIFESTS_EXTRA=<folder>[,<folder>]: more crop sets of the same images, added to TRAINING only
        # (config key `manifests_extra`), e.g. normal + aligned crops mixed. Dev and test stay on the main set.
        if splits == ["train"] and os.environ.get("FAS_MANIFESTS_EXTRA"):
            for extra in os.environ["FAS_MANIFESTS_EXTRA"].split(","):
                e = pd.read_csv(MANIFESTS.parent / extra / f"{ds}.csv")
                df = pd.concat([df, e[e.split == "train"]])
    return df.reset_index(drop=True)


class GaussianBlur:
    def __init__(self, sigma=(0.1, 2.0)):
        self.sigma = sigma

    def __call__(self, x):
        return x.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.sigma)))


def _read_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


class TrainDataset(Dataset):
    """Returns (normal_img, ssl_view_1, ssl_view_2, label), as FASDatasetSSLCLIP in utils/dataset.py."""

    def __init__(self, df):
        self.paths = df.path.tolist()
        self.labels = df.label.astype(int).tolist()
        self.normal = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
        self.ssl = T.Compose([
            T.RandomResizedCrop(224, scale=(0.08, 1.0)),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([GaussianBlur()], p=0.5),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = _read_rgb(self.paths[i]).astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if np.random.randint(2):                       # saturation jitter (official), clipped
            img[..., 1] = np.clip(img[..., 1] * np.random.uniform(0.8, 1.2), 0, 1)
        img = cv2.cvtColor(img, cv2.COLOR_HSV2RGB)
        img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((224, 224))
        return self.normal(img), self.ssl(img), self.ssl(img), self.labels[i]


class EvalDataset(Dataset):
    """Returns (img, label, video_index)."""

    def __init__(self, df):
        self.paths = df.path.tolist()
        self.labels = df.label.astype(int).tolist()
        self.video_codes, self.video_names = pd.factorize(df.video_id)
        self.tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(_read_rgb(self.paths[i]), cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img).resize((224, 224))
        return self.tf(img), self.labels[i], int(self.video_codes[i])


class InfiniteLoader:
    def __init__(self, loader):
        self.loader = loader
        self.it = iter(loader)

    def __next__(self):
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.loader)
            return next(self.it)


def _seed_worker(worker_id):
    ignore_signals_in_worker()
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def build_source_loaders(sources, batch_size=3, workers=2, seed=0):
    """One real + one spoof infinite loader per source domain (FLIP: batch 3 per class per domain)."""
    loaders, counts = {}, {}
    for ds in sources:
        df = load_manifest(ds, "train")
        for lab, name in [(1, "real"), (0, "spoof")]:
            sub = df[df.label == lab]
            g = torch.Generator().manual_seed(seed * 1000 + zlib.crc32(f"{ds}{lab}".encode()) % 1000)
            dl = DataLoader(TrainDataset(sub), batch_size=batch_size, shuffle=True, drop_last=True,
                            num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                            worker_init_fn=_seed_worker, generator=g, prefetch_factor=4 if workers else None)
            loaders[(ds, name)] = InfiniteLoader(dl)
            counts[f"n_train_{ds}_{name}"] = len(sub)
    return loaders, counts


def build_eval_loader(datasets, split, batch_size=128, workers=8, max_videos_per_ds=None, seed=0):
    """Pooled eval set over one or several manifests (video ids are namespaced per dataset).
    max_videos_per_ds caps each dataset (label-balanced where possible) to keep periodic evals fast."""
    dfs = []
    for name in datasets:
        df = load_manifest(name, split)
        if max_videos_per_ds and df.video_id.nunique() > max_videos_per_ds:
            vids = df.drop_duplicates("video_id")[["video_id", "label"]]
            keep = []
            for lab, g in vids.groupby("label"):
                keep += g.sample(min(len(g), max_videos_per_ds // 2), random_state=seed).video_id.tolist()
            df = df[df.video_id.isin(set(keep))]
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    return DataLoader(EvalDataset(df), batch_size=batch_size, shuffle=False, num_workers=workers,
                      pin_memory=True, worker_init_fn=ignore_signals_in_worker), df


# =============================================================================================
# Resumable, deterministic training stream (`loader: stream`)
#
# Item `it` of BatchPlanDataset is the complete training batch of iteration `it`: batch_per_class real +
# batch_per_class spoof frames from every source, in the same order as the legacy loaders. Which frames are
# drawn, and every augmentation applied to them, depend only on (seed, it, slot). So a run can stop
# anywhere and continue from iteration k+1, with any number of workers, and see exactly the data an
# uninterrupted run would have seen.
# =============================================================================================
def _sample_seed(*keys):
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1)[0])


def _seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


class FlipTransform:
    """The FLIP-MCL training transform (same ops as TrainDataset): plain view + two SimCLR views."""
    views = 3

    def __init__(self, aug=None):
        from custom.quality_aug import quality_aug
        self.quality_aug, self.quality_p = quality_aug, float((aug or {}).get("quality_p", 0.0))
        self._legacy = TrainDataset.__new__(TrainDataset)
        TrainDataset.__init__(self._legacy, pd.DataFrame({"path": [], "label": []}))

    def __call__(self, bgr, label):
        if self.quality_p > 0:  # channel order does not matter for these ops
            bgr = self.quality_aug(bgr, self.quality_p)
        img = bgr.astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if np.random.randint(2):
            img[..., 1] = np.clip(img[..., 1] * np.random.uniform(0.8, 1.2), 0, 1)
        img = cv2.cvtColor(img, cv2.COLOR_HSV2RGB)
        img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((224, 224))
        lg = self._legacy
        return {"x": lg.normal(img), "v1": lg.ssl(img), "v2": lg.ssl(img)}, label, None


class DinoTransform:
    """Single view: resize 224 -> [FAS-Aug-lite] -> flip / rotation / brightness -> normalise."""
    views = 1

    def __init__(self, aug):
        from custom.fas_aug import fas_aug
        self.fas_aug, self.p = fas_aug, float(aug.get("fas_aug_p", 0.0))
        ops = []
        if aug.get("flip", True):
            ops.append(T.RandomHorizontalFlip())
        if aug.get("rotate", 0):
            ops.append(T.RandomRotation(aug["rotate"]))
        if aug.get("brightness", 0):
            ops.append(T.ColorJitter(brightness=aug["brightness"]))
        self.tf = T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])
        # optional (all off by default, so older configs are unchanged):
        #   quality_p   label-preserving low-resolution / blur / JPEG augmentation (custom/quality_aug.py)
        #   crop_scale  [min, max] area share of a random near-square crop taken before resizing
        #   resize      "area" (cv2, original) or "pil" (PIL bicubic, the resize used at evaluation and deployment)
        from custom.quality_aug import quality_aug
        self.quality_aug, self.quality_p = quality_aug, float(aug.get("quality_p", 0.0))
        cs = aug.get("crop_scale")
        self.crop = T.RandomResizedCrop(224, scale=tuple(cs), ratio=(0.9, 1.1)) if cs else None
        self.resize = aug.get("resize", "area")

    def __call__(self, bgr, label):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.quality_p > 0:
            rgb = self.quality_aug(rgb, self.quality_p)
        if self.crop is not None:
            rgb = np.asarray(self.crop(Image.fromarray(rgb)))
        elif self.resize == "pil":
            rgb = np.asarray(Image.fromarray(rgb).resize((224, 224)))
        else:
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        rgb, label, name = self.fas_aug(rgb, label, self.p)
        return {"x": self.tf(Image.fromarray(rgb))}, label, name


def build_transform(cfg):
    return FlipTransform(cfg.get("aug", {})) if cfg.get("views", 3) == 3 else DinoTransform(cfg.get("aug", {}))


class BatchPlanDataset(Dataset):
    def __init__(self, sources, batch_per_class, seed, transform, iters):
        self.streams = []  # (paths, label, domain_index)
        self.counts = {}
        for di, ds in enumerate(sources):
            df = load_manifest(ds, "train")
            for lab, name in [(1, "real"), (0, "spoof")]:
                paths = df[df.label == lab].path.tolist()
                self.streams.append((paths, lab, di))
                self.counts[f"n_train_{ds}_{name}"] = len(paths)
        self.bpc, self.seed, self.tf, self.iters = batch_per_class, seed, transform, iters
        self._perm = {}

    def __len__(self):
        return self.iters

    def _index(self, s, pos):
        n = len(self.streams[s][0])
        epoch, off = divmod(pos, n)
        cached = self._perm.get(s)
        if cached is None or cached[0] != epoch:
            perm = np.random.default_rng([self.seed, s, epoch]).permutation(n)
            self._perm[s] = cached = (epoch, perm)
        return int(cached[1][off])

    def __getitem__(self, it):
        views, ys, y0, dom, aug = {}, [], [], [], []
        slot = 0
        for s, (paths, lab, di) in enumerate(self.streams):
            for j in range(self.bpc):
                path = paths[self._index(s, (it - 1) * self.bpc + j)]
                _seed_all(_sample_seed(self.seed, it, slot))
                out, y, name = self.tf(_read_rgb(path), lab)
                for k, v in out.items():
                    views.setdefault(k, []).append(v)
                ys.append(y), y0.append(lab), dom.append(di), aug.append(name is not None)
                slot += 1
        batch = {k: torch.stack(v) for k, v in views.items()}
        batch.update(y=torch.tensor(ys), y_orig=torch.tensor(y0), domain=torch.tensor(dom),
                     augmented=torch.tensor(aug), it=torch.tensor(it))
        return batch


class TrainStream:
    """Iterates batches for iterations start_it+1 .. iters."""

    def __init__(self, cfg, seed, start_it):
        self.ds = BatchPlanDataset(cfg["sources"], cfg.get("batch_per_class", 3), seed, build_transform(cfg),
                                   cfg["iters"])
        self.counts = self.ds.counts
        w = cfg.get("loader_workers", 8)
        self.loader = DataLoader(self.ds, batch_size=None, sampler=range(start_it + 1, cfg["iters"] + 1),
                                 num_workers=w, pin_memory=True, worker_init_fn=ignore_signals_in_worker,
                                 prefetch_factor=4 if w else None)
        self.it = iter(self.loader)

    def __next__(self):
        return next(self.it)


class LegacyStream:
    """The original per-(domain, class) loaders, wrapped to yield the same batch dict.
    Resuming re-seeds the loaders (statistically equivalent, not bit-identical)."""

    def __init__(self, cfg, seed, start_it):
        loader_seed = seed if start_it == 0 else seed + 100003 * start_it
        self.loaders, self.counts = build_source_loaders(cfg["sources"], cfg.get("batch_per_class", 3),
                                                         cfg.get("loader_workers", 2), loader_seed)

    def __next__(self):
        xs, v1s, v2s, ys = [], [], [], []
        for (ds, cls), ld in self.loaders.items():
            x, v1, v2, y = next(ld)
            xs.append(x), v1s.append(v1), v2s.append(v2)
            ys.append(torch.full_like(y, 1 if cls == "real" else 0))
        return {"x": torch.cat(xs), "v1": torch.cat(v1s), "v2": torch.cat(v2s), "y": torch.cat(ys)}


def build_train_stream(cfg, seed, start_it=0):
    kind = cfg.get("loader", "legacy" if cfg.get("model", "flip_mcl") == "flip_mcl" else "stream")
    return (LegacyStream if kind == "legacy" else TrainStream)(cfg, seed, start_it)
