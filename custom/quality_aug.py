"""Label-preserving image-quality augmentation: makes sharp training faces look like low-quality captures.

Why: genuine faces in deployment are often small, blurry, re-compressed crops, while most genuine training faces
are sharp. Without this a model can read "low quality" as "attack". Uses numpy / random, which the training
stream seeds per sample, so runs stay reproducible and resumable.
"""
import random

import cv2
import numpy as np

_INTERP = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST]


def quality_aug(rgb, p=0.5):
    """rgb uint8 HxWx3 -> same shape. With probability p: random low resolution, blur and JPEG re-compression."""
    if random.random() >= p:
        return rgb
    h, w = rgb.shape[:2]
    if random.random() < 0.7:  # low resolution: down to 48-160 px on the long side, then back up
        s = np.random.uniform(48, 160) / max(h, w)
        if s < 1.0:
            small = cv2.resize(rgb, (max(int(w * s), 8), max(int(h * s), 8)), interpolation=random.choice(_INTERP))
            rgb = cv2.resize(small, (w, h), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    if random.random() < 0.3:
        rgb = cv2.GaussianBlur(rgb, (0, 0), np.random.uniform(0.3, 2.0))
    if random.random() < 0.6:
        ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.uniform(30, 90))])
        if ok:
            rgb = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(rgb)
