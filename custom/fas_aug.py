"""FAS-Aug-lite: our own implementation of the augmentation families described in Cai et al.,
"Towards Data-Centric Face Anti-Spoofing" (IJCV 2024). It is not derived from their (unlicensed) code.

Eight types; one is drawn uniformly when the augmentation fires (probability p):
  capture noise, label kept     : motion blur (hand tremble), low resolution, JPEG, defocus + sensor noise
  attack simulation, -> spoof   : print (gamut + halftone + paper tint), moire, display (gamma, colour
                                  temperature, glare, sub-pixel grid), recapture (print/display + low-res + JPEG)
Works on uint8 RGB HxWx3 numpy arrays and draws all randomness from np.random, so it is deterministic
under the per-sample seeding in data.py.
"""
import cv2
import numpy as np

R = np.random


def _f(img):
    return img.astype(np.float32)


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- capture noise (label kept)
def motion_blur(img):
    k = int(R.randint(5, 12))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), R.uniform(0, 180), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def low_res(img, lo=0.25, hi=0.6):
    h, w = img.shape[:2]
    f = R.uniform(lo, hi)
    small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, lo=15, hi=60):
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(R.randint(lo, hi))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy() if ok else img


def defocus_noise(img):
    x = cv2.GaussianBlur(img, (0, 0), R.uniform(0.5, 1.5))
    return _u8(_f(x) + R.normal(0, R.uniform(2, 8), x.shape))


# ----------------------------------------------------------------------------- attack simulation (-> spoof)
def _grid(h, w):
    return np.mgrid[0:h, 0:w].astype(np.float32)


def print_attack(img):
    x = _f(img) / 255.0
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    hsv[..., 1] *= R.uniform(0.5, 0.85)                                   # limited ink gamut
    x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    lo, hi = R.uniform(0.04, 0.15), R.uniform(0.82, 0.95)                 # no true black / white on paper
    x = lo + (hi - lo) * x
    x *= np.array([1.0, R.uniform(0.97, 1.0), R.uniform(0.88, 0.98)], np.float32)  # warm paper tint
    yy, xx = _grid(*x.shape[:2])
    period, ang = R.uniform(2.5, 5.0), np.deg2rad(R.choice([15, 45, 75]))
    dots = np.cos(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / period) * \
        np.cos(2 * np.pi * (-xx * np.sin(ang) + yy * np.cos(ang)) / period)
    x = x * (1 + R.uniform(0.02, 0.06) * dots[..., None])                 # halftone screen
    x = cv2.GaussianBlur(x, (0, 0), R.uniform(0.3, 0.9))
    return _u8(x * 255)


def moire(img):
    h, w = img.shape[:2]
    yy, xx = _grid(h, w)
    f1 = R.uniform(0.25, 0.45)                                            # cycles / pixel, near Nyquist
    f2 = f1 * (1 + R.choice([-1, 1]) * R.uniform(0.02, 0.08))
    a1 = np.deg2rad(R.uniform(0, 180))
    a2 = a1 + np.deg2rad(R.uniform(1, 8))
    out = _f(img)
    amp = R.uniform(0.04, 0.12)
    for c in range(3):                                                    # small per-channel phase -> colour fringes
        ph = R.uniform(0, 2 * np.pi)
        g1 = np.cos(2 * np.pi * f1 * (xx * np.cos(a1) + yy * np.sin(a1)) + ph)
        g2 = np.cos(2 * np.pi * f2 * (xx * np.cos(a2) + yy * np.sin(a2)))
        out[..., c] *= 1 + amp * g1 * g2
    return _u8(out)


def display_attack(img):
    x = _f(img) / 255.0
    x = np.power(np.clip(x, 0, 1), R.uniform(0.7, 1.3))                  # display gamma
    x *= np.array([R.uniform(0.9, 1.0), 1.0, R.uniform(1.02, 1.12)], np.float32)  # cool white point
    h, w = x.shape[:2]
    yy, xx = _grid(h, w)
    cy, cx, r = R.uniform(0, h), R.uniform(0, w), R.uniform(30, 90)
    glare = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r)) * R.uniform(0.08, 0.28)
    x = x + glare[..., None]                                              # specular reflection on glass
    sub = np.stack([(xx % 3 == c) for c in range(3)], -1).astype(np.float32)
    x = x * (1 - R.uniform(0.01, 0.03) + R.uniform(0.02, 0.05) * sub)    # faint RGB sub-pixel grid
    return _u8(x * 255)


def recapture(img):
    x = print_attack(img) if R.rand() < 0.5 else display_attack(img)
    return jpeg(low_res(x, 0.4, 0.8), 30, 80)


TYPES = [  # (name, fn, makes_spoof)
    ("motion_blur", motion_blur, False),
    ("low_res", low_res, False),
    ("jpeg", jpeg, False),
    ("defocus_noise", defocus_noise, False),
    ("print", print_attack, True),
    ("moire", moire, True),
    ("display", display_attack, True),
    ("recapture", recapture, True),
]


def fas_aug(img, label, p):
    """Returns (img, label, aug_name or None). label 1 = real, 0 = spoof."""
    if p <= 0 or R.rand() >= p:
        return img, label, None
    name, fn, spoof = TYPES[R.randint(len(TYPES))]
    out = fn(np.ascontiguousarray(img))
    return out, (0 if spoof else label), name
