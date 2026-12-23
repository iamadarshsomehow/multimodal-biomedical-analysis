"""Image damage at five levels, following MedMNIST-C.

Settings and formulas follow medmnistc-api (Di Salvo et al. 2024, Apache-2.0,
https://github.com/francescodisalvo05/medmnistc-api). This is a separate implementation for
8-bit grey images that repeats exactly for a given seed and does not need ImageMagick.
The ultrasound settings are the ones published for BreastMNIST.
"""
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageEnhance

_JPEG = [50, 30, 15, 10, 7]
IMAGE_SETTINGS = {
    "xray": {
        "pixelate": [0.8, 0.7, 0.6, 0.5, 0.4],
        "jpeg": _JPEG,
        "gaussian_noise": [0.04, 0.05, 0.06, 0.07, 0.08],
        "speckle_noise": [0.05, 0.07, 0.10, 0.15, 0.20],
        "impulse_noise": [0.005, 0.01, 0.013, 0.017, 0.02],
        "shot_noise": [300, 200, 150, 100, 80],
        "gaussian_blur": [3, 5, 7, 9, 11],
        "brightness_up": [1.1, 1.2, 1.3, 1.4, 1.5],
        "brightness_down": [0.9, 0.8, 0.7, 0.6, 0.5],
        "contrast_up": [1.1, 1.2, 1.3, 1.4, 1.6],
        "contrast_down": [0.9, 0.8, 0.7, 0.6, 0.4],
        "gamma_up": [1.1, 1.2, 1.3, 1.4, 1.6],
        "gamma_down": [0.9, 0.8, 0.7, 0.6, 0.4],
    },
    "ct": {
        "pixelate": [0.7, 0.6, 0.5, 0.4, 0.35],
        "jpeg": _JPEG,
        "gaussian_noise": [0.04, 0.08, 0.12, 0.16, 0.20],
        "speckle_noise": [0.05, 0.10, 0.20, 0.30, 0.40],
        "impulse_noise": [0.01, 0.02, 0.03, 0.05, 0.08],
        "shot_noise": [200, 100, 50, 25, 15],
        "gaussian_blur": [11, 13, 15, 17, 21],
        "brightness_up": [1.2, 1.3, 1.4, 1.5, 1.6],
        "brightness_down": [0.8, 0.75, 0.7, 0.65, 0.6],
        "contrast_up": [1.3, 1.4, 1.6, 1.7, 1.8],
        "contrast_down": [0.8, 0.7, 0.6, 0.55, 0.5],
        "gamma_up": [1.3, 1.4, 1.6, 1.8, 2.0],
        "gamma_down": [0.9, 0.8, 0.7, 0.6, 0.4],
    },
    "ultrasound": {
        "pixelate": [0.30, 0.25, 0.20, 0.15, 0.10],
        "jpeg": _JPEG,
        "speckle_noise": [0.10, 0.15, 0.20, 0.25, 0.30],
        "motion_blur": [(5, 5), (9, 7), (9, 10), (13, 10), (17, 12)],
        "brightness_up": [1.4, 1.5, 1.6, 1.8, 2.0],
        "brightness_down": [0.55, 0.50, 0.45, 0.40, 0.30],
        "contrast_down": [0.9, 0.8, 0.7, 0.6, 0.4],
    },
}
IMAGE_KINDS = sorted({k for d in IMAGE_SETTINGS.values() for k in d})


def _rgb_noise(img, function):
    """MedMNIST-C adds noise to three equal colour channels, then converts back to grey."""
    rgb = np.repeat(img[..., None], 3, axis=2) / 255.0
    noisy = (np.clip(function(rgb), 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(noisy).convert("L"))


def _salt_and_pepper(x, amount, rng):
    hit = rng.random(x.shape) < amount
    salt = rng.random(x.shape) < 0.5
    return np.where(hit, salt.astype(float), x)


def motion_blur(img, radius, sigma, angle):
    """One-sided Gaussian smear along a line, as in ImageMagick's MotionBlurImage (angle in degrees)."""
    steps = np.arange(2 * int(np.ceil(radius)) + 1)
    weights = np.exp(-(steps**2) / (2 * sigma**2))
    weights /= weights.sum()
    a = np.deg2rad(angle)
    dx = np.ceil(steps * np.cos(a) - 0.5).astype(int)
    dy = np.ceil(steps * np.sin(a) - 0.5).astype(int)
    pad = int(steps[-1]) + 1
    big = np.pad(img.astype(float), pad, mode="edge")
    h, w = img.shape
    out = sum(k * big[pad + y : pad + y + h, pad + x : pad + x + w] for k, x, y in zip(weights, dx, dy))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _pixelate(img, c):
    h, w = img.shape
    small = Image.fromarray(img).resize((int(w * c), int(h * c)), Image.BOX)
    return np.asarray(small.resize((w, h), Image.BOX))


def _jpeg(img, c):
    buffer = BytesIO()
    Image.fromarray(img).convert("RGB").save(buffer, "JPEG", quality=c)
    return np.asarray(Image.open(buffer).convert("L"))


def _gaussian_blur(img, k):
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    out = cv2.GaussianBlur(img.astype(np.float32), (k, k), sigma, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _enhance(tool, img, c):
    return np.asarray(tool(Image.fromarray(img)).enhance(c))


def _gamma(img, c):
    table = (255.999 * (np.arange(256) / 255.0) ** c).astype(np.uint8)
    return table[img]


def damage_image(img, dataset, kind, level, seed):
    """Damage one 224x224 8-bit grey image. Level 0 returns it unchanged; levels run from 1 to 5."""
    if level == 0:
        return img.copy()
    c = IMAGE_SETTINGS[dataset][kind][level - 1]
    rng = np.random.default_rng([seed, IMAGE_KINDS.index(kind), level])
    if kind == "gaussian_noise":
        return _rgb_noise(img, lambda x: x + rng.normal(0, c, x.shape))
    if kind == "speckle_noise":
        return _rgb_noise(img, lambda x: x + x * rng.normal(0, c, x.shape))
    if kind == "shot_noise":
        return _rgb_noise(img, lambda x: rng.poisson(x * c) / c)
    if kind == "impulse_noise":
        return _rgb_noise(img, lambda x: _salt_and_pepper(x, c, rng))
    if kind == "motion_blur":
        return motion_blur(img, *c, angle=rng.uniform(-45, 45))
    if kind == "gaussian_blur":
        return _gaussian_blur(img, c)
    if kind == "pixelate":
        return _pixelate(img, c)
    if kind == "jpeg":
        return _jpeg(img, c)
    if kind.startswith("brightness"):
        return _enhance(ImageEnhance.Brightness, img, c)
    if kind.startswith("contrast"):
        return _enhance(ImageEnhance.Contrast, img, c)
    if kind.startswith("gamma"):
        return _gamma(img, c)
    raise ValueError(kind)
