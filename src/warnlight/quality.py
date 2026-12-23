"""Input-quality measures. None of them looks at the AI's answer."""
import cv2
import numpy as np

IMAGE_MEASURES = ("sharpness", "noise", "contrast", "brightness")

_NOISE_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)


def image_quality(img):
    """Four numbers for one 8-bit grey image.

    sharpness   log of edge energy relative to contrast, after light smoothing so noise counts less
    noise       Immerkaer (1996) estimate of the noise standard deviation, in grey levels
    contrast    standard deviation of the grey levels
    brightness  mean grey level
    """
    x = img.astype(np.float64)
    smooth = cv2.GaussianBlur(x, (0, 0), 1.0)
    gy, gx = np.gradient(smooth)
    edges = np.mean(gx**2 + gy**2)
    noise = np.abs(cv2.filter2D(x, -1, _NOISE_MASK)[1:-1, 1:-1]).mean() * np.sqrt(np.pi / 2) / 6
    return {
        "sharpness": float(np.log((edges + 1e-6) / (smooth.var() + 1e-3))),
        "noise": float(noise),
        "contrast": float(x.std()),
        "brightness": float(x.mean()),
    }
