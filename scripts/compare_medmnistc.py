"""Compare our image damage with the original medmnistc-api code on training images (runs on Colab).

Damage without randomness should match pixel by pixel. Random damage is compared by its size.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, "/content/medmnistc-api")
np.fromstring = lambda b, dtype: np.frombuffer(b, dtype)  # the original calls a function NumPy removed
from medmnistc.corruptions.registry import CORRUPTIONS_DS  # noqa: E402

from warnlight import damage  # noqa: E402

THEIR_SET = {"xray": "pneumoniamnist", "ct": "organamnist", "ultrasound": "breastmnist"}
THEIR_NAME = {"jpeg": "jpeg_compression", "gamma_up": "gamma_corr_up", "gamma_down": "gamma_corr_down"}
RANDOM = {"gaussian_noise", "speckle_noise", "shot_noise", "impulse_noise", "motion_blur"}


def rms(a, b):
    return float(np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2)))


def main(name, n=12):
    z = np.load(f"/content/work/{name}.npz")
    train = np.nonzero(z["part"] == "train")[0]
    images = z["images"][np.sort(np.random.default_rng(0).choice(train, n, replace=False))]
    out = {}
    for kind in damage.IMAGE_SETTINGS[name]:
        theirs = CORRUPTIONS_DS[THEIR_SET[name]][THEIR_NAME.get(kind, kind)]
        theirs.rng = np.random.default_rng(0)
        np.random.seed(0)
        rows = []
        for level in range(1, 6):
            a = [damage.damage_image(x, name, kind, level, seed=i) for i, x in enumerate(images)]
            b = [np.asarray(Image.fromarray(theirs.apply(Image.fromarray(x).convert("RGB"), level - 1)).convert("L")) for x in images]
            rows.append({
                "our_change": np.mean([rms(p, x) for p, x in zip(a, images)]),
                "their_change": np.mean([rms(p, x) for p, x in zip(b, images)]),
                "largest_pixel_difference": None if kind in RANDOM else int(max(np.abs(p.astype(int) - q).max() for p, q in zip(a, b))),
            })
        out[kind] = rows
    Path(f"/content/work/compare_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(name, "compared")


if __name__ == "__main__":
    main(sys.argv[1])
