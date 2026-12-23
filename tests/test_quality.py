"""Image quality measures respond to the fault they are named after."""
import numpy as np
import pytest

from warnlight import quality
from warnlight.damage import damage_image
from test_damage import image  # noqa: F401  (fixture)


def change(image, kind, name, dataset="ct", level=3):
    before = quality.image_quality(image)[name]
    return quality.image_quality(damage_image(image, dataset, kind, level, seed=0))[name] - before


def test_blur_lowers_sharpness(image):
    assert change(image, "gaussian_blur", "sharpness") < 0


def test_noise_measure_recovers_known_noise():
    flat = np.full((224, 224), 128.0)
    noisy = np.clip(flat + np.random.default_rng(0).normal(0, 10, flat.shape), 0, 255).astype(np.uint8)
    assert quality.image_quality(noisy)["noise"] == pytest.approx(10, rel=0.05)


def test_contrast_and_brightness_move_the_right_way(image):
    assert change(image, "contrast_down", "contrast") < 0
    assert change(image, "contrast_up", "contrast") > 0
    assert change(image, "brightness_down", "brightness") < 0
    assert change(image, "gamma_down", "brightness") > 0


def test_blank_image_gives_finite_numbers():
    values = quality.image_quality(np.zeros((224, 224), np.uint8))
    assert np.isfinite(list(values.values())).all()
