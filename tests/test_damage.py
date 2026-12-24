"""Image damage: same settings as MedMNIST-C, repeatable, and worse at higher levels."""
import numpy as np
import pytest

from warnlight import damage

CASES = [(d, k) for d in damage.IMAGE_SETTINGS for k in damage.IMAGE_SETTINGS[d]]


@pytest.fixture(scope="module")
def image():
    """Smooth background, sharp-edged shapes and mild texture; mid-grey, so nothing clips early."""
    y, x = np.mgrid[:224, :224]
    img = 90 + 30 * np.sin(x / 23) + 20 * np.cos(y / 31)
    img[60:120, 50:110] += 50
    img[(x - 150) ** 2 + (y - 150) ** 2 < 900] -= 45
    img += np.random.default_rng(0).normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def error(a, b):
    return np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2))


def test_number_of_damage_types():
    assert {d: len(k) for d, k in damage.IMAGE_SETTINGS.items()} == {"xray": 13, "ct": 13, "ultrasound": 7}


@pytest.mark.parametrize("dataset,kind", CASES)
def test_level_zero_changes_nothing(image, dataset, kind):
    np.testing.assert_array_equal(damage.damage_image(image, dataset, kind, 0, seed=1), image)


@pytest.mark.parametrize("dataset,kind", CASES)
def test_higher_levels_move_further_from_the_original(image, dataset, kind):
    errors = [error(damage.damage_image(image, dataset, kind, s, seed=1), image) for s in range(1, 6)]
    assert errors[0] > 0
    assert errors[4] > errors[0]
    if kind == "pixelate":
        # Shrinking to exactly one half averages whole pixels, so the published 0.5 step can be
        # milder than 0.6. Only the last level must be the worst.
        assert errors[4] == max(errors)
    else:
        assert all(b >= 0.97 * a for a, b in zip(errors, errors[1:])), errors


@pytest.mark.parametrize("kind", ["gaussian_noise", "motion_blur", "impulse_noise"])
def test_same_seed_repeats_and_new_seed_differs(image, kind):
    dataset = "ultrasound" if kind == "motion_blur" else "xray"
    a, b, c = (damage.damage_image(image, dataset, kind, 3, seed=s) for s in (7, 7, 8))
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()


def test_output_keeps_shape_and_type(image):
    out = damage.damage_image(image, "ct", "jpeg", 5, seed=0)
    assert out.shape == image.shape and out.dtype == np.uint8


def test_gamma_matches_hand_calculation():
    flat = np.full((224, 224), 128, np.uint8)
    # floor(255.999 * (128/255) ** 1.6) = 85, X-ray level 5
    assert (damage.damage_image(flat, "xray", "gamma_up", 5, seed=0) == int(255.999 * (128 / 255) ** 1.6)).all()


def test_motion_blur_spreads_a_dot_along_one_line_and_keeps_its_light():
    dot = np.zeros((224, 224), np.uint8)
    dot[112, 112] = 255
    out = damage.motion_blur(dot, radius=9, sigma=10, angle=0)
    rows, cols = np.nonzero(out)
    assert set(rows) == {112}
    assert len(cols) == 19  # kernel width is 2 * radius + 1
    assert abs(int(out.sum()) - 255) <= 10  # only rounding is lost


# Strengths published for MedMNIST-C, typed again here so that a change in damage.py is noticed.
PUBLISHED_NOISE = {
    ("xray", "gaussian_noise"): [0.04, 0.05, 0.06, 0.07, 0.08],
    ("xray", "speckle_noise"): [0.05, 0.07, 0.10, 0.15, 0.20],
    ("xray", "impulse_noise"): [0.005, 0.01, 0.013, 0.017, 0.02],
    ("xray", "shot_noise"): [300, 200, 150, 100, 80],
    ("ct", "gaussian_noise"): [0.04, 0.08, 0.12, 0.16, 0.20],
    ("ct", "speckle_noise"): [0.05, 0.10, 0.20, 0.30, 0.40],
    ("ct", "impulse_noise"): [0.01, 0.02, 0.03, 0.05, 0.08],
    ("ct", "shot_noise"): [200, 100, 50, 25, 15],
    ("ultrasound", "speckle_noise"): [0.10, 0.15, 0.20, 0.25, 0.30],
}
SPREAD = {  # of one colour channel, on a picture that is mid-grey (0.5) everywhere
    "gaussian_noise": lambda c: c, "speckle_noise": lambda c: 0.5 * c,
    "impulse_noise": lambda c: 0.5 * np.sqrt(c), "shot_noise": lambda c: np.sqrt(0.5 / c),
}


@pytest.mark.parametrize("dataset,kind", PUBLISHED_NOISE)
def test_noise_has_the_published_strength(dataset, kind):
    grey = np.full((224, 224), 128, np.uint8)
    to_grey = 255 * np.sqrt(0.299**2 + 0.587**2 + 0.114**2)  # three separate channels are mixed into one
    for level, c in enumerate(PUBLISHED_NOISE[dataset, kind], 1):
        spread = damage.damage_image(grey, dataset, kind, level, seed=0).std()
        assert spread == pytest.approx(SPREAD[kind](c) * to_grey, rel=0.05), level


def test_every_noise_setting_is_checked_above():
    assert set(PUBLISHED_NOISE) == {(d, k) for d, k in CASES if k.endswith("noise")}
