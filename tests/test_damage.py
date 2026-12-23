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
