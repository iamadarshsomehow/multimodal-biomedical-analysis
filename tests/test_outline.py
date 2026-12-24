"""Lung outlining: the overlap score, the simple method, and a U-Net that really learns."""
import numpy as np
import pytest
import torch

from warnlight import outline


def fake_chest(n, size=64, seed=0):
    """Bright body on a black background with two dark ovals for lungs; the mask marks the ovals."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size] / size
    images, masks = [], []
    for _ in range(n):
        cx, cy, w, h = 0.5 + rng.uniform(-0.03, 0.03), 0.5 + rng.uniform(-0.03, 0.03), rng.uniform(0.1, 0.13), rng.uniform(0.2, 0.26)
        body = ((x - cx) / 0.44) ** 2 + ((y - cy) / 0.48) ** 2 < 1
        lungs = sum((((x - cx - s * 0.2) / w) ** 2 + ((y - cy) / h) ** 2 < 1).astype(int) for s in (-1, 1)) > 0
        img = np.where(body, 190, 5) - 110 * lungs + rng.normal(0, 6, x.shape)
        images.append(np.clip(img, 0, 255).astype(np.uint8))
        masks.append(lungs.astype(np.uint8))
    return np.stack(images), np.stack(masks)


def test_dice_hand_worked():
    a = np.array([[1, 1, 0, 0]])
    b = np.array([[1, 0, 1, 0]])
    assert outline.dice(a, b) == pytest.approx(0.5)  # 2 * 1 shared / (2 + 2)
    assert outline.dice(a, a) == 1.0
    assert outline.dice(np.zeros((2, 2)), np.ones((2, 2))) == 0.0


def test_expected_dice_is_high_when_sure_and_lower_when_unsure():
    sure = np.zeros((8, 8))
    sure[2:6, 2:6] = 1.0
    unsure = np.where(sure > 0, 0.6, 0.4)
    assert outline.expected_dice(sure) == pytest.approx(1.0)
    assert outline.expected_dice(unsure) < 0.6
    assert outline.expected_dice(np.zeros((8, 8))) == 0.0  # found nothing: not to be trusted


def test_threshold_method_finds_both_lungs():
    images, masks = fake_chest(6, size=128)
    for img, m in zip(images, masks):
        assert outline.dice(outline.threshold_lungs(img), m) > 0.9


def test_threshold_method_survives_a_blank_image():
    assert outline.threshold_lungs(np.zeros((64, 64), np.uint8)).sum() == 0


def test_unet_shape_and_size():
    net = outline.UNet()
    assert net(torch.zeros(2, 1, 64, 64)).shape == (2, 1, 64, 64)
    assert 0.3e6 < sum(p.numel() for p in net.parameters()) < 5e6


def test_unet_learns_and_repeats_for_a_seed():
    x, m = fake_chest(24)
    xt, mt = fake_chest(8, seed=1)
    run = lambda: outline.predict(outline.fit(x, m, epochs=25, seed=0, width=8, device="cpu"), xt, device="cpu")
    p = run()
    assert p.shape == (8, 64, 64) and 0 <= p.min() and p.max() <= 1
    assert np.mean([outline.dice(a > 0.5, b) for a, b in zip(p, mt)]) > 0.9
    np.testing.assert_allclose(p, run(), atol=1e-4)


def test_template_is_the_average_shape_with_the_best_cut_on_training_images():
    masks = np.zeros((10, 32, 32), np.uint8)
    masks[:, 8:24, 8:24] = 1
    masks[:2, :, :8] = 1  # rare extra area, must be left out
    shape = outline.average_shape(masks)
    np.testing.assert_array_equal(shape, masks[-1])


def test_lung_results_have_intervals_and_find_the_better_method():
    rng = np.random.default_rng(0)
    c, n = ["clean", "blur:1", "blur:2"], 34
    d = {"conditions": np.array(c), "unet": rng.uniform(0.94, 0.98, (3, 5, n)), "expected": rng.uniform(0.9, 1, (3, 5, n)),
         "threshold": rng.uniform(0.6, 0.9, (3, n)), "template": rng.uniform(0.7, 0.8, (3, n)), "quality": np.zeros((3, n, 4))}
    r = outline.evaluate(d, draws=200)
    assert r["clean"]["unet"]["low"] < r["clean"]["unet"]["mean"] < r["clean"]["unet"]["high"]
    assert r["clean"]["unet - threshold"]["low"] > 0 and r["levels"]["2"]["unet - template"]["low"] > 0
    assert set(r["kinds"]) == {"blur"} and r == outline.evaluate(d, draws=200)
