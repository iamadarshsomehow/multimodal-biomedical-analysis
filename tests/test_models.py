"""Models give the right shapes, training learns an easy task, and results repeat."""
import numpy as np
import pytest
import torch

from warnlight import models


def easy_images(n=96):
    """Class 1 has a bright square; class 0 does not."""
    rng = np.random.default_rng(0)
    y = np.arange(n) % 2
    x = rng.integers(60, 100, (n, 32, 32), dtype=np.uint8)
    x[y == 1, 8:24, 8:24] += 100
    return x, y


def test_image_model_output_shape():
    net = models.build("image", classes=11, pretrained=False)
    assert net(models.to_input(torch.zeros(2, 64, 64, dtype=torch.uint8))).shape == (2, 11)


def test_ecg_model_output_shape_and_size():
    net = models.build("ecg", classes=3)
    assert net(models.to_input(torch.zeros(2, 540))).shape == (2, 3)
    assert sum(p.numel() for p in net.parameters()) < 1_000_000


def test_image_input_is_scaled_like_imagenet():
    x = models.to_input(torch.full((1, 4, 4), 255, dtype=torch.uint8))
    assert x.shape == (1, 3, 4, 4)
    assert x[0, 0, 0, 0].item() == pytest.approx((1 - 0.485) / 0.229, rel=1e-4)


def test_augmentation_moves_the_picture_but_not_its_brightness():
    x = torch.zeros(1, 1, 64, 64)
    x[..., 24:40, 24:40] = 1.0
    x = x.repeat(8, 1, 1, 1)
    generator = torch.Generator().manual_seed(0)
    out = models.move(x, generator, flip=False)
    assert not torch.allclose(out, x)
    assert out.max() <= 1.0 + 1e-5
    assert torch.allclose(models.move(x, generator, flip=False, strength=0.0), x, atol=1e-4)


def test_flip_is_only_used_when_asked():
    x = torch.zeros(64, 1, 16, 16)
    x[..., :4] = 1.0  # bright left edge
    generator = torch.Generator().manual_seed(0)
    kept = models.move(x, generator, flip=False, strength=0.0)
    flipped = models.move(x, generator, flip=True, strength=0.0)
    assert (kept[..., 0] > 0.5).all()
    share = (flipped[:, 0, 8, -1] > 0.5).float().mean()
    assert 0.3 < share < 0.7


def test_training_learns_an_easy_task_and_repeats_for_a_seed():
    x, y = easy_images()
    run = lambda seed: models.fit("image", x, y, classes=2, epochs=8, seed=seed, lr=1e-3, batch=16, pretrained=False, device="cpu")
    first = models.predict(run(0), x, device="cpu")
    assert (first.argmax(1) == y).mean() > 0.95
    np.testing.assert_allclose(first, models.predict(run(0), x, device="cpu"), atol=1e-4)
    assert not np.allclose(first, models.predict(run(1), x, device="cpu"), atol=1e-2)


def test_class_weights_grow_with_rarity_but_gently():
    w = models.class_weights(np.array([0] * 900 + [1] * 100), 2)
    assert w[1] / w[0] == pytest.approx(3.0)  # square root of 9
