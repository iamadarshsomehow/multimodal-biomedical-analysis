"""Noise in training: right strength, half of the inputs, and nothing changes when it is switched off."""
import numpy as np
import torch

from warnlight import models


def generator():
    return torch.Generator().manual_seed(0)


def test_half_of_the_pictures_get_noise_between_zero_and_the_strongest():
    grey = torch.full((4000, 24, 24), 128, dtype=torch.uint8)
    x = models.to_input(grey)
    out = models.add_noise(x, 0.20, generator())
    spread = (out[:, 0] * 0.229 + 0.485).flatten(1).std(1)
    noisy = (out != x).flatten(1).any(1)
    assert 0.46 < noisy.float().mean() < 0.54
    assert 0.09 < spread[noisy].mean() < 0.11 and 0.185 < spread.max() < 0.215
    assert torch.equal(out[~noisy], x[~noisy])
    back = [out[:, c] * s + m for c, m, s in zip(range(3), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    assert torch.allclose(back[0], back[2], atol=1e-5) and back[0].min() >= -1e-5 and back[0].max() <= 1 + 1e-5


def test_ecg_noise_stays_in_the_filter_band_and_dead_leads_stay_dead():
    t = torch.arange(1800) / 180
    x = torch.stack([torch.sin(2 * np.pi * 5 * t) * 2**0.5] * 11 + [torch.zeros(1800)]).repeat(600, 1, 1)
    out = models.add_noise(x, 0.5, generator())
    changed = (out[:, 0] != x[:, 0]).any(1)
    assert 0.42 < changed.float().mean() < 0.58
    assert (out[:, 11] == 0).all() and torch.allclose(out[changed][:, 0].std(-1), torch.ones(1), atol=0.02)
    power = torch.fft.rfft(out[changed][:, 0] - x[changed][:, 0]).abs() ** 2
    f = torch.fft.rfftfreq(1800, 1 / 180)
    assert power[:, f > 60].sum() < 0.02 * power.sum()


def test_noise_off_gives_the_same_network_as_before_and_on_gives_another():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(64, 540)).astype(np.float32), rng.integers(0, 2, 64)
    a, b, c = (models.fit("ecg", x, y, 2, 1, seed=1, lr=1e-3, batch=16, device="cpu", **k) for k in ({}, {"noise": 0.0}, {"noise": 0.5}))
    w = lambda net: net.head.weight.detach()
    assert torch.equal(w(a), w(b)) and not torch.equal(w(a), w(c))


def test_twelve_lead_network_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 256)
    x = rng.normal(size=(256, 12, 400)).astype(np.float16)
    x[:, 7] += (2 * y[:, None] - 1).astype(np.float16)
    net = models.fit("ecg", x, y, 2, 6, seed=0, lr=3e-3, batch=32, device="cpu")
    assert (models.predict(net, x, device="cpu").argmax(1) == y).mean() > 0.95
