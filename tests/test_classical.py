"""The classical comparison learns easy tasks from shape alone."""
import numpy as np

from test_models import easy_images
from warnlight import classical


def test_classical_image_method_learns_an_easy_task():
    x, y = easy_images(96)
    big = np.repeat(np.repeat(x, 7, axis=1), 7, axis=2)
    model = classical.fit(big[:64], y[:64])
    logits = classical.predict(model, big[64:])
    assert logits.shape == (32, 2)
    assert (logits.argmax(1) == y[64:]).mean() > 0.9


def test_classical_ecg_method_learns_three_shapes():
    rng = np.random.default_rng(0)
    t = np.linspace(-1, 1, 540)
    shapes = np.stack([np.exp(-(t**2) / 0.001), np.exp(-(t**2) / 0.05), -np.exp(-(t**2) / 0.05)])
    y = np.arange(150) % 3
    x = (shapes[y] + rng.normal(0, 0.05, (150, 540))).astype(np.float32)
    logits = classical.predict(classical.fit(x[:90], y[:90]), x[90:])
    assert (logits.argmax(1) == y[90:]).mean() > 0.95
