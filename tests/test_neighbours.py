"""The rival check: distance to the nearest training examples inside the AI."""
import numpy as np
import pytest
import torch

from warnlight import models, neighbours


@pytest.mark.parametrize("kind,shape,width", [("image", (6, 64, 64), 512), ("ecg", (6, 540), 96 * 12)])
def test_features_come_with_the_same_logits_as_a_normal_prediction(kind, shape, width):
    torch.manual_seed(0)
    net = models.build(kind, 3, pretrained=False).eval()
    x = np.random.default_rng(0).integers(0, 255, shape).astype(np.uint8 if kind == "image" else np.float32)
    logits, inner = neighbours.predict_with_features(net, x, device="cpu", batch=4)
    np.testing.assert_allclose(logits, models.predict(net, x, device="cpu"), atol=1e-5)
    assert inner.shape == (6, width)
    assert torch.allclose(inner.norm(dim=1), torch.ones(6), atol=1e-3)


def test_familiar_inputs_score_higher_than_strange_ones():
    rng = np.random.default_rng(0)
    unit = lambda a: torch.tensor(a / np.linalg.norm(a, axis=1, keepdims=True), dtype=torch.float32)
    centre = np.eye(8)[0] * 5
    bank = unit(centre + rng.normal(size=(500, 8)) * 0.5)
    near = unit(centre + rng.normal(size=(50, 8)) * 0.5)
    far = unit(-centre + rng.normal(size=(50, 8)) * 0.5)
    assert neighbours.familiarity(near, bank, k=10).min() > neighbours.familiarity(far, bank, k=10).max()


def test_familiarity_is_minus_the_distance_to_the_kth_neighbour():
    bank = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    x = torch.tensor([[1.0, 0.0]])
    np.testing.assert_allclose(neighbours.familiarity(x, bank, k=1), [0], atol=1e-6)
    np.testing.assert_allclose(neighbours.familiarity(x, bank, k=2), [-np.sqrt(2)], rtol=1e-6)
    np.testing.assert_allclose(neighbours.familiarity(x, bank, k=3), [-2], rtol=1e-6)
