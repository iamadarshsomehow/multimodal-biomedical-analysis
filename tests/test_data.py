"""Splits keep patients apart, and the copy finder finds copies."""
import numpy as np

from warnlight import data


def test_split_keeps_each_patient_in_one_part_and_balances_labels():
    rng = np.random.default_rng(0)
    patient = np.repeat(np.arange(400), rng.integers(1, 4, 400))
    sick = rng.random(400) < 0.3
    part = data.split_patients(patient, sick[patient], seed=0)
    for p in np.unique(patient):
        assert len(set(part[patient == p])) == 1
    share = {k: len(np.unique(patient[part == k])) / 400 for k in ("train", "valid", "test")}
    np.testing.assert_allclose([share["train"], share["valid"], share["test"]], [0.60, 0.15, 0.25], atol=0.01)
    rates = [sick[np.unique(patient[part == k])].mean() for k in ("train", "valid", "test")]
    assert max(rates) - min(rates) < 0.03


def test_split_repeats_and_ignores_row_order():
    patient = np.repeat(np.arange(100), 2)
    label = np.repeat(np.arange(100) % 3 == 0, 2)
    order = np.random.default_rng(1).permutation(200)
    a = data.split_patients(patient, label, seed=5)
    np.testing.assert_array_equal(a[order], data.split_patients(patient[order], label[order], seed=5))


def test_find_copies_sees_exact_and_slightly_changed_copies_only():
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    pictures = np.stack([gaussian_filter(rng.normal(size=(224, 224)), 6) for _ in range(20)])
    pictures = ((pictures - pictures.min()) / np.ptp(pictures) * 255).astype(np.uint8)
    other = pictures[[3, 7]].copy()
    other[1] = np.clip(other[1] * 0.9 + 10 + rng.normal(0, 2, (224, 224)), 0, 255).astype(np.uint8)
    pairs = data.find_copies(pictures, other)
    assert [(i, j) for i, j, _ in pairs] == [(3, 0), (7, 1)]
    assert data.find_copies(pictures) == []
