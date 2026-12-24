"""Splits keep patients apart, and the copy finder finds copies."""
import numpy as np
import pytest

from warnlight import data, ecg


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


def test_drop_copies_removes_the_training_copy_and_keeps_test_and_validation():
    rng = np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    x = np.stack([gaussian_filter(rng.normal(size=(224, 224)), 6) for _ in range(7)])
    x = ((x - x.min()) / np.ptp(x) * 255).astype(np.uint8)
    x[4] = x[1]  # validation image also in training
    x[6] = x[5]  # the same test image twice
    part = np.array(["train", "train", "train", "valid", "valid", "test", "test"])
    kept = data.drop_copies(x, part)
    assert kept.tolist() == ["train", "copy", "train", "valid", "valid", "test", "copy"]
    assert part[1] == "train"  # the input is not changed


def test_load_part_gives_filtered_beats_without_rare_groups(tmp_path):
    t = np.arange(20 * ecg.FS) / ecg.FS
    beats = np.arange(ecg.FS, 18 * ecg.FS, ecg.FS)
    group = np.array(["N"] * len(beats)); group[3], group[5], group[7] = "S", "V", "F"
    arrays = {}
    for r in ecg.VALID:
        arrays |= {f"sig_{r}": np.sin(t).astype(np.float32), f"beat_{r}": beats, f"group_{r}": group}
    np.savez(tmp_path / "ecg.npz", **arrays)
    x, y, patient = data.load_part(tmp_path, "ecg", "valid")
    assert x.shape == (5 * (len(beats) - 1), ecg.WINDOW)
    assert np.bincount(y).tolist() == [5 * (len(beats) - 3), 5, 5]
    assert sorted(set(patient)) == sorted(ecg.VALID)


def test_extra_data_is_added_to_training_only(tmp_path):
    x, y = np.zeros((4, 8, 8), np.uint8), np.array([0, 1, 0, 1])
    np.savez(tmp_path / "xray.npz", images=x, labels=y, part=np.array(["train", "train", "valid", "test"]))
    np.savez(tmp_path / "extra_xray.npz", x=np.ones((3, 8, 8), np.uint8), y=np.array([1, 1, 1]))
    assert len(data.load_part(tmp_path, "xray", "train")[0]) == 2
    more, label, _ = data.load_part(tmp_path, "xray", "train", extra=True)
    assert len(more) == 5 and label.tolist() == [0, 1, 1, 1, 1]
    assert len(data.load_part(tmp_path, "xray", "valid", extra=True)[0]) == 1
    assert len(data.load_part(tmp_path, "xray", "test", extra=True)[0]) == 1


@pytest.mark.parametrize("part,records", [("train", ecg.TRAIN), ("valid", ecg.VALID), ("test", ecg.TEST)])
def test_each_ecg_part_holds_its_own_patients_and_numbers_n_s_v_as_0_1_2(tmp_path, part, records):
    beats = np.arange(1, 9) * ecg.FS
    group = np.array(list("NNNNNSSV"))
    np.savez(tmp_path / "ecg.npz", **{k: v for r in ecg.TRAIN + ecg.VALID + ecg.TEST for k, v in ((f"sig_{r}", np.sin(np.arange(3600) / 50)), (f"beat_{r}", beats), (f"group_{r}", group))})
    _, y, patient = data.load_part(tmp_path, "ecg", part)
    assert set(patient) == set(records)
    assert np.bincount(y).tolist() == [5 * len(records), 2 * len(records), len(records)]


@pytest.mark.parametrize("part,brightness", [("train", 10), ("valid", 20), ("test", 30)])
def test_each_image_part_holds_its_own_images(tmp_path, part, brightness):
    names, value = np.array(["train", "train", "valid", "test"]), np.array([10, 10, 20, 30], np.uint8)
    np.savez(tmp_path / "xray.npz", images=np.tile(value[:, None, None], (1, 8, 8)), labels=value, part=names, patient=value)
    x, y, patient = data.load_part(tmp_path, "xray", part)
    assert set(x.ravel()) == set(y) == set(patient) == {brightness} and len(x) == (names == part).sum()
