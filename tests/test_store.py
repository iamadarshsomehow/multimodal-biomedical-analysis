"""Large prediction files are cut into pieces for GitHub and come back exactly the same."""
import numpy as np

from warnlight import store


def test_cut_and_joined_arrays_are_identical(tmp_path):
    rng = np.random.default_rng(0)
    d = {"big": rng.random((7, 300, 4), np.float32), "small": np.arange(5), "word": np.array("ecgplus"), "middle": rng.integers(0, 99, (3, 500), np.int16)}
    store.save(tmp_path, "x", d, limit=9_000)
    files = sorted(p.name for p in tmp_path.glob("*.npz"))
    assert len(files) > 3 and "x.npz" in files
    assert set(np.load(tmp_path / "x.npz").files) >= {"small", "word"}
    back = store.load(tmp_path, "x")
    assert back.keys() == d.keys()
    assert all(np.array_equal(back[k], d[k]) and back[k].dtype == d[k].dtype for k in d)


def test_a_small_file_stays_whole_and_names_do_not_mix(tmp_path):
    store.save(tmp_path, "ecg", {"a": np.ones(3)})
    store.save(tmp_path, "ecg_other", {"a": np.zeros(3)})
    assert len(list(tmp_path.glob("*.npz"))) == 2
    assert store.load(tmp_path, "ecg")["a"].sum() == 3
