"""Round two: preparing the new data, and the lock on the test inputs."""
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_round2 as prepare  # noqa: E402

nib = pytest.importorskip("nibabel")


def scan_with(tmp_path, monkeypatch, flip):
    """A made-up body. The liver is a box; its front is brighter than its back and its right end is black."""
    ct = np.full((60, 50, 40), -1024, np.float32)  # axes: towards the patient's right-to-left, front, up
    liver = np.zeros_like(ct, np.uint8)
    liver[10:40, 10:30, 5:35] = 1
    ct[10:40, 10:20, 5:35], ct[10:40, 20:30, 5:35] = 40, 140  # back, front
    ct[34:40, 10:30, 5:35] = -160  # the end on the side of larger x, which is the patient's right in RAS axes
    spleen = np.zeros_like(liver)
    spleen[5:20, 5:20, 0:20] = 1  # touches the bottom, so it must be left out
    affine = np.diag([1.5, 1.5, 1.5, 1])
    if flip:  # the same body stored in the opposite direction along x and y
        ct, liver, spleen = (v[::-1, ::-1] for v in (ct, liver, spleen))
        affine = np.array([[-1.5, 0, 0, 59 * 1.5], [0, -1.5, 0, 49 * 1.5], [0, 0, 1.5, 0], [0, 0, 0, 1.0]])
    with zipfile.ZipFile(tmp_path / "ct.zip", "w") as z:
        put = lambda name, v: z.writestr(name, gzip.compress(nib.Nifti1Image(v.copy(), affine).to_bytes(), 1))
        put("s0001/ct.nii.gz", ct)
        for f in {f for files in prepare.ORGANS.values() for f in files}:
            put(f"s0001/segmentations/{f}.nii.gz", {"liver": liver, "spleen": spleen}.get(f, np.zeros_like(liver)))
    monkeypatch.setattr(prepare, "DATA", tmp_path)


@pytest.mark.parametrize("flip", [False, True])
def test_organ_slices_have_the_front_on_top_and_the_patients_right_on_the_left(tmp_path, monkeypatch, flip):
    scan_with(tmp_path, monkeypatch, flip)
    found = prepare.organ_slices("s0001")
    assert [(list(prepare.ORGANS)[c], h) for _, c, h in found] == [("liver", 25), ("liver", 50), ("liver", 75)]
    x = found[1][0].astype(int)
    assert x.shape == (224, 224)
    middle = x[:, 150]
    assert abs(middle[80] - 300 / 400 * 255) < 3 and abs(middle[145] - 200 / 400 * 255) < 3  # front above back
    assert x[80, 15] < 5 and x[80, 200] > 150  # the black right end is on the left of the picture
    assert middle[5] == 0 and middle[218] == 0  # padded with air to a square


def test_ecg_labels_need_a_class_and_call_mixed_records_abnormal():
    t = pd.DataFrame({"scp_codes": ["{'NORM': 100.0, 'SR': 0.0}", "{'NORM': 80.0, 'IMI': 15.0}", "{'LVH': 50.0}", "{'SR': 0.0}"]})
    s = pd.DataFrame({"diagnostic": [1, 1, 1, np.nan], "diagnostic_class": ["NORM", "MI", "HYP", np.nan]}, index=["NORM", "IMI", "LVH", "SR"])
    assert prepare.ecg_labels(t, s).tolist() == [0, 1, 1, -1]


def test_random_subset_is_fixed_and_not_larger_than_asked():
    rows = np.arange(100, 5000)
    a = prepare.some(rows, 1000)
    assert len(set(a)) == 1000 and (a == prepare.some(rows, 1000)).all() and (np.diff(a) > 0).all()
    assert (prepare.some(rows, 10**6) == rows).all()


def test_test_inputs_stay_closed_until_calls_match(tmp_path, monkeypatch):
    import predict_round2 as predict

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/protocol_2.md").write_text("rules")
    net, closed = tmp_path / "xray_clean_0.pt", tmp_path / "xray_test.npz"
    net.write_bytes(b"network"), closed.write_bytes(b"test inputs")
    monkeypatch.setattr(predict, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        predict.unlock([net], closed)
    sha = predict.sha256
    good = {"protocol": sha(tmp_path / "docs/protocol_2.md"), "networks": {net.name: sha(net)}, "test_files": {closed.name: sha(closed)}}
    calls = tmp_path / "docs/calls.json"
    calls.write_text(json.dumps(good))
    with pytest.raises(AssertionError, match="time stamp"):
        predict.unlock([net], closed)
    (tmp_path / "docs/calls.json.ots").write_bytes(b"stamp")
    predict.unlock([net], closed)
    for key in good:
        bad = good | {key: "x" if key == "protocol" else {k: "x" for k in good[key]}}
        calls.write_text(json.dumps(bad))
        with pytest.raises(AssertionError):
            predict.unlock([net], closed)
