"""Saved steps are reused only with the same models and data, and changed files are refused."""
import hashlib
import json
import sys

import pytest
from conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
import predict  # noqa: E402


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """Five models and the prepared data as tiny files, all listed in docs/frozen.json."""
    (tmp_path / "models").mkdir()
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(predict, "WORK", tmp_path)
    monkeypatch.setattr(predict, "ROOT", tmp_path)

    def write(models="first", data="data"):
        sums = {"models": {}, "prepared_data": {}}
        for path, text, group in [(f"models/ecgplus_{s}.pt", f"{models} {s}", "models") for s in range(5)] + [(f"{n}.npz", data, "prepared_data") for n in ("ecg", "extra_ecg")]:
            (tmp_path / path).write_text(text)
            sums[group][path.split("/")[-1]] = hashlib.sha256(text.encode()).hexdigest()
        (tmp_path / "docs/frozen.json").write_text(json.dumps(sums))

    write()
    return write


def test_saved_steps_belong_to_one_set_of_models_and_data(machine):
    first = predict.check_files("ecg", "ecgplus")
    assert predict.check_files("ecg", "ecgplus") == first
    machine(models="second")
    second = predict.check_files("ecg", "ecgplus")
    machine(data="other")
    assert len({first, second, predict.check_files("ecg", "ecgplus")}) == 3


@pytest.mark.parametrize("name", ["models/ecgplus_3.pt", "ecg.npz", "extra_ecg.npz"])
def test_a_changed_file_is_refused(machine, name):
    (predict.WORK / name).write_text("changed")
    with pytest.raises(SystemExit, match=name.split("/")[-1]):
        predict.check_files("ecg", "ecgplus")


def test_a_file_without_a_recorded_checksum_is_reported(machine, capsys):
    listed = predict.ROOT / "docs/frozen.json"
    sums = json.loads(listed.read_text())
    del sums["prepared_data"]["extra_ecg.npz"]
    listed.write_text(json.dumps(sums))
    predict.check_files("ecg", "ecgplus")
    assert "extra_ecg.npz has no recorded checksum" in capsys.readouterr().out
