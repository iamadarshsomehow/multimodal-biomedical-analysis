"""build.py --check notices changed results and never overwrites the stored ones."""
import sys

import pytest
from conftest import REPO

sys.path.insert(0, str(REPO / "scripts"))
import build  # noqa: E402

STORED = b'{"augrc": 0.1}'


@pytest.fixture
def analysis_finds(tmp_path, monkeypatch):
    """A small stand-in for the repository, where the analysis writes whatever the test says."""
    (tmp_path / "results/predictions").mkdir(parents=True)
    (tmp_path / "results/predictions.json").write_text("{}")
    results = tmp_path / "results/results.json"
    results.write_bytes(STORED)
    for name in ("training_luck", "results_2", "round2_check", "ecg_front_end", "ecg_circuit"):
        (tmp_path / f"results/{name}.json").write_bytes(b"{}")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "RESULTS", results)
    for step in ("write_tables", "write_readme", "papers", "write_snippets"):
        monkeypatch.setattr(build, step, lambda *_: None)

    def finds(content):
        def script(*jobs):
            for name, *folder in jobs:
                if name == "analyse.py":
                    (build.Path(folder[0]) / "results.json" if folder else results).write_bytes(content)
                if name == "training_luck.py" and folder:
                    build.Path(folder[0]).write_bytes(b"{}")

        monkeypatch.setattr(build, "script", script)
        return results

    return finds


def test_check_fails_every_time_when_the_numbers_differ(analysis_finds):
    results = analysis_finds(b'{"augrc": 0.2}')
    for _ in range(2):
        with pytest.raises(SystemExit, match="results.json"):
            build.main(["--check"])
        assert results.read_bytes() == STORED


def test_check_passes_twice_when_the_numbers_agree(analysis_finds):
    results = analysis_finds(STORED)
    build.main(["--check"])
    build.main(["--check"])
    assert results.read_bytes() == STORED


def test_a_normal_build_stores_the_new_numbers(analysis_finds):
    results = analysis_finds(b'{"augrc": 0.2}')
    build.main([])
    assert results.read_bytes() == b'{"augrc": 0.2}'
