"""Round one with a second kind of luck in the error bar: other training runs, not only other patients.

Usage: python scripts/training_luck.py [FILE]      Writes FILE (default results/training_luck.json). Added after the test set was opened.
The estimate is the one in results.json. Only the interval differs (see bar() in src/warnlight/trial.py).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import analyse  # noqa: E402
from warnlight import experiment, trial  # noqa: E402


def one(name):
    d = analyse.load(ROOT / "results/predictions", name)
    if name == "ecg":  # fusion beats are not a class of the task
        d = analyse.keep(d, d["labels"] < len(analyse.ECG_CLASSES))
    return name, {"corrected": trial.effect(d, level=1 - 0.05 / experiment.COMPARISONS), "95": trial.effect(d, level=0.95)}


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(one, analyse.NAMES))
    old = json.loads((ROOT / "results/results.json").read_text())
    for n, r in out.items():
        assert abs(r["95"]["difference"] - old[n]["main"]["gated"]["difference"]) < 1e-7, n
        print(n, {k: f"{100 * v['relative']:.0f} [{100 * v['relative_low']:.0f}, {100 * v['relative_high']:.0f}] {v['verdict']}" for k, v in r.items()})
    Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/training_luck.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
