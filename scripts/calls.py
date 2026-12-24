"""Round two: write down the trial's advice before any test input is scored (runs on the laptop).

Usage: python scripts/calls.py FOLDER     FOLDER holds NAME_learn_scores.npz and checksums.txt from Colab
Writes docs/calls.json from validation inputs only. Commit it and add a time stamp before the test.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import trial  # noqa: E402

NAMES = ("xray", "ct", "ultrasound", "ecg")
NOISE = {"xray": "gaussian_noise", "ct": "gaussian_noise", "ultrasound": "speckle_noise", "ecg": "muscle"}  # used in the entry check


def sha256(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(folder):
    sums = {Path(name).name: value for value, name in (line.split() for line in (Path(folder) / "checksums.txt").read_text().splitlines())}
    out = {"protocol": sha256(ROOT / "docs/protocol_2.md"), "log": sha256(ROOT / "docs/protocol_2_log.md"), "inputs": {}}
    for name in NAMES:
        boxes = trial.versions(dict(np.load(Path(folder) / f"{name}_learn_scores.npz")))
        out["inputs"][name] = {"entry_check": trial.entry_check(boxes, NOISE[name]), "trial": {v: trial.calls(d) for v, d in boxes.items()}, "all_damage": {v: trial.overall(d) for v, d in boxes.items()}}
        if name == "ecg":
            change = trial.overall(boxes["clean"])
            out["real_noise"] = {"log_change_on_artificial_damage": change, "expected_direction": "helps" if change < 0 else "does not help"}
    out["networks"] = {k: v for k, v in sums.items() if k.endswith(".pt")}
    out["test_files"] = {k: v for k, v in sums.items() if k.endswith("_test.npz")}
    assert len(out["networks"]) == 100 and len(out["test_files"]) == 4, (len(out["networks"]), len(out["test_files"]))
    (ROOT / "docs/calls.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, v in out["inputs"].items():
        e = v["entry_check"]
        print(name, {k: round(a, 3) for k, a in e["accuracy"].items()}, "commonest", round(e["commonest"], 3), "| lost to", e["noise"], {k: round(a, 3) for k, a in e["lost"].items()}, "works" if e["noise_training_works"] else "DOES NOT WORK")
        for version, calls in v["trial"].items():
            print("  ", version, "use for:", [k for k, c in calls.items() if c["use"]], "| all damage", round(v["all_damage"][version], 3))
    print("real noise:", out["real_noise"])


if __name__ == "__main__":
    main(sys.argv[1])
