"""Round two: the six tests of docs/protocol_2.md and everything reported beside them (runs on the laptop).

Usage: python scripts/analyse_round2.py FOLDER [ROUND_ONE]
FOLDER holds NAME_learn_scores.npz and NAME_test_scores.npz, ROUND_ONE the predictions of round one (default
results/predictions). Writes results/results_2.json. Written and committed before any test input was scored.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import analyse  # noqa: E402
from warnlight import trial  # noqa: E402

NAMES = ("xray", "ct", "ultrasound", "ecg")
VERSIONS = ("clean", "noise")
GROUPS = {"noise used in training": ("gaussian_noise",), "related noise": ("shot_noise", "speckle_noise"), "impulse noise": ("impulse_noise",)}
MARKS = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")


def open_box(folder, name):
    read = lambda part: dict(np.load(Path(folder) / f"{name}_{part}_scores.npz"))
    return trial.versions(read("learn"), read("test"))


def keep(d, use):
    """Only some of the test inputs."""
    return d | {"labels": d["labels"][use], "group": d["group"][use], "logits": d["logits"][:, :, use], "quality": d["quality"][:, use], "familiarity": d["familiarity"][:, :, use]}


def as_recorded(d):
    """Test inputs without any added damage."""
    return d | {"conditions": d["conditions"][:1], "logits": d["logits"][:1], "quality": d["quality"][:1], "familiarity": d["familiarity"][:1]}


def one(job):
    """Everything about one input and one version, and what test 6 needs from it."""
    folder, name, version = job
    d = open_box(folder, name)[version]
    kinds = trial.kinds(d)
    split = {g: tuple(k for k in kinds if k in members) for g, members in GROUPS.items()}
    split["all other damage"] = tuple(k for k in kinds if not any(k in m for m in GROUPS.values()))
    right = (d["logits"].argmax(-1) == d["labels"]).mean((1, 2))
    names = [str(c) for c in d["conditions"]]
    measured, advice = trial.log_changes(d), trial.calls(d)
    table = trial.box_table(d)
    few = trial.few_inputs(d)
    out = {
        "n_test": len(d["labels"]), "n_groups": len(np.unique(d["group"])), "n_valid": len(d["learn_labels"]), "runs": d["logits"].shape[1],
        "accuracy": {"clean": float(right[0]), "damaged": float(right[1:].mean()), "clean_by_run": (d["logits"][0].argmax(-1) == d["labels"]).mean(1).tolist(), "commonest": float(np.bincount(d["labels"]).max() / len(d["labels"]))},
        "main": trial.effect(d), "main_95": trial.effect(d, level=0.95), "familiarity": trial.effect(d, level=0.95, by="familiarity"),
        "groups": {g: trial.effect(d, k, level=0.95) for g, k in split.items() if k},
        "slip_through": {**trial.slip_through(d), "familiarity": trial.slip_through(d, by="familiarity")["gated"]},
        "kinds": {k: {"accuracy": {c.split(":")[1]: float(r) for c, r in zip(names, right) if c.split(":")[0] == k}, "trial": advice[k]["log_change"], "use": advice[k]["use"], "measured": measured[k],
                      "few_inputs_right": float(np.mean((few[:, i] < 0) == (measured[k] < 0)))} for i, k in enumerate(kinds)},
        "few_inputs_earn": float(np.mean((few < 0) * np.array([measured[k] for k in kinds]))),
    }
    if name == "ecg":
        real, marked = as_recorded(d), np.any([d[m] for m in MARKS], axis=0)
        out["real_noise"] = trial.effect(real) | {"marked": int(marked.sum()), "accuracy_marked": float((real["logits"][0].argmax(-1) == real["labels"])[:, marked].mean()), "accuracy_unmarked": float((real["logits"][0].argmax(-1) == real["labels"])[:, ~marked].mean()),
                                                  "only_marked": trial.effect(keep(real, marked), level=0.95), "only_unmarked": trial.effect(keep(real, ~marked), level=0.95)}
    return (name, version), out, table


def round_one(job):
    """The comparison of round one again, now with the luck of training in the error bar."""
    folder, name = job
    d = analyse.load(Path(folder), name)
    return name, {"corrected": trial.effect(d, level=1 - 0.05 / 8), "95": trial.effect(d, level=0.95)}


def earned(tables, rule):
    """Average log change a rule earns: over damage types, then over inputs and versions."""
    return float(np.mean([np.mean([rule[key][k] * np.log(x[:, 1].mean() / x[:, 0].mean()) for k, (x, _) in t.items()]) for key, t in tables.items()]))


def main(folder, old=ROOT / "results/predictions"):
    calls = json.loads((ROOT / "docs/calls.json").read_text())
    with ProcessPoolExecutor(6) as pool:
        again = pool.map(round_one, [(old, n) for n in NAMES])
        found = list(pool.map(one, [(folder, n, v) for n in NAMES for v in VERSIONS]))
        out = {"inputs": {n: {v: r for (name, v), r, _ in found if name == n} | {"entry_check": calls["inputs"][n]["entry_check"]} for n in NAMES}, "round_one_with_training_luck": dict(again)}
    tables = {key: t for key, _, t in found}
    advice = {(n, v): {k: c["use"] for k, c in calls["inputs"][n]["trial"][v].items()} for n, v in tables}
    for n, v in tables:  # the advice in the committed file must be the one the analysis uses
        assert advice[n, v] == {k: c["use"] for k, c in out["inputs"][n][v]["kinds"].items()}, (n, v)
    rules = {"trial": advice, "never": {b: dict.fromkeys(t, False) for b, t in tables.items()}, "always": {b: dict.fromkeys(t, True) for b, t in tables.items()},
             "pixel noise on clean version": {b: trial.noise_rule(b[1], t) for b, t in tables.items()},
             "hindsight": {b: {k: bool(x[:, 1].mean() < x[:, 0].mean()) for k, (x, _) in t.items()} for b, t in tables.items()}}
    right = [out["inputs"][n][v]["kinds"][k] for n, v in tables for k in tables[n, v]]
    clear = [c for c in right if abs(np.expm1(c["measured"])) > 0.05]
    out["test_6"] = {"a": trial.compare_rules(tables, advice, rules["never"]), "b": trial.compare_rules(tables, advice, rules["pixel noise on clean version"]), "earned": {k: earned(tables, r) for k, r in rules.items()},
                     "types": len(right), "direction_right": int(sum(c["use"] == (c["measured"] < 0) for c in right)), "clear_types": len(clear), "direction_right_clear": int(sum(c["use"] == (c["measured"] < 0) for c in clear))}
    out["real_noise_expected"] = calls["real_noise"]
    path = ROOT / "results/results_2.json"
    path.with_suffix(".part").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    path.with_suffix(".part").replace(path)
    for n in NAMES:
        for v in VERSIONS:
            m = out["inputs"][n][v]["main"]
            print(f"{n:11s}{v:6s} accuracy {out['inputs'][n][v]['accuracy']['clean']:.3f} change {100 * m['relative']:+.1f} % [{100 * m['relative_low']:+.1f}, {100 * m['relative_high']:+.1f}] {m['verdict']}")
    m = out["inputs"]["ecg"]["clean"]["real_noise"]
    print(f"real noise: {100 * m['relative']:+.1f} % [{100 * m['relative_low']:+.1f}, {100 * m['relative_high']:+.1f}] {m['verdict']}, expected: {calls['real_noise']['expected_direction']}")
    print("test 6", json.dumps(out["test_6"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
