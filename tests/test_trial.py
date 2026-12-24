"""The trial: does the quality check help on a few damaged inputs of one's own, and does that carry over?"""
import numpy as np
import pytest

from tests.test_experiment import world
from warnlight import experiment, scores, trial


def test_effect_equals_the_plain_definition():
    d = world(True, n=400, seeds=3)
    r = trial.effect(d, draws=100)
    w = experiment.mix_weights(d["conditions"], 400, 0.5).ravel()
    table = experiment.warning_scores({k: v for k, v in d.items() if not k.startswith("learn")}, 0)
    by_run = [scores.augrc(g["test"].ravel(), g["wrong"].ravel(), w) - scores.augrc(c["test"].ravel(), c["wrong"].ravel(), w) for g, c in zip(table["gated"], table["calibrated"])]
    assert r["difference"] == pytest.approx(np.mean(by_run))
    assert r["by_run"] == pytest.approx(by_run)
    assert r["low"] < r["difference"] < r["high"] and r["runs"] == 3


def test_calls_use_validation_data_only():
    d = world(True, n=600, seeds=2)
    calls = trial.calls(d)
    assert set(calls) == {"blur", "haze"} and all(c["use"] == (c["log_change"] < 0) for c in calls.values())
    changed = d | {"logits": -d["logits"], "quality": d["quality"] * 0, "labels": 1 - d["labels"]}
    assert trial.calls(changed) == calls


def test_the_trial_says_use_where_quality_sees_silent_mistakes_and_not_where_it_is_noise():
    assert trial.calls(world(True, n=2000))["haze"]["use"]
    d = world(True, n=2000)  # now the damage is visible but harmless: damaged inputs keep the clean answers
    d["learn_logits"] = np.repeat(d["learn_logits"][:1], 3, axis=0)
    doubtful = (d["learn_logits"].argmax(-1) != d["learn_labels"])[..., None]  # and mistakes are made with little confidence
    d["learn_logits"] = np.where(doubtful, 0.1 * d["learn_logits"], d["learn_logits"])
    assert not trial.calls(d)["haze"]["use"]


def test_error_bars_cover_new_patients_and_new_training_runs():
    """Crossed luck of patients and runs. A 90 % bar should contain the truth about 90 % of the time."""
    rng, hits, narrow, repeats, runs, people = np.random.default_rng(1), 0, 0, 400, 10, 80
    for _ in range(repeats):
        x = rng.normal(0, 1, (runs, 1)) + rng.normal(0, 3, (1, people)) + rng.normal(0, 3, (runs, people))
        weights = rng.multinomial(people, np.ones(people) / people, 200) / people
        low, high = trial.bar(x.mean(), weights @ x.mean(0), trial.leave_one_out(x.mean(1)), level=0.90)
        hits += low < 0 < high
        patients_only = (weights @ x.mean(0)).std(ddof=1) * 1.645
        narrow += abs(x.mean()) < patients_only
    assert 0.86 < hits / repeats < 0.97
    assert narrow / repeats < 0.85  # ignoring training luck gives bars that are too narrow


def test_a_rule_earns_the_change_where_it_says_use_and_nothing_elsewhere():
    d = world(True, n=500, seeds=3)
    m = trial.log_changes(d)
    boxes = {("a", "clean"): d, ("a", "noise"): d}
    use = {("a", "clean"): {"blur": True, "haze": False}, ("a", "noise"): {"blur": False, "haze": False}}
    never = {b: dict.fromkeys(v, False) for b, v in use.items()}
    r = trial.compare_rules(boxes, use, never, draws=100)
    assert r["difference"] == pytest.approx(m["blur"] / 2 / 2)
    assert trial.compare_rules(boxes, use, use, draws=50)["difference"] == 0


def test_noise_rival_knows_pixel_noise_and_the_training_version():
    assert trial.noise_rule("clean", ["speckle_noise", "jpeg"]) == {"speckle_noise": True, "jpeg": False}
    assert trial.noise_rule("noise", ["speckle_noise", "jpeg"]) == {"speckle_noise": False, "jpeg": False}
    assert not any(trial.noise_rule("clean", ["muscle", "mains_hum"]).values())


def test_six_tests_share_the_error():
    assert trial.TESTS == 6 and trial.LEVEL == pytest.approx(1 - 0.05 / 6)
