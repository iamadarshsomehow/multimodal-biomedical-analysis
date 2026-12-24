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
    t = trial.box_table(d, draws=100)
    boxes = {("a", "clean"): t, ("a", "noise"): t}
    use = {("a", "clean"): {"blur": True, "haze": False}, ("a", "noise"): {"blur": False, "haze": False}}
    never = {b: dict.fromkeys(v, False) for b, v in use.items()}
    r = trial.compare_rules(boxes, use, never)
    assert r["difference"] == pytest.approx(m["blur"] / 2 / 2)
    assert trial.compare_rules(boxes, use, use)["difference"] == 0


def test_noise_rival_knows_pixel_noise_and_the_training_version():
    assert trial.noise_rule("clean", ["speckle_noise", "jpeg"]) == {"speckle_noise": True, "jpeg": False}
    assert trial.noise_rule("noise", ["speckle_noise", "jpeg"]) == {"speckle_noise": False, "jpeg": False}
    assert not any(trial.noise_rule("clean", ["muscle", "mains_hum"]).values())


def test_six_tests_share_the_error():
    assert trial.TESTS == 6 and trial.LEVEL == pytest.approx(1 - 0.05 / 6)


def test_error_bar_of_the_advice_is_honest_when_the_rule_earns_nothing():
    """Boxes where the check changes nothing on average: a 99 % bar should rarely exclude zero."""
    rng, wrong = np.random.default_rng(3), 0
    for _ in range(300):
        tables, use = {}, {}
        for name in "abcd":
            patients = {k: rng.normal(0, 0.05) for k in ("x", "y")}
            for version in ("clean", "noise"):
                t = {}
                for k in ("x", "y"):
                    runs = np.exp(np.c_[np.zeros(10), patients[k] + rng.normal(0, 0.1, 10)])
                    t[k] = (runs, np.exp(np.c_[np.zeros(300), rng.normal(0, 0.05, 300)]))
                tables[name, version], use[name, version] = t, {"x": True, "y": True}
        never = {b: {"x": False, "y": False} for b in use}
        r = trial.compare_rules(tables, use, never)
        wrong += not r["low"] < 0 < r["high"]
    assert wrong <= 9


def test_versions_and_entry_check_use_the_right_part_of_the_files():
    rng = np.random.default_rng(0)
    y = np.array([0] * 60 + [1] * 40)
    right = np.where(y[:, None] == np.arange(2), 2000, 0)
    logits = np.stack([np.stack([np.stack([right] * 3), np.stack([right] * 3)])] * 3).astype(np.int16)  # condition, version, run, input, class
    logits[1, 0, :, :40] = logits[1, 0, :, :40, ::-1]  # noise ruins 40 of 100 answers of the clean version
    logits[1, 1, :, :10] = logits[1, 1, :, :10, ::-1]  # and 10 of the noise version
    learn = {"conditions": np.array(["clean", "muscle:1", "hum:1"]), "versions": np.array(["clean", "noise"]), "logits": logits, "quality": rng.normal(size=(3, 100, 2)),
             "labels": y, "quality_reference": rng.normal(size=(50, 2)), "near": np.zeros((3, 2, 3, 100))}
    e = trial.entry_check(trial.versions(learn), "muscle")
    assert e["commonest"] == 0.6 and e["accuracy"] == {"clean": 1.0, "noise": 1.0} and all(e["good_enough"].values())
    assert e["lost"] == pytest.approx({"clean": 0.4, "noise": 0.1}) and e["noise_training_works"]
    logits[0, :, :, 50:] = logits[0, :, :, 50:, ::-1]
    assert not any(trial.entry_check(trial.versions(learn), "muscle")["good_enough"].values())
    test = learn | {"labels": 1 - y, "group": np.arange(100)}
    d = trial.versions(learn, test)["noise"]
    assert (d["labels"] == 1 - y).all() and (d["learn_labels"] == y).all() and d["logits"].shape == (3, 3, 100, 2)


def test_a_group_of_types_and_familiarity_in_place_of_quality():
    d = world(True, n=400, seeds=2)
    both, all_types = trial.effect(d, ("blur", "haze"), draws=50), trial.effect(d, draws=50)
    assert both == all_types and trial.effect(d, "haze", draws=50) != both
    same = d | {"familiarity": np.repeat(trial.scores.QualityScore(d["quality_reference"])(d["quality"])[:, None], 2, axis=1),
                "valid_familiarity": np.repeat(trial.scores.QualityScore(d["quality_reference"])(d["quality_reference"])[None], 2, axis=0)}
    assert trial.effect(same, draws=50, by="familiarity")["difference"] == pytest.approx(all_types["difference"])


def test_few_inputs_scatter_around_the_full_trial():
    d = world(True, n=1000, seeds=2)
    full = np.array(list(trial.log_changes(d, "learn").values()))
    few = trial.few_inputs(d, 200, 60)
    assert few.shape == (60, 2) and np.allclose(few.mean(0), full, atol=0.05) and few.std(0).max() < 0.3
    assert np.allclose(trial.few_inputs(d, 1000, 2), full)


def test_mistakes_that_slip_through_are_counted_per_thousand():
    d = world(True, n=1000, seeds=2)
    left = trial.slip_through(d)
    mistakes = 1000 * np.mean([(trial.mix(d, None, 1000)[1] * w.ravel()).sum() for _, _, w in trial.pairs(d)])
    assert 0 < left["gated"] < left["confidence"] < mistakes  # about 275 mistakes, a fifth of the inputs checked
    assert left["confidence"] == pytest.approx(0.8 * mistakes, rel=0.2)  # confidence says nothing in this world


def test_locked_rules_decide_which_verdicts_count():
    box = lambda: {"main": {"verdict": "helps"}}
    inputs = {"ecg": {"clean": box() | {"real_noise": {"verdict": "harms"}}, "noise": box(), "entry_check": {"good_enough": {"clean": False, "noise": True}}}}
    six = {"a": {"better": False}, "b": {"better": True}}
    trial.apply_rules(inputs, six)
    assert inputs["ecg"]["clean"]["main"]["verdict"] == "no verdict: entry check failed"
    assert inputs["ecg"]["clean"]["real_noise"]["verdict"] == "no verdict: entry check failed"
    assert inputs["ecg"]["noise"]["main"]["verdict"] == "helps"
    assert six["b"]["counts"] is False  # 6b is read only if 6a succeeds
    six = {"a": {"better": True}, "b": {"better": True}}
    trial.apply_rules(inputs, six)
    assert six["b"]["counts"] is True
