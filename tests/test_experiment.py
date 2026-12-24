"""The main analysis reaches the right verdict in made-up worlds where the truth is known."""
import numpy as np
import pytest

from warnlight import experiment, scores


def world(quality_helps, n=300, seeds=2, seed=0):
    """Two classes. Damage makes the AI wrong half the time without lowering its confidence.
    In one world the quality measure sees the damage; in the other it is pure noise."""
    rng = np.random.default_rng(seed)
    conditions = ["clean", "blur:1", "haze:1"]
    y = rng.integers(0, 2, n)

    def logits(labels, error_rate):
        margin = rng.gamma(4, 1, len(labels)) + 0.1
        wrong = rng.random(len(labels)) < error_rate
        side = np.where(wrong, 1 - labels, labels)
        return np.stack([np.where(side == 0, margin, 0), np.where(side == 1, margin, 0)], 1)

    yv = rng.integers(0, 2, n)
    seen = {"clean": 0, "blur:1": 6 * quality_helps, "haze:1": 12 * quality_helps}
    return {
        "conditions": conditions,
        "logits": np.stack([np.stack([logits(y, 0.05 if c == "clean" else 0.5) for _ in range(seeds)]) for c in conditions]),
        "quality": np.stack([rng.normal(seen[c], 1, (n, 2)) for c in conditions]),
        "labels": y, "group": np.arange(n) // 2,
        "valid_logits": np.stack([logits(yv, 0.05) for _ in range(seeds)]),
        "valid_labels": yv, "valid_quality": rng.normal(0, 1, (n, 2)), "quality_reference": rng.normal(0, 1, (2 * n, 2)),
        "familiarity": np.stack([[rng.normal(-seen[c], 1, n) for _ in range(seeds)] for c in conditions]),
        "valid_familiarity": rng.normal(0, 1, (seeds, n)),
        "learn_logits": np.stack([np.stack([logits(yv, 0.05 if c == "clean" else 0.5) for _ in range(seeds)]) for c in conditions]),
        "learn_quality": np.stack([rng.normal(seen[c], 1, (n, 2)) for c in conditions]), "learn_labels": yv,
    }


def test_fast_bootstrap_equals_reweighting_every_row():
    rng = np.random.default_rng(0)
    n = 400
    score, wrong = np.round(rng.normal(size=n), 1), rng.random(n) < 0.3  # rounding makes ties
    weight, group = rng.random(n), rng.integers(0, 12, n)
    draws = rng.multinomial(12, np.ones(12) / 12, 25)
    fast = experiment.augrc_draws(score, wrong, weight, group, draws)
    slow = [scores.augrc(score, wrong, weight * d[group]) for d in draws]
    np.testing.assert_allclose(fast, slow, rtol=1e-10)


def test_mix_gives_clean_inputs_the_requested_share():
    w = experiment.mix_weights(["clean", "a:1", "a:2", "b:1"], 10, damaged=0.5)
    assert w.shape == (4, 10)
    assert w[0].sum() == pytest.approx(0.5) and w.sum() == pytest.approx(1)
    assert np.allclose(w[1], w[3])


def test_verdict_helps_when_quality_sees_the_damage():
    r = experiment.evaluate(world(True), draws=300)
    for recipe in ("combined", "gated"):
        assert r["main"][recipe]["verdict"] == "helps" and r["main"][recipe]["high"] < 0


def test_verdict_does_not_claim_help_when_quality_is_noise():
    for s in range(5):
        main = experiment.evaluate(world(False, seed=s), draws=300)["main"]
        assert all(m["verdict"] != "helps" for m in main.values())


def test_verdict_words():
    words = [experiment.verdict(low, high, margin=0.5) for low, high in ((-2, -1), (1, 2), (-1, 1), (-0.4, 0.3), (-0.4, -0.1), (0.1, 0.2))]
    assert words == ["helps", "harms", "unclear", "no useful difference", "no useful difference", "no useful difference"]


def test_leaving_out_one_patient_equals_removing_their_rows():
    rng = np.random.default_rng(0)
    score, wrong, group = rng.normal(size=200), rng.random(200) < 0.3, rng.integers(0, 5, 200)
    fast = experiment.augrc_draws(score, wrong, np.ones(200), group, 1 - np.eye(5))
    slow = [scores.augrc(score[group != g], wrong[group != g]) for g in range(5)]
    np.testing.assert_allclose(fast, slow)


def test_pair_ledger_adds_up_to_augrc():
    rng = np.random.default_rng(0)
    score, wrong, damaged = np.round(rng.normal(size=500), 1), rng.random(500) < 0.3, rng.random(500) < 0.5
    w = rng.random(500)
    parts = experiment.ledger(score, wrong, damaged, w)
    error = (w * wrong).sum() / w.sum()
    assert sum(parts.values()) + error**2 / 2 == pytest.approx(scores.augrc(score, wrong, w))


def test_works_without_the_optional_parts():
    d = world(True)
    for k in [k for k in d if k.startswith(("learn", "fam", "valid_fam"))]:
        del d[k]
    assert "reference" not in experiment.evaluate(d, draws=20)["scores"]

def test_random_score_is_no_better_than_chance_and_alarm_flags_ten_percent():
    r = experiment.evaluate(world(True, n=2000), draws=50)
    error = 1 - r["accuracy"]["mix"]
    assert r["scores"]["random"]["augrc"] == pytest.approx(error / 2, rel=0.05)
    assert r["scores"]["combined"]["alarm"]["valid_flagged"] == pytest.approx(0.10, abs=0.01)
    assert r["scores"]["combined"]["alarm"]["mistakes_caught"] > 0.8


def test_results_repeat_exactly():
    assert experiment.evaluate(world(True), draws=50) == experiment.evaluate(world(True), draws=50)


def test_outside_images_are_judged_on_clean_inputs_only():
    d = world(True, n=400)
    r = experiment.evaluate_clean({k: v for k, v in d.items() if not k.startswith("learn")} | {k: d[k][:1] for k in ("conditions", "logits", "quality", "familiarity")})
    assert r["n"] == 400 and 0.9 < r["accuracy"] < 1
    assert r["scores"]["random"]["augrc"] == pytest.approx((1 - r["accuracy"]) / 2, rel=0.3)
    assert r["flagged"]["quality"] == pytest.approx(0.10, abs=0.04)
    assert r["gated - calibrated"]["low"] < r["gated - calibrated"]["high"]
