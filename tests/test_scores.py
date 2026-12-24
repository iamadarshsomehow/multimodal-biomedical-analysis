"""Scores agree with hand-worked examples and known formulas."""
import numpy as np
import pytest

from warnlight import scores


def test_augrc_hand_worked_example():
    # Most to least confident: right, wrong, right, right. Accepting 1, 2, 3, 4 of 4 lets through
    # 0, 1, 1, 1 mistakes out of 4 inputs. Area under those points, joined by straight lines:
    # 1/4 * (0/2 + (0 + .25)/2 + (.25 + .25)/2 + (.25 + .25)/2) = 0.15625
    confidence = np.array([0.9, 0.8, 0.7, 0.6])
    wrong = np.array([0, 1, 0, 0])
    assert scores.augrc(confidence, wrong) == pytest.approx(0.15625)


def test_augrc_matches_the_published_formula():
    rng = np.random.default_rng(0)
    wrong = rng.random(4000) < 0.2
    confidence = rng.normal(size=4000) - wrong
    acc = 1 - wrong.mean()
    expected = (1 - scores.auroc_f(confidence, wrong)) * acc * (1 - acc) + 0.5 * (1 - acc) ** 2
    assert scores.augrc(confidence, wrong) == pytest.approx(expected, rel=1e-9)


def test_perfect_random_and_tied_scores():
    wrong = np.array([1] * 200 + [0] * 800)
    assert scores.augrc(-wrong.astype(float), wrong) == pytest.approx(0.5 * 0.2**2)
    assert scores.augrc(np.zeros(1000), wrong) == pytest.approx(0.5 * 0.2)  # same as guessing
    assert scores.auroc_f(np.zeros(1000), wrong) == pytest.approx(0.5)


def test_weights_act_like_repeated_rows():
    rng = np.random.default_rng(1)
    c, wrong, w = rng.normal(size=50), rng.random(50) < 0.3, rng.integers(1, 5, 50)
    for f in (scores.augrc, scores.auroc_f, scores.aurc):
        assert f(c, wrong, w) == pytest.approx(f(np.repeat(c, w), np.repeat(wrong, w)))


def test_temperature_recovers_overconfidence_and_keeps_two_class_order():
    rng = np.random.default_rng(0)
    true = np.stack([np.zeros(20000), rng.normal(0, 2, 20000)], 1)
    y = (rng.random(20000) < scores.softmax(true)[:, 1]).astype(int)
    logits = true * 3  # three times too sure
    t = scores.fit_temperature(logits, y)
    assert t == pytest.approx(3, rel=0.05)
    before, after = scores.softmax(logits).max(1), scores.softmax(logits / t).max(1)
    assert scores.ece(after, logits.argmax(1) == y) < 0.02 < scores.ece(before, logits.argmax(1) == y)
    # ranks agree wherever rounding has not made the over-sure values equal
    order = np.argsort(np.abs(logits[:, 1]))
    assert (np.diff(before[order]) >= -1e-12).all() and (np.diff(after[order]) >= -1e-12).all()


def test_rank_is_the_share_of_clean_validation_inputs_that_are_no_better():
    clean = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(scores.rank(np.array([0, 1, 2.5, 9]), clean), [0, 0.25, 0.5, 1])


def test_quality_score_falls_in_both_directions_from_normal():
    clean = np.random.default_rng(0).normal(100, 10, (1000, 2))
    q = scores.QualityScore(clean)
    normal, dark, bright, very_bright = q(np.array([[100, 100], [60, 100], [140, 100], [180, 100]]))
    assert normal > dark and normal > bright > very_bright


def test_combined_score_is_low_if_either_part_is_low_and_breaks_ties_by_confidence():
    clean = np.linspace(0, 1, 101)
    confidence, quality = np.array([0.9, 0.1, 0.9, 0.8]), np.array([0.9, 0.9, -5, -5])
    c = scores.combine(confidence, quality, clean, clean)
    assert c[0] > c[1] > c[2] > c[3]


def test_alarm_limit_flags_the_requested_share_of_clean_inputs():
    clean = np.random.default_rng(0).random(1000)
    limit = scores.alarm_limit(clean, 0.10)
    assert np.mean(clean < limit) == pytest.approx(0.10, abs=0.002)
    r = scores.alarm_report(np.array([0.0, 0.0, 1, 1, 1]), np.array([1, 0, 1, 0, 0]), limit)
    assert r == {"mistakes_caught": 0.5, "false_alarms": pytest.approx(1 / 3), "flagged": 0.4}


def test_bootstrap_keeps_patients_whole():
    patient = np.repeat(np.arange(30), 4)
    for w in scores.bootstrap_weights(patient, 20, seed=0):
        assert all(len(set(w[patient == p])) == 1 for p in range(30))
        assert w.sum() == 120


def test_ties_are_broken_by_confidence_even_when_the_two_reference_sets_differ_in_size():
    clean_c, clean_q = np.linspace(0.5, 1, 1000), np.linspace(-1, 0, 7)
    c = np.linspace(0.5, 1, 200)
    worse = np.minimum(scores.rank(c, clean_c), scores.rank(np.full(200, -0.4), clean_q))
    s = scores.combine(c, np.full(200, -0.4), clean_c, clean_q)
    assert (np.diff(s) > 0).all()
    assert (np.argsort(s, kind="stable") == np.lexsort((c, worse))).all()


def test_gate_ignores_ordinary_quality_and_acts_on_unusual_quality():
    clean = np.linspace(0, 1, 1001)
    ordinary = scores.gate(np.array([0.3, 0.6]), np.array([0.9, 0.06]), clean, clean)
    assert ordinary[1] > ordinary[0]  # quality at the 6th percentile is still ordinary
    unusual = scores.gate(np.array([0.3, 0.6]), np.array([0.9, 0.005]), clean, clean)
    assert unusual[1] < unusual[0]


def test_mistakes_caught_when_every_score_flags_the_same_share():
    score, wrong = np.arange(10.0), np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 1], bool)
    assert scores.caught_at(score, wrong, 0.2) == pytest.approx(0.5)
    assert scores.caught_at(score, wrong, 0.1) == pytest.approx(0.25)
    assert scores.caught_at(np.zeros(10), wrong, 0.3) == pytest.approx(0.3)  # all tied: no better than chance
