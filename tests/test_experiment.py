"""The main analysis reaches the right verdict in made-up worlds where the truth is known."""
import numpy as np
import pytest
from scipy.stats import t as student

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


@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_agreement_between_looking_damaged_and_losing_accuracy():
    cell = lambda acc, seen: {"accuracy": acc, "quality": {"flagged": seen}}
    good = {"levels": {"0": cell(0.9, 0.1)}, "kinds": {"a": {str(i): cell(0.9 - i / 10, i / 6) for i in range(1, 6)}}}
    bad = {"levels": {"0": cell(0.9, 0.1)}, "kinds": {"a": {str(i): cell(0.9 - i / 10, 1 - i / 6) for i in range(1, 6)}}}
    assert experiment.agreement(good)["rank_correlation"] == pytest.approx(1)
    assert experiment.agreement(bad)["rank_correlation"] == pytest.approx(-1)
    seen_but_harmless = {"levels": {"0": cell(0.9, 0.1)}, "kinds": {"a": {"1": cell(0.9, 1.0), "2": cell(0.5, 1.0)}}}
    assert experiment.agreement(seen_but_harmless)["harmless_but_flagged"] == pytest.approx(0.5)


def test_share_of_mistakes_made_with_high_confidence():
    logits = np.zeros((2, 1, 4, 2))
    logits[0, 0] = [[9, 0], [0, 9], [0.1, 0], [9, 0]]  # clean: second and third are wrong, one of them surely
    logits[1, 0] = [[0, 9], [0, 9], [0, 9], [0, 0.1]]  # damaged: all wrong, three of them surely
    d = {"conditions": np.array(["clean", "x:1"]), "logits": logits, "labels": np.array([0, 0, 1, 0])}
    r = experiment.sure_mistakes(d, [1.0])
    assert r == {"clean": pytest.approx(1 / 2), "damaged": pytest.approx(2 / 3)}


def test_changes_are_relative_to_confidence_alone():
    s = lambda v: {"augrc": v}
    r = {"scores": {"calibrated": s(0.02), "committee": s(0.018), "reference_confidence": s(0.03), "reference": s(0.024)}}
    c = experiment.changes(r)
    assert c["committee"] == pytest.approx(-0.10)
    assert c["quality_when_trained"] == pytest.approx(-0.20)


def test_one_damage_type_at_a_time():
    """In the made-up world the quality check should gain most where damage causes the mistakes."""
    d = world(True, n=600)
    r = experiment.one_kind_at_a_time(d)
    kinds = {str(c).split(":")[0] for c in d["conditions"]} - {"clean"}
    assert set(r) == kinds
    use = [i for i, c in enumerate(d["conditions"]) if str(c) == "clean" or str(c).startswith(sorted(kinds)[0] + ":")]
    small = d | {"conditions": np.array(d["conditions"])[use]} | {k: d[k][use] for k in ("logits", "quality", "familiarity") if k in d}
    small = {k: v for k, v in small.items() if not k.startswith("learn")}
    table = experiment.warning_scores(small, 0)
    w = experiment.mix_weights(list(small["conditions"]), len(d["labels"]), 0.5).ravel()
    want = {k: np.mean([scores.augrc(row["test"].ravel(), row["wrong"].ravel(), w) for row in table[k]]) for k in ("calibrated", "gated")}
    assert r[sorted(kinds)[0]]["gated"] == pytest.approx(want["gated"] / want["calibrated"] - 1)


def test_noise_and_other_damage_are_compared_with_error_bars():
    d = world(True, n=400)
    names = [str(c) for c in d["conditions"]]
    first = next(c.split(":")[0] for c in names if c != "clean")
    d = d | {"conditions": np.array([c.replace(first + ":", "gaussian_noise:") for c in names])}
    r = experiment.families(d, draws=200)
    assert set(r) == {"noise", "other"}
    one = experiment.one_kind_at_a_time(d)
    assert r["noise"]["gated"]["relative"] == pytest.approx(one["gaussian_noise"]["gated"])
    assert r["noise"]["gated"]["relative_low"] < r["noise"]["gated"]["relative"] < r["noise"]["gated"]["relative_high"]


ERROR_BARS = {
    "main result": lambda d: experiment.evaluate(d, draws=200)["main"]["gated"]["bootstrap"],
    "families": lambda d: list(experiment.families(d, draws=200)["noise"]["gated"].values()),
    "outside images": lambda d: experiment.evaluate_clean({k: v for k, v in d.items() if not k.startswith("learn")} | {k: d[k][:1] for k in ("conditions", "logits", "quality", "familiarity")}, draws=200)["gated - calibrated"]["bootstrap"],
}


@pytest.mark.parametrize("name", ERROR_BARS)
def test_more_pictures_of_the_same_patients_do_not_shrink_the_error_bars(name):
    """Showing every picture four times adds no patients, so the error bars must stay exactly as wide."""
    d = world(True) | {"conditions": ["clean", "gaussian_noise:1", "haze:1"]}
    rows = {"labels": 0, "group": 0, "logits": 2, "quality": 1, "familiarity": 2}
    repeated = d | {k: np.repeat(d[k], 4, axis) for k, axis in rows.items()}
    np.testing.assert_allclose(ERROR_BARS[name](repeated), ERROR_BARS[name](d), rtol=1e-6)


@pytest.mark.parametrize("recipe", ["combined", "gated"])
def test_error_bar_is_the_wider_of_two_and_corrected_for_eight_comparisons(recipe):
    """The rules in docs/protocol.md worked out slowly: leave out one patient at a time, then use a t distribution."""
    d = world(True, n=60) | {"group": np.arange(60) // 10}
    result = experiment.evaluate(d, draws=50)["main"][recipe]
    table, w = experiment.warning_scores(d, 0), experiment.mix_weights(d["conditions"], 60, 0.5).ravel()
    patient = np.tile(d["group"], 3)

    def change(use):
        one = lambda r: scores.augrc(r["test"].ravel()[use], r["wrong"].ravel()[use], w[use])
        return np.mean([one(a) - one(b) for a, b in zip(table[recipe], table["calibrated"])])

    without = np.array([change(patient != p) for p in range(6)])
    spread = np.sqrt(5 / 6 * ((without - without.mean()) ** 2).sum())
    reach = student.ppf(1 - 0.05 / 8 / 2, 5) * spread
    middle = change(patient >= 0)
    assert result["leave_one_out"] == pytest.approx([middle - reach, middle + reach])
    assert result["low"] == min(result["leave_one_out"][0], result["bootstrap"][0])
    assert result["high"] == max(result["leave_one_out"][1], result["bootstrap"][1])
