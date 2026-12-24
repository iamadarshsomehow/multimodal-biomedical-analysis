"""Round two: a small trial on one's own damaged inputs, and whether its advice holds on new patients.

Rules in docs/protocol_2.md. Only recipe B (the gate) is used. Error bars cover new patients and new training runs.
"""
import numpy as np
from scipy.stats import t as student

from . import scores
from .experiment import DRAWS, MARGIN, augrc_draws, mix_weights, verdict

TESTS = 6
LEVEL = 1 - 0.05 / TESTS
PIXEL_NOISE = ("gaussian_noise", "speckle_noise", "impulse_noise", "shot_noise")


def kinds(d):
    return list(dict.fromkeys(str(c).split(":")[0] for c in d["conditions"] if str(c) != "clean"))


def pairs(d, part="test", by="quality"):
    """Calibrated confidence, gated score and mistakes [condition, input] for every training run.
    by="familiarity" puts familiarity in the place of quality."""
    logits, measures, labels = (d["logits"], d["quality"], d["labels"]) if part == "test" else (d["learn_logits"], d["learn_quality"], d["learn_labels"])
    quality = scores.QualityScore(d["quality_reference"])
    q, qr = quality(measures), quality(d["quality_reference"])
    out = []
    for i in range(logits.shape[1]):
        valid = d["valid_logits"][i].astype(float)
        t = scores.fit_temperature(valid, d["valid_labels"])
        c, cv = scores.softmax(logits[:, i].astype(float) / t).max(-1), scores.softmax(valid / t).max(-1)
        second = (q, qr) if by == "quality" else (d["familiarity"][:, i].astype(float), d["valid_familiarity"][i].astype(float))
        out.append((c, scores.gate(c, second[0], cv, second[1]), logits[:, i].argmax(-1) != labels))
    return out


def mix(d, kind, n):
    """Rows and weights: clean and damaged half and half. kind is one damage type, several, or None for all.
    With no damaged condition at all, every input counts once."""
    names = [str(c) for c in d["conditions"]]
    wanted = (kind,) if isinstance(kind, str) else kind
    use = [j for j, c in enumerate(names) if wanted is None or c == "clean" or c.split(":")[0] in wanted]
    damaged = 0.5 if any(names[j] != "clean" for j in use) else 0.0
    return use, mix_weights([names[j] for j in use], n, damaged).ravel()


def augrcs(d, runs, kind, part="test"):
    """AUGRC of confidence and of the gated score, one row per training run."""
    use, w = mix(d, kind, len(d["labels"] if part == "test" else d["learn_labels"]))
    return np.array([[scores.augrc(s[use].ravel(), wrong[use].ravel(), w) for s in (c, g)] for c, g, wrong in runs])


def augrc_boot(d, runs, kind, counts):
    """The same for bootstrap draws of patients, averaged over the runs: [draw, confidence or gated]."""
    use, w = mix(d, kind, len(d["labels"]))
    group = np.tile(d["group"], len(use))
    return np.mean([np.stack([augrc_draws(s[use].ravel(), wrong[use].ravel(), w, group, counts) for s in (c, g)], 1) for c, g, wrong in runs], axis=0)


def patient_draws(d, draws, seed):
    n = len(np.unique(d["group"]))
    return np.random.default_rng(seed).multinomial(n, np.ones(n) / n, draws)


def leave_one_out(values):
    """Means over the runs with each run left out in turn."""
    values = np.asarray(values, float)
    return (values.sum(0) - values) / (len(values) - 1)


def run_variance(left_out):
    n = len(left_out)
    return (n - 1) / n * ((left_out - np.mean(left_out, axis=0)) ** 2).sum(0)


def bar(estimate, draws, left_out, level=LEVEL):
    """Estimate plus and minus t times the total error: patients (bootstrap) and training runs (leave one out)."""
    reach = student.ppf((1 + level) / 2, len(left_out) - 1) * np.sqrt(np.var(draws, ddof=1) + run_variance(left_out))
    return float(estimate - reach), float(estimate + reach)


def effect(d, kind=None, level=LEVEL, draws=DRAWS, seed=0, by="quality"):
    """Tests 1 to 5: AUGRC with the quality gate minus AUGRC of confidence, with the verdict of round one."""
    runs = pairs(d, by=by)
    a = augrcs(d, runs, kind)
    boot = augrc_boot(d, runs, kind, patient_draws(d, draws, seed))
    change, base = a[:, 1] - a[:, 0], a[:, 0].mean()
    low, high = bar(change.mean(), boot[:, 1] - boot[:, 0], leave_one_out(change), level)
    return {"difference": float(change.mean()), "low": low, "high": high, "confidence": float(base), "relative": float(change.mean() / base), "relative_low": low / base, "relative_high": high / base,
            "verdict": verdict(low, high, MARGIN * base), "by_run": change.tolist(), "runs": len(change), "groups": len(np.unique(d["group"]))}


def log_changes(d, part="test"):
    runs = pairs(d, part)
    return {k: float(np.log(np.divide(*augrcs(d, runs, k, part).mean(0)[::-1]))) for k in kinds(d)}


def overall(d, part="learn"):
    """The trial over all damage types together, as one log change."""
    return float(np.log(np.divide(*augrcs(d, pairs(d, part), None, part).mean(0)[::-1])))


def calls(d):
    """The trial's advice for every damage type, from damaged validation inputs only."""
    return {k: {"log_change": v, "use": v < 0} for k, v in log_changes(d, "learn").items()}


def noise_rule(version, names):
    """The rival without a trial: use the check for pixel noise, and only on networks that never saw noise."""
    return {k: version == "clean" and k in PIXEL_NOISE for k in names}


def box_table(d, draws=DRAWS, seed=0):
    """For every damage type: AUGRC of confidence and of the gate, per training run and per bootstrap draw."""
    runs, counts = pairs(d), patient_draws(d, draws, seed)
    return {k: (augrcs(d, runs, k), augrc_boot(d, runs, k, counts)) for k in kinds(d)}


def compare_rules(tables, a, b, level=LEVEL):
    """Test 6: average log change in AUGRC earned by rule a minus rule b. Below zero, rule a is better.

    tables is {(input, version): box_table}; a and b are {(input, version): {damage type: use or not}}. Types
    count equally within a box, and boxes count equally. Both versions of an input share patients and seeds."""
    total, spread, fewest = 0.0, 0.0, min(len(x) for t in tables.values() for x, _ in t.values())
    for name in dict.fromkeys(n for n, _ in tables):
        boot, left = 0.0, 0.0
        for key in [k for k in tables if k[0] == name]:
            for kind, (x, y) in tables[key].items():
                share = (int(a[key][kind]) - int(b[key][kind])) / len(tables[key]) / len(tables)
                out = leave_one_out(x)
                total += share * np.log(x[:, 1].mean() / x[:, 0].mean())
                boot = boot + share * np.log(y[:, 1] / y[:, 0])
                left = left + share * np.log(out[:, 1] / out[:, 0])
        spread += np.var(boot, ddof=1) + run_variance(left)
    reach = student.ppf((1 + level) / 2, fewest - 1) * np.sqrt(spread)
    return {"difference": float(total), "low": float(total - reach), "high": float(total + reach), "better": bool(total + reach < 0)}


def versions(learn, test=None):
    """The files written by scripts/predict_round2.py as one set of arrays for each version of the networks."""
    assert str(learn["conditions"][0]) == "clean"
    out = {}
    for i, version in enumerate(learn["versions"]):
        logits = learn["logits"][:, i].astype(np.float32) / 1000
        d = {"conditions": learn["conditions"], "learn_logits": logits, "learn_quality": learn["quality"], "learn_labels": learn["labels"], "quality_reference": learn["quality_reference"],
             "valid_logits": logits[0], "valid_labels": learn["labels"], "valid_quality": learn["quality"][0], "valid_familiarity": learn["near"][0, i]}
        if test is not None:
            d |= {"logits": test["logits"][:, i].astype(np.float32) / 1000, "familiarity": test["near"][:, i]} | {k: test[k] for k in test if k not in ("logits", "near", "conditions", "versions", "quality_reference")}
        out[str(version)] = d
    return out


def entry_check(boxes, noise):
    """Validation only. Is every version at least 10 points better than always giving the commonest answer, and
    does noise training at least halve the accuracy lost to the named noise?"""
    y = boxes["clean"]["valid_labels"]
    commonest = float(np.bincount(y).max() / len(y))
    names = [str(c) for c in boxes["clean"]["conditions"]]
    noisy = [j for j, c in enumerate(names) if c.split(":")[0] == noise]
    right = {v: (d["learn_logits"].argmax(-1) == y).mean((1, 2)) for v, d in boxes.items()}
    lost = {v: float(r[0] - r[noisy].mean()) for v, r in right.items()}
    return {"commonest": commonest, "accuracy": {v: float(r[0]) for v, r in right.items()}, "good_enough": {v: bool(r[0] >= commonest + 0.10) for v, r in right.items()},
            "noise": noise, "lost": lost, "noise_training_works": bool(lost["noise"] <= lost["clean"] / 2)}


def apply_rules(inputs, test_6):
    """Two locked rules: no verdict for a version that failed the entry check, and 6b counts only if 6a succeeds."""
    for box in inputs.values():
        for version, good in box["entry_check"]["good_enough"].items():
            for test in ("main", "real_noise"):
                if not good and test in box[version]:
                    box[version][test]["verdict"] = "no verdict: entry check failed"
    test_6["b"]["counts"] = test_6["a"]["better"]


def few_inputs(d, wanted=200, repeats=100, seed=0):
    """The trial with only some of the validation inputs, many times over: [repeat, damage type] log changes."""
    rng, runs, out = np.random.default_rng(seed), pairs(d, "learn"), []
    n = len(d["learn_labels"])
    for _ in range(repeats):
        pick = rng.choice(n, min(wanted, n), replace=False)
        small = d | {"learn_labels": d["learn_labels"][pick]}
        part = [(c[:, pick], g[:, pick], wrong[:, pick]) for c, g, wrong in runs]
        out.append([float(np.log(np.divide(*augrcs(small, part, k, "learn").mean(0)[::-1]))) for k in kinds(d)])
    return np.array(out)


def slip_through(d, share=0.20, by="quality"):
    """Mistakes left per 1,000 inputs of the mix when the least trusted share is checked again:
    with confidence alone, and with the gate."""
    runs, (use, w) = pairs(d, by=by), mix(d, None, len(d["labels"]))
    left = [[(1 - scores.caught_at(s.ravel(), wrong.ravel(), share, w)) * (w * wrong.ravel()).sum() for s in (c, g)] for c, g, wrong in runs]
    return dict(zip(("confidence", "gated"), (1000 * np.mean(left, axis=0)).tolist()))
