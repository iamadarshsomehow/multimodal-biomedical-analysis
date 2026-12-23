"""The main experiment: turn saved predictions into the results fixed in docs/protocol.md."""
import numpy as np

from . import scores

DRAWS = 2000
COMPARISONS = 4  # one main comparison per input


def mix_weights(conditions, n, damaged):
    """Row weights (condition, input): clean inputs share 1 - damaged, all damage settings share the rest."""
    clean = np.array([c == "clean" for c in conditions])
    w = np.where(clean, (1 - damaged) / clean.sum(), damaged / max((~clean).sum(), 1))
    return np.repeat(w[:, None] / n, n, axis=1)


def augrc_draws(score, wrong, weight, group, draws):
    """AUGRC for many bootstrap draws at once.

    draws[k, g] says how often group g appears in draw k. AUGRC is a sum over pairs of rows, so one
    group-by-group table holds all that is needed, and the result equals re-weighting every row.
    """
    ids, g = np.unique(group, return_inverse=True)
    order = np.argsort(-score, kind="stable")
    s, w, g = score[order], weight[order], g[order]
    block = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1  # equal scores are accepted together
    miss = np.nonzero(np.asarray(wrong)[order])[0]  # only mistakes add to the sum
    where, bad, owner = block[miss], w[miss], g[miss]
    by_group = np.argsort(g, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(g, minlength=len(ids)))]
    table = np.empty((len(ids), len(ids)))
    for h in range(len(ids)):
        rows = by_group[ends[h] : ends[h + 1]]
        total = np.r_[0, np.cumsum(w[rows])]
        before = total[np.searchsorted(block[rows], where, "left")]
        upto = total[np.searchsorted(block[rows], where, "right")]
        later = total[-1] - (before + upto) / 2  # weight of group h trusted less than each mistake
        table[:, h] = np.bincount(owner, bad * later, len(ids))
    size = np.bincount(g, w, len(ids))
    draws = np.asarray(draws, float)
    return ((draws @ table) * draws).sum(1) / (draws @ size) ** 2


def verdict(low, high):
    return "helps" if high < 0 else "harms" if low > 0 else "unclear"


def _interval(values, level):
    return [float(v) for v in np.quantile(values, [(1 - level) / 2, (1 + level) / 2])]


def warning_scores(d, seed):
    """All warning scores for test and clean validation inputs.

    Returns {name: list over AIs of (test score [condition, input], validation score, wrong, right-class
    confidence, temperature)}. The committee counts as one AI.
    """
    quality = scores.QualityScore(d["valid_quality"])
    qv = quality(d["valid_quality"])
    q = np.stack([quality(m) for m in d["quality"]])
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("confidence", "calibrated", "quality", "combined", "random", "committee", "committee_combined")}

    def add(name, test, valid, wrong, t=1.0):
        out[name].append({"test": test, "valid": valid, "wrong": wrong, "temperature": t})

    def calibrated_pair(logits, valid_logits, plain, combined):
        wrong = logits.argmax(-1) != d["labels"]
        t = scores.fit_temperature(valid_logits, d["valid_labels"])
        c, cv = scores.softmax(logits / t).max(-1), scores.softmax(valid_logits / t).max(-1)
        add(plain, c, cv, wrong, t)
        add(combined, scores.combine(c, q, cv, qv), scores.combine(cv, qv, cv, qv), wrong, t)
        return wrong

    for i in range(d["logits"].shape[1]):
        logits, valid_logits = d["logits"][:, i].astype(float), d["valid_logits"][i].astype(float)
        wrong = calibrated_pair(logits, valid_logits, "calibrated", "combined")
        add("confidence", scores.softmax(logits).max(-1), scores.softmax(valid_logits).max(-1), wrong)
        add("quality", q, qv, wrong)
        add("random", rng.random(q.shape), rng.random(qv.shape), wrong)
    mean = lambda x, axis: np.log(scores.softmax(x.astype(float)).mean(axis) + 1e-12)
    calibrated_pair(mean(d["logits"], 1), mean(d["valid_logits"], 0), "committee", "committee_combined")
    return out


def evaluate(d, draws=DRAWS, seed=0):
    conditions, n = list(d["conditions"]), len(d["labels"])
    clean = conditions.index("clean")
    table = warning_scores(d, seed)
    group = np.tile(d["group"], (len(conditions), 1))
    ids = np.unique(d["group"])
    counts = np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws)
    weights = {m: mix_weights(conditions, n, m) for m in (0.5, 0.1, 1.0)}
    w = weights[0.5]
    average = lambda f, rows: float(np.mean([f(r) for r in rows]))

    out = {"n_test": n, "n_groups": len(ids), "n_conditions": len(conditions) - 1, "n_valid": len(d["valid_labels"]), "scores": {}, "levels": {}, "kinds": {}}
    boot = {}
    for name, rows in table.items():
        flat = lambda r, v: (r["test"].ravel(), r["wrong"].ravel(), v.ravel())
        boot[name] = np.mean([augrc_draws(*flat(r, w), group.ravel(), counts) for r in rows], axis=0)
        alarms = []
        for r in rows:
            limit = scores.alarm_limit(r["valid"], 0.10)
            clean_only, hurt = scores.alarm_report(r["test"][clean], r["wrong"][clean], limit), scores.alarm_report(*flat({**r}, weights[1.0])[:2], limit, weights[1.0].ravel())
            both = scores.alarm_report(*flat(r, w)[:2], limit, w.ravel())
            alarms.append({"mistakes_caught": both["mistakes_caught"], "false_alarms_clean": clean_only["false_alarms"], "false_alarms_damaged": hurt["false_alarms"], "flagged": both["flagged"], "valid_flagged": float(np.mean(r["valid"] < limit))})
        out["scores"][name] = {
            "augrc": average(lambda r: scores.augrc(*flat(r, w)), rows),
            "augrc_95": _interval(boot[name], 0.95),
            "augrc_10_damaged": average(lambda r: scores.augrc(*flat(r, weights[0.1])), rows),
            "augrc_all_damaged": average(lambda r: scores.augrc(*flat(r, weights[1.0])), rows),
            "augrc_clean": average(lambda r: scores.augrc(r["test"][clean], r["wrong"][clean]), rows),
            "aurc": average(lambda r: scores.aurc(*flat(r, w)), rows),
            "auroc_mistakes": average(lambda r: scores.auroc_f(*flat(r, w)), rows),
            "alarm": {k: float(np.mean([a[k] for a in alarms])) for k in alarms[0]},
        }

    def compare(a, b, level):
        low, high = _interval(boot[a] - boot[b], level)
        return {"difference": out["scores"][a]["augrc"] - out["scores"][b]["augrc"], "low": low, "high": high}

    out["main"] = compare("combined", "calibrated", 1 - 0.05 / COMPARISONS)
    out["main"]["verdict"] = verdict(out["main"]["low"], out["main"]["high"])
    out["other_comparisons_95"] = {f"{a} - {b}": compare(a, b, 0.95) for a, b in (
        ("calibrated", "confidence"), ("quality", "calibrated"), ("committee", "calibrated"),
        ("committee_combined", "committee"), ("combined", "committee"))}

    single, team = table["confidence"], table["committee"][0]
    out["accuracy"] = {
        "clean": average(lambda r: 1 - r["wrong"][clean].mean(), single),
        "damaged": average(lambda r: 1 - (r["wrong"] * weights[1.0]).sum(), single),
        "mix": average(lambda r: 1 - (r["wrong"] * w).sum(), single),
        "committee_clean": float(1 - team["wrong"][clean].mean()),
        "committee_mix": float(1 - (team["wrong"] * w).sum()),
    }
    per_class = [np.mean([~r["wrong"][clean][d["labels"] == k] for r in single]) for k in np.unique(d["labels"])]
    out["accuracy"]["clean_by_class"] = [float(v) for v in per_class]
    out["accuracy"]["clean_balanced"] = float(np.mean(per_class))
    out["temperature"] = [r["temperature"] for r in table["calibrated"]]
    hurt = weights[1.0]
    out["calibration_error"] = {
        f"{name}_{where}": average(lambda r: scores.ece(r["test"].ravel(), ~r["wrong"].ravel(), v.ravel()), table[name])
        for name in ("confidence", "calibrated", "committee") for where, v in (("clean", mix_weights(conditions, n, 0.0)), ("damaged", hurt))
    }

    show = ("calibrated", "combined", "quality", "committee", "committee_combined")
    split = [c.split(":") for c in conditions]
    limits = {k: [scores.alarm_limit(r["valid"], 0.10) for r in table[k]] for k in show}

    def cell(rows_in):
        pick = lambda r: (r["test"][rows_in].ravel(), r["wrong"][rows_in].ravel())
        return {"accuracy": average(lambda r: 1 - r["wrong"][rows_in].mean(), single), **{
            k: {"augrc": average(lambda r: scores.augrc(*pick(r)), table[k]),
                "flagged": float(np.mean([np.mean(r["test"][rows_in] < t) for r, t in zip(table[k], limits[k])]))} for k in show}}

    for level in sorted({s[1] for s in split if len(s) == 2}):
        out["levels"][level] = cell([i for i, s in enumerate(split) if s[-1] == level and len(s) == 2])
    for kind in sorted({s[0] for s in split if len(s) == 2}):
        out["kinds"][kind] = {s[1]: cell([i]) for i, s in enumerate(split) if s[0] == kind}
    out["levels"]["0"] = cell([clean])
    return out
