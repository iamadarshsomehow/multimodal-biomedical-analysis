"""The main experiment: turn saved predictions into the results fixed in docs/protocol.md."""
from itertools import combinations

import numpy as np
from scipy.stats import t as student

from . import fusion, scores

DRAWS = 2000
RECIPES = ("combined", "gated")
COMPARISONS = 4 * len(RECIPES)  # two recipes on four inputs
MARGIN = 0.10  # a change smaller than this share of the confidence score's AUGRC is not useful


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


def verdict(low, high, margin):
    if -margin < low and high < margin:
        return "no useful difference"
    return "helps" if high < 0 else "harms" if low > 0 else "unclear"


def ledger(score, wrong, damaged, weight):
    """AUGRC split by who is compared with whom: a mistake and a right answer, each clean or damaged.

    Each part is the weight of pairs in which the mistake is trusted more. The parts plus half the squared
    error rate add up to AUGRC."""
    w = weight / weight.sum()
    out = {}
    for a, mistakes in (("clean", wrong & ~damaged), ("damaged", wrong & damaged)):
        for b, right in (("clean", ~wrong & ~damaged), ("damaged", ~wrong & damaged)):
            use = mistakes | right
            area = scores.auroc_f(score[use], wrong[use], w[use])
            out[f"{a} mistake, {b} right"] = 0.0 if np.isnan(area) else float(w[mistakes].sum() * w[right].sum() * (1 - area))
    return out


def warning_scores(d, seed):
    """All warning scores for test inputs and clean validation inputs.

    Returns {name: one entry per AI with test score [condition, input], validation score, mistakes and
    temperature}. The committee counts as one AI.
    """
    quality = scores.QualityScore(d["quality_reference"])
    q, qv, qr = quality(d["quality"]), quality(d["valid_quality"]), quality(d["quality_reference"])
    damaged = np.array([c != "clean" for c in d["conditions"]])[:, None]
    rng = np.random.default_rng(seed)
    out = {}

    def add(name, test, valid, wrong, t=1.0):
        out.setdefault(name, []).append({"test": test, "valid": valid, "wrong": wrong, "temperature": t})

    def recipes(logits, valid_logits, plain, prefix, others=()):
        wrong = logits.argmax(-1) != d["labels"]
        t = scores.fit_temperature(valid_logits, d["valid_labels"])
        c, cv = scores.softmax(logits / t).max(-1), scores.softmax(valid_logits / t).max(-1)
        add(plain, c, cv, wrong, t)
        for name, rule in (("combined", scores.combine), ("gated", scores.gate), *others):
            add(prefix + name, rule(c, q, cv, qr), rule(cv, qv, cv, qr), wrong, t)
        return c, cv, wrong, t

    for i in range(d["logits"].shape[1]):
        logits, valid_logits = d["logits"][:, i].astype(float), d["valid_logits"][i].astype(float)
        c, cv, wrong, t = recipes(logits, valid_logits, "calibrated", "", (("mean_rank", fusion.mean_rank), ("mean_z", fusion.mean_z)))
        add("confidence", scores.softmax(logits).max(-1), scores.softmax(valid_logits).max(-1), wrong)
        add("quality", q, qr, wrong)
        add("random", rng.random(q.shape), rng.random(qr.shape), wrong)
        add("damage_detector", c - 2 * damaged, cv, wrong)  # knows for certain which inputs were damaged
        if "familiarity" in d:
            f, fv = d["familiarity"][:, i].astype(float), d["valid_familiarity"][i].astype(float)
            add("familiarity", f, fv, wrong)
            add("familiarity_combined", scores.combine(c, f, cv, fv), scores.combine(cv, fv, cv, fv), wrong)
            add("familiarity_gated", scores.gate(c, f, cv, fv), scores.gate(cv, fv, cv, fv), wrong)
        if "learn_logits" in d:
            learn = d["learn_logits"][:, i].astype(float)
            missed = learn.argmax(-1) != d["learn_labels"]
            sure = scores.softmax(learn / t).max(-1)
            for name, parts, test_parts in (("reference", quality.parts(d["learn_quality"]), quality.parts(d["quality"])), ("reference_confidence", None, None)):
                add(name, fusion.reference(d["conditions"], sure, parts, missed, d["conditions"], c, test_parts), None, wrong)
    mean = lambda x, axis: np.log(scores.softmax(x.astype(float)).mean(axis) + 1e-12)
    recipes(mean(d["logits"], 1), mean(d["valid_logits"], 0), "committee", "committee_")
    return out


def _interval(values, level):
    return [float(v) for v in np.quantile(values, [(1 - level) / 2, (1 + level) / 2])]


def _wide_interval(estimate, draws, left_out, level):
    """The wider of two error bars: bootstrap percentiles, and leave-one-group-out with a t distribution.
    With only 22 patients the first alone is too narrow."""
    g = len(left_out)
    spread = np.sqrt((g - 1) / g * ((left_out - left_out.mean()) ** 2).sum())
    reach = student.ppf((1 + level) / 2, g - 1) * spread
    low, high = _interval(draws, level)
    return {"difference": float(estimate), "low": min(low, float(estimate - reach)), "high": max(high, float(estimate + reach)),
            "bootstrap": [low, high], "leave_one_out": [float(estimate - reach), float(estimate + reach)]}


def _balanced(wrong, labels, weight):
    return float(np.mean([1 - (weight * wrong)[..., labels == k].sum() / np.broadcast_to(weight, wrong.shape)[..., labels == k].sum() for k in np.unique(labels)]))


def evaluate(d, draws=DRAWS, seed=0):
    conditions, n = list(d["conditions"]), len(d["labels"])
    clean = conditions.index("clean")
    damaged = np.repeat(np.arange(len(conditions)) != clean, n)
    table = warning_scores(d, seed)
    group = np.tile(d["group"], len(conditions))
    ids = np.unique(d["group"])
    counts = np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws)
    counts = np.concatenate([counts, 1 - np.eye(len(ids))])  # the last rows leave out one group each
    weights = {m: mix_weights(conditions, n, m).ravel() for m in (0.0, 0.1, 0.5, 1.0)}
    w = weights[0.5]
    average = lambda f, rows: float(np.mean([f(r) for r in rows]))
    flat = lambda r, m=0.5: (r["test"].ravel(), r["wrong"].ravel(), weights[m])

    out = {"n_test": n, "n_groups": len(ids), "n_conditions": len(conditions) - 1, "n_valid": len(d["valid_labels"]), "n_quality_reference": len(d["quality_reference"]), "scores": {}, "levels": {}, "kinds": {}}
    boot = {}
    for name, rows in table.items():
        boot[name] = np.mean([augrc_draws(*flat(r), group, counts) for r in rows], axis=0)
        out["scores"][name] = {
            "augrc": average(lambda r: scores.augrc(*flat(r)), rows),
            "augrc_95": _interval(boot[name][:draws], 0.95),
            "augrc_by_ai": [scores.augrc(*flat(r)) for r in rows],
            **{f"{key}_{where}": average(lambda r: f(*flat(r, m)), rows)
               for where, m in (("clean", 0.0), ("10_damaged", 0.1), ("damaged", 1.0)) for key, f in (("augrc", scores.augrc), ("aurc", scores.aurc), ("auroc_mistakes", scores.auroc_f))},
            "aurc": average(lambda r: scores.aurc(*flat(r)), rows),
            "auroc_mistakes": average(lambda r: scores.auroc_f(*flat(r)), rows),
            "caught_when_flagging": {str(int(100 * share)): average(lambda r: scores.caught_at(r["test"].ravel(), r["wrong"].ravel(), share, w), rows) for share in (0.1, 0.2, 0.3)},
        }
        if rows[0]["valid"] is None:
            continue
        alarms = []
        for r in rows:
            limit = scores.alarm_limit(r["valid"], 0.10)
            report = {m: scores.alarm_report(r["test"].ravel(), r["wrong"].ravel(), limit, weights[m]) for m in weights}
            alarms.append({"mistakes_caught": report[0.5]["mistakes_caught"], "flagged": report[0.5]["flagged"], "flagged_clean": report[0.0]["flagged"],
                           "false_alarms_clean": report[0.0]["false_alarms"], "false_alarms_damaged": report[1.0]["false_alarms"], "valid_flagged": float(np.mean(r["valid"] < limit))})
        out["scores"][name]["alarm"] = {k: float(np.mean([a[k] for a in alarms])) for k in alarms[0]}

    def compare(a, b, level):
        change = boot[a] - boot[b]
        return _wide_interval(out["scores"][a]["augrc"] - out["scores"][b]["augrc"], change[:draws], change[draws:], level)

    base = out["scores"]["calibrated"]["augrc"]
    out["main"] = {}
    for recipe in RECIPES:
        m = compare(recipe, "calibrated", 1 - 0.05 / COMPARISONS)
        left_out = (boot[recipe] - boot["calibrated"])[draws:]
        by_ai = np.subtract(out["scores"][recipe]["augrc_by_ai"], out["scores"]["calibrated"]["augrc_by_ai"])
        out["main"][recipe] = m | {
            "relative": m["difference"] / base, "relative_low": m["low"] / base, "relative_high": m["high"] / base,
            "verdict": verdict(m["low"], m["high"], MARGIN * base), "by_ai": by_ai.tolist(),
            "sign_depends_on_one_group": bool((np.sign(left_out) != np.sign(m["difference"])).any()),
        }
    out["comparisons_95"] = {f"{a} - {b}": {k: v for k, v in compare(a, b, 0.95).items() if k in ("difference", "low", "high")} for b, a in combinations(table, 2)}
    out["ledger"] = {name: {k: float(np.mean([ledger(r["test"].ravel(), r["wrong"].ravel(), damaged, w)[k] for r in table[name]])) for k in ledger(*flat(table[name][0])[:2], damaged, w)} for name in ("calibrated", *RECIPES)}

    single, team = table["confidence"], table["committee"][0]
    right = lambda rows, m: average(lambda r: 1 - (r["wrong"].ravel() * weights[m]).sum(), rows)
    out["accuracy"] = {
        "clean": right(single, 0.0), "damaged": right(single, 1.0), "mix": right(single, 0.5), "clean_by_ai": [float(1 - r["wrong"][clean].mean()) for r in single],
        "committee_clean": right([team], 0.0), "committee_mix": right([team], 0.5), "committee_damaged": right([team], 1.0),
        "clean_by_class": [float(np.mean([1 - r["wrong"][clean][d["labels"] == k].mean() for r in single])) for k in np.unique(d["labels"])],
        **{f"{where}_balanced": average(lambda r: _balanced(r["wrong"], d["labels"], weights[m].reshape(r["wrong"].shape)), single) for where, m in (("clean", 0.0), ("damaged", 1.0))},
    }
    error = {m: 1 - out["accuracy"][m] for m in ("clean", "damaged")}
    out["accuracy"]["mistake_odds_ratio"] = (error["damaged"] / (1 - error["damaged"])) / max(error["clean"] / (1 - error["clean"]), 1e-9)
    out["temperature"] = [r["temperature"] for r in table["calibrated"]]
    out["calibration_error"] = {
        f"{name}_{where}": average(lambda r: scores.ece(r["test"].ravel(), ~r["wrong"].ravel(), weights[m]), table[name])
        for name in ("confidence", "calibrated", "committee") for where, m in (("clean", 0.0), ("damaged", 1.0))
    }

    show = [k for k in ("calibrated", "combined", "gated", "quality", "familiarity", "committee", "reference") if k in table]
    split = [c.split(":") for c in conditions]
    limits = {k: [scores.alarm_limit(r["valid"], 0.10) for r in table[k]] for k in show if table[k][0]["valid"] is not None}

    def cell(rows_in):
        pick = lambda r: (r["test"][rows_in].ravel(), r["wrong"][rows_in].ravel())
        return {"accuracy": average(lambda r: 1 - r["wrong"][rows_in].mean(), single), "calibration_error": average(lambda r: scores.ece(pick(r)[0], ~pick(r)[1]), table["calibrated"]), **{
            k: {"augrc": average(lambda r: scores.augrc(*pick(r)), table[k]), **({"flagged": float(np.mean([np.mean(r["test"][rows_in] < t) for r, t in zip(table[k], limits[k])]))} if k in limits else {})} for k in show}}

    out["levels"]["0"] = cell([clean])
    for level in sorted({s[1] for s in split if len(s) == 2}):
        out["levels"][level] = cell([i for i, s in enumerate(split) if s[-1] == level and len(s) == 2])
    for kind in dict.fromkeys(s[0] for s in split if len(s) == 2):
        out["kinds"][kind] = {s[1]: cell([i]) for i, s in enumerate(split) if s[0] == kind}
    return out


def evaluate_clean(d, draws=DRAWS, seed=0):
    """The same scores on undamaged inputs from another source. Reported without a verdict."""
    table = warning_scores(d, seed)
    ids = np.unique(d["group"])
    counts = np.concatenate([np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws), 1 - np.eye(len(ids))])
    flat = lambda r: (r["test"].ravel(), r["wrong"].ravel(), np.ones(r["test"].size))
    boot = {k: np.mean([augrc_draws(*flat(r), d["group"], counts) for r in rows], axis=0) for k, rows in table.items()}
    value = {k: float(np.mean([scores.augrc(*flat(r)) for r in rows])) for k, rows in table.items()}
    single = table["calibrated"]
    out = {
        "n": len(d["labels"]), "accuracy": float(np.mean([1 - r["wrong"].mean() for r in single])),
        "balanced": float(np.mean([_balanced(r["wrong"], d["labels"], np.ones_like(r["wrong"], float)) for r in single])),
        "scores": {k: {"augrc": value[k], "auroc_mistakes": float(np.mean([scores.auroc_f(*flat(r)) for r in rows]))} for k, rows in table.items()},
        "flagged": {k: float(np.mean([np.mean(r["test"] < scores.alarm_limit(r["valid"])) for r in table[k]])) for k in ("calibrated", "quality", *RECIPES)},
    }
    for k in RECIPES:
        change = boot[k] - boot["calibrated"]
        out[f"{k} - calibrated"] = _wide_interval(value[k] - value["calibrated"], change[:draws], change[draws:], 0.95)
    return out


def agreement(result, harmless=0.02, often=0.5):
    """Exploratory, added after the test set was opened: does damage that looks bad also hurt the AI?

    One point per damage type and level. rank_correlation compares the accuracy lost with the share flagged by
    quality alone. harmless_but_flagged is the share of points that lose less than 2 points of accuracy although
    quality flags more than half of the inputs; harmful_but_missed is the opposite, with at least 10 points lost."""
    from scipy.stats import spearmanr

    base = result["levels"]["0"]["accuracy"]
    cells = [c for k in result["kinds"].values() for c in k.values()]
    lost = np.array([base - c["accuracy"] for c in cells])
    seen = np.array([c["quality"]["flagged"] for c in cells])
    return {"rank_correlation": float(spearmanr(lost, seen).statistic), "harmless_but_flagged": float(np.mean((lost < harmless) & (seen > often))),
            "harmful_but_missed": float(np.mean((lost >= 0.10) & (seen <= often)))}


def sure_mistakes(d, temperatures, sure=0.9):
    """Exploratory, added after the test set was opened: share of mistakes made with a calibrated confidence of
    at least 90 %, on clean and on damaged inputs, over all AIs."""
    clean = np.array([str(c) == "clean" for c in d["conditions"]])
    out = {"clean": [0, 0], "damaged": [0, 0]}
    for i in range(len(clean)):
        for s, t in enumerate(temperatures):
            z = d["logits"][i, s]
            wrong = z.argmax(-1) != d["labels"]
            count = out["clean" if clean[i] else "damaged"]
            count[0] += int((scores.softmax(z[wrong] / t).max(-1) >= sure).sum())
            count[1] += int(wrong.sum())
    return {k: a / b for k, (a, b) in out.items()}


def changes(result):
    """Relative change in AUGRC of every score against calibrated confidence. quality_when_trained compares the
    trained reference with quality to the one without."""
    s = {k: v["augrc"] for k, v in result["scores"].items()}
    return {k: v / s["calibrated"] - 1 for k, v in s.items()} | {"quality_when_trained": s["reference"] / s["reference_confidence"] - 1}


FAMILIES = {"noise": ("gaussian_noise", "speckle_noise", "impulse_noise", "shot_noise"), "hum_or_converter": ("mains_hum", "coarse_adc")}


def _three_scores(d):
    """Calibrated confidence and both recipes for every AI in turn, with the mistakes."""
    quality = scores.QualityScore(d["quality_reference"])
    q, qr = quality(d["quality"]), quality(d["quality_reference"])
    for i in range(d["logits"].shape[1]):
        valid = d["valid_logits"][i].astype(float)
        t = scores.fit_temperature(valid, d["valid_labels"])
        c, cv = scores.softmax(d["logits"][:, i].astype(float) / t).max(-1), scores.softmax(valid / t).max(-1)
        yield {"calibrated": c, "combined": scores.combine(c, q, cv, qr), "gated": scores.gate(c, q, cv, qr)}, d["logits"][:, i].argmax(-1) != d["labels"]


def _with_clean(d, kinds):
    """Rows and weights of a mix of clean inputs and the given damage types, half and half."""
    names = [str(c) for c in d["conditions"]]
    use = [j for j, name in enumerate(names) if name == "clean" or name.split(":")[0] in kinds]
    return use, mix_weights([names[j] for j in use], len(d["labels"]), 0.5).ravel()


def _kinds(d):
    return list(dict.fromkeys(str(c).split(":")[0] for c in d["conditions"] if str(c) != "clean"))


def one_kind_at_a_time(d):
    """Exploratory, added after the test set was opened: the main comparison on clean inputs mixed with a single
    damage type. Relative change in AUGRC of both recipes for every type, averaged over the AIs."""
    total = {k: dict.fromkeys(("calibrated", *RECIPES), 0.0) for k in _kinds(d)}
    for table, wrong in _three_scores(d):
        for kind in total:
            use, w = _with_clean(d, (kind,))
            for name, s in table.items():
                total[kind][name] += scores.augrc(s[use].ravel(), wrong[use].ravel(), w)
    return {kind: {r: v[r] / v["calibrated"] - 1 for r in RECIPES} for kind, v in total.items()}


def families(d, draws=DRAWS, seed=0):
    """Exploratory, added after the test set was opened: the main comparison with one family of damage and with
    all the other types, with 95 % intervals."""
    ids = np.unique(d["group"])
    counts = np.concatenate([np.random.default_rng(seed).multinomial(len(ids), np.ones(len(ids)) / len(ids), draws), 1 - np.eye(len(ids))])
    family = next((f for f, kinds in FAMILIES.items() if set(kinds) & set(_kinds(d))), None)
    if family is None:
        return {}
    split = {family: FAMILIES[family], "other": [k for k in _kinds(d) if k not in FAMILIES[family]]}
    value = {f: {k: [] for k in ("calibrated", *RECIPES)} for f in split}
    boot = {f: {k: 0 for k in ("calibrated", *RECIPES)} for f in split}
    for table, wrong in _three_scores(d):
        for f, kinds in split.items():
            use, w = _with_clean(d, kinds)
            for name, s in table.items():
                value[f][name].append(scores.augrc(s[use].ravel(), wrong[use].ravel(), w))
                boot[f][name] = boot[f][name] + augrc_draws(s[use].ravel(), wrong[use].ravel(), w, np.tile(d["group"], len(use)), counts) / d["logits"].shape[1]
    out = {}
    for f in split:
        base = np.mean(value[f]["calibrated"])
        out[f] = {}
        for r in RECIPES:
            change = boot[f][r] - boot[f]["calibrated"]
            m = _wide_interval(np.mean(value[f][r]) - base, change[:draws], change[draws:], 0.95)
            out[f][r] = {"relative": m["difference"] / base, "relative_low": m["low"] / base, "relative_high": m["high"] / base}
    return out
