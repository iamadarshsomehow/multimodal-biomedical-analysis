"""Warning scores and how they are judged. In every score, higher means "more trustworthy"."""
import numpy as np
from scipy.optimize import minimize_scalar


def softmax(logits):
    z = logits - logits.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(logits, y):
    """One number that divides the logits so that stated confidence matches real accuracy."""
    rows = np.arange(len(y))

    def loss(log_t):
        z = logits / np.exp(log_t)
        z = z - z.max(1, keepdims=True)
        return -(z[rows, y] - np.log(np.exp(z).sum(1))).mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 4), method="bounded", options={"xatol": 1e-6}).x))


def ece(confidence, right, weight=None, bins=15):
    """Expected calibration error: average gap between stated confidence and real accuracy."""
    w = np.ones(len(confidence)) if weight is None else np.asarray(weight, float)
    b = np.minimum((np.asarray(confidence) * bins).astype(int), bins - 1)
    gap = np.bincount(b, w * confidence, bins) - np.bincount(b, w * np.asarray(right, float), bins)
    return float(np.abs(gap).sum() / w.sum())


def _accept_curve(score, wrong, weight):
    """Share accepted and share of all inputs that are accepted mistakes, from most trusted down.

    Inputs with equal scores are accepted together."""
    score, wrong = np.asarray(score, float), np.asarray(wrong, float)
    w = np.ones(len(score)) if weight is None else np.asarray(weight, float)
    if (w == 0).any():
        score, wrong, w = score[w > 0], wrong[w > 0], w[w > 0]
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.r_[s[1:] != s[:-1], True]
    accepted = np.cumsum(w[order])[last] / w.sum()
    missed = np.cumsum((w * wrong)[order])[last] / w.sum()
    return np.r_[0, accepted], np.r_[0, missed]


def augrc(score, wrong, weight=None):
    """Area under the generalised risk-coverage curve (Traub et al. 2024): the average risk of a
    missed mistake over all alarm limits. Lower is better."""
    return float(np.trapezoid(*_accept_curve(score, wrong, weight)[::-1]))


def aurc(score, wrong, weight=None):
    """Area under the risk-coverage curve (step form): error rate among accepted inputs, averaged."""
    accepted, missed = _accept_curve(score, wrong, weight)
    return float(np.sum(np.diff(accepted) * missed[1:] / accepted[1:]))


def auroc_f(score, wrong, weight=None):
    """Chance that a right answer gets a higher score than a wrong one. nan if all right or all wrong."""
    accepted, missed = _accept_curve(score, wrong, weight)
    kept = accepted - missed
    if missed[-1] <= 0 or kept[-1] <= 1e-15:
        return float("nan")
    return float(np.trapezoid(kept / kept[-1], missed / missed[-1]))


def rank(values, clean):
    """Share of clean validation values that are less than or equal to each value."""
    return np.searchsorted(np.sort(clean), values, side="right") / len(clean)


class QualityScore:
    """How normal the input looks, learned from clean validation inputs only.

    Each measure is turned into a distance from the clean median, in units of the clean spread on
    that side. The score is minus the largest distance, so one bad measure is enough to lower it.
    """

    def __init__(self, clean):
        self.middle = np.median(clean, axis=0)
        low, high = np.percentile(clean, [5, 95], axis=0)
        self.below = np.maximum(self.middle - low, 1e-6)
        self.above = np.maximum(high - self.middle, 1e-6)

    def parts(self, measures):
        """Distances below and above the middle as separate columns, none negative."""
        d = np.asarray(measures, float) - self.middle
        return np.concatenate([np.maximum(-d / self.below, 0), np.maximum(d / self.above, 0)], axis=-1)

    def __call__(self, measures):
        return -self.parts(measures).max(axis=-1)


def combine(confidence, quality, clean_confidence, clean_quality):
    """The worse of the two ranks. Ties are broken by confidence, by less than the smallest rank step."""
    worse = np.minimum(rank(confidence, clean_confidence), rank(quality, clean_quality))
    return worse + 0.5 / (len(clean_confidence) * len(clean_quality)) * np.asarray(confidence)


GATE = 0.05


def gate(confidence, quality, clean_confidence, clean_quality):
    """Confidence rank, lowered only when quality is among the worst 5 % of clean inputs."""
    worse = np.minimum(rank(confidence, clean_confidence), rank(quality, clean_quality) / GATE)
    return worse + 0.5 / (len(clean_confidence) * len(clean_quality)) * np.asarray(confidence)


def caught_at(score, wrong, share, weight=None):
    """Share of all mistakes caught when exactly the given share of inputs is flagged, lowest scores first."""
    accepted, missed = _accept_curve(score, wrong, weight)
    return float(1 - np.interp(1 - share, accepted, missed) / missed[-1]) if missed[-1] > 0 else float("nan")


def alarm_limit(clean_score, share=0.10):
    """Limit below which the light comes on: flags the given share of clean validation inputs."""
    return float(np.quantile(clean_score, share))


def alarm_report(score, wrong, limit, weight=None):
    wrong = np.asarray(wrong, bool)
    w = np.ones(len(wrong)) if weight is None else np.asarray(weight, float)
    on = np.asarray(score) < limit
    share = lambda group: float((w * (on & group)).sum() / (w * group).sum()) if (w * group).sum() > 0 else float("nan")
    return {"mistakes_caught": share(wrong), "false_alarms": share(~wrong), "flagged": share(np.ones_like(wrong))}


def bootstrap_weights(group, repeats, seed):
    """Yield row weights from drawing whole groups (patients or images) with replacement."""
    ids, where = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[where]
