"""Other ways to join confidence and input quality, used to explain the main result.

reference() is not a fair competitor: it learns from damaged inputs, which the main recipe never sees.
It shows how much the quality measures could add at best with a simple model.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from .scores import rank


def mean_rank(confidence, quality, clean_confidence, clean_quality):
    """Average of the two ranks. Ties are broken by confidence, by less than the smallest rank step."""
    mean = (rank(confidence, clean_confidence) + rank(quality, clean_quality)) / 2
    return mean + 0.25 / (len(clean_confidence) * len(clean_quality)) * np.asarray(confidence)


def mean_z(confidence, quality, clean_confidence, clean_quality):
    """Average of the two values in standard deviations of clean validation inputs."""
    z = lambda x, clean: (np.asarray(x) - np.mean(clean)) / max(np.std(clean), 1e-9)
    return (z(confidence, clean_confidence) + z(quality, clean_quality)) / 2


def _columns(confidence, parts):
    c = np.clip(confidence, 1e-6, 1 - 1e-6)
    odds = np.log(c / (1 - c))[..., None]
    return odds if parts is None else np.concatenate([odds, np.log1p(parts)], axis=-1)


def reference(conditions, confidence, parts, wrong, test_conditions, test_confidence, test_parts):
    """Chance of a right answer from logistic regression on damaged validation inputs.

    Arrays are [condition, input] and parts [condition, input, column] or None to use confidence alone.
    Each damage kind is scored by a model that never saw that kind. Clean inputs carry half the weight,
    and are scored by the average over all models.
    """
    kind = np.array([c.split(":")[0] for c in conditions])
    test_kind = np.array([c.split(":")[0] for c in test_conditions])
    x, x_test = _columns(confidence, parts), _columns(test_confidence, test_parts)
    out, on_clean = np.zeros(x_test.shape[:2]), []
    kinds = [k for k in dict.fromkeys(kind) if k != "clean"]
    for left_out in kinds:
        use = kind != left_out
        hurt = use & (kind != "clean")
        weight = np.where(kind == "clean", 0.5, 0.5 / hurt.sum())[use]
        a, y = x[use].reshape(-1, x.shape[-1]), ~wrong[use].ravel()
        w = np.repeat(weight, x.shape[1])
        middle, spread = a.mean(0), a.std(0) + 1e-9
        if y.all() or not y.any():
            predict = lambda b: (b[:, 0] - middle[0]) / spread[0]  # nothing to learn: keep the order of confidence
        else:
            model = LogisticRegression(max_iter=1000).fit((a - middle) / spread, y, sample_weight=w * len(w) / w.sum())
            predict = lambda b: model.predict_proba((b - middle) / spread)[:, 1]
        for i in np.nonzero(test_kind == left_out)[0]:
            out[i] = predict(x_test[i])
        on_clean.append(predict(x_test[list(test_kind).index("clean")]))
    out[list(test_kind).index("clean")] = np.mean(on_clean, axis=0)
    return out
