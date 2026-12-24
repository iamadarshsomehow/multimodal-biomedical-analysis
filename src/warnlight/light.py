"""The warning light for one input at a time, as used in the demo app."""
import numpy as np

from . import scores

RULES = {"combined": scores.combine, "gated": scores.gate, "calibrated": lambda c, q, clean_c, clean_q: c}


def settings(valid_logits, valid_labels, valid_quality, quality_reference, recipe, share=0.10):
    """Everything the light needs, learned from clean inputs only, as plain numbers for a JSON file."""
    t = scores.fit_temperature(np.asarray(valid_logits, float), valid_labels)
    quality = scores.QualityScore(quality_reference)
    c, q, clean_q = scores.softmax(np.asarray(valid_logits, float) / t).max(-1), quality(valid_quality), quality(quality_reference)
    limit = scores.alarm_limit(RULES[recipe](c, q, c, clean_q), share)
    return {"recipe": recipe, "temperature": t, "limit": limit, "clean_confidence": np.sort(c).tolist(), "clean_quality": np.sort(clean_q).tolist(),
            "middle": quality.middle.tolist(), "below": quality.below.tolist(), "above": quality.above.tolist()}


def quality_score(s):
    """The quality score rebuilt from saved settings."""
    q = scores.QualityScore.__new__(scores.QualityScore)
    q.middle, q.below, q.above = (np.array(s[k]) for k in ("middle", "below", "above"))
    return q


def judge(logits, measures, s):
    p = scores.softmax(np.asarray(logits, float) / s["temperature"])
    c, q = np.array([p.max()]), quality_score(s)(np.asarray(measures, float)[None])
    clean_c, clean_q = np.array(s["clean_confidence"]), np.array(s["clean_quality"])
    score = float(RULES[s["recipe"]](c, q, clean_c, clean_q)[0])
    rank_c, rank_q = float(scores.rank(c, clean_c)[0]), float(scores.rank(q, clean_q)[0])
    on = bool(score < s["limit"])
    by_quality = s["recipe"] != "calibrated" and (rank_q / scores.GATE if s["recipe"] == "gated" else rank_q) < rank_c
    return {"answer": int(p.argmax()), "confidence": float(p.max()), "light_on": on, "reason": ("quality" if by_quality else "confidence") if on else None,
            "confidence_rank": rank_c, "quality_rank": rank_q}
