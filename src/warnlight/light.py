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
    """The AI's answer, whether the light is on, and which of the two checks would turn it on alone."""
    p = scores.softmax(np.asarray(logits, float) / s["temperature"])
    c, q = np.array([p.max()]), quality_score(s)(np.asarray(measures, float)[None])
    clean_c, clean_q, rule = np.array(s["clean_confidence"]), np.array(s["clean_quality"]), RULES[s["recipe"]]
    alone = {"confidence": rule(c, np.array([np.inf]), clean_c, clean_q)}  # as if quality were perfect
    if s["recipe"] != "calibrated":
        alone["quality"] = rule(c, q, np.zeros_like(clean_c), clean_q)  # as if confidence were the best possible
    return {"answer": int(p.argmax()), "confidence": float(p.max()), "light_on": bool(rule(c, q, clean_c, clean_q)[0] < s["limit"]),
            "reasons": [k for k, score in alone.items() if score[0] < s["limit"]], "confidence_rank": float(scores.rank(c, clean_c)[0])}
