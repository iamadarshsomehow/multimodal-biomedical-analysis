"""The light in the app makes exactly the decisions that the study measured."""
import json

import numpy as np
import pytest

from tests.test_experiment import world
from warnlight import experiment, light, scores


@pytest.mark.parametrize("recipe", ["combined", "gated", "calibrated"])
def test_same_decisions_as_the_study(recipe):
    d = world(True)
    row = experiment.warning_scores(d, 0)[recipe][1]
    limit = scores.alarm_limit(row["valid"], 0.10)
    settings = light.settings(d["valid_logits"][1], d["valid_labels"], d["valid_quality"], d["quality_reference"], recipe)
    settings = json.loads(json.dumps(settings))  # as read back from a file
    for c in range(3):
        for i in range(0, 60):
            j = light.judge(d["logits"][c, 1, i], d["quality"][c, i], settings)
            assert j["light_on"] == bool(row["test"][c, i] < limit)
            assert j["answer"] == d["logits"][c, 1, i].argmax()
            assert 0.5 <= j["confidence"] <= 1


def test_reason_tells_whether_quality_or_confidence_turned_the_light_on():
    d = world(True)
    s = light.settings(d["valid_logits"][0], d["valid_labels"], d["valid_quality"], d["quality_reference"], "gated")
    sure, unsure, fine = np.array([9.0, 0.0]), np.array([0.01, 0.0]), np.median(d["quality_reference"], axis=0)
    assert light.judge(sure, fine, s)["reason"] is None
    assert light.judge(unsure, fine, s)["reason"] == "confidence"
    assert light.judge(sure, fine + 50, s)["reason"] == "quality"
