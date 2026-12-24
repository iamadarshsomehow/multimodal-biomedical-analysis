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


def test_both_reasons_for_the_light_are_named_separately():
    d = world(True)
    s = light.settings(d["valid_logits"][0], d["valid_labels"], d["valid_quality"], d["quality_reference"], "gated")
    sure, unsure, fine = np.array([9.0, 0.0]), np.array([0.01, 0.0]), np.median(d["quality_reference"], axis=0)
    assert light.judge(sure, fine, s)["reasons"] == []
    assert light.judge(unsure, fine, s)["reasons"] == ["confidence"]
    assert light.judge(sure, fine + 50, s)["reasons"] == ["quality"]
    assert light.judge(unsure, fine + 50, s)["reasons"] == ["confidence", "quality"]


@pytest.mark.parametrize("recipe", ["combined", "gated", "calibrated"])
def test_the_light_is_on_exactly_when_there_is_a_reason(recipe):
    d = world(True)
    s = light.settings(d["valid_logits"][1], d["valid_labels"], d["valid_quality"], d["quality_reference"], recipe)
    for c in range(3):
        for i in range(60):
            j = light.judge(d["logits"][c, 1, i], d["quality"][c, i], s)
            assert j["light_on"] == bool(j["reasons"])
            assert recipe != "calibrated" or "quality" not in j["reasons"]
