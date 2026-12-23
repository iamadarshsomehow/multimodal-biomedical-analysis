"""The draft report hides the AI's answer when the light is on, and nothing is final without a doctor."""
import numpy as np
import pytest

from warnlight import report
from warnlight.scores import QualityScore


@pytest.fixture
def case():
    return report.Case(
        input_type="xray", label="Case 7", entered={"Age": "6", "Reason": "cough"},
        answer="pneumonia", confidence=0.93, light_on=False,
        notes=["Sharpness is within the usual range."], measurements=[("Lung area", "31", "% of the picture")],
    )


def test_answer_is_shown_as_a_suggestion_when_the_light_is_off(case):
    html = report.to_html(case)
    assert "pneumonia" in html and "93%" in html
    assert "suggests" in html and "gave no opinion" not in html


def test_answer_is_withheld_when_the_light_is_on(case):
    case.light_on = True
    html = report.to_html(case)
    assert "pneumonia" not in html and "93%" not in html
    assert "gave no opinion" in html
    assert "This is not a negative result" in html


@pytest.mark.parametrize("light_on", [True, False])
def test_warning_notice_and_draft_status_are_always_there(case, light_on):
    case.light_on = light_on
    html = report.to_html(case)
    assert "Research prototype" in html and "not a medical device" in html
    assert "DRAFT" in html and "Not reviewed by a doctor" in html


def test_typed_text_cannot_inject_code(case):
    case.entered["Reason"] = "<script>alert(1)</script>"
    case.label = '"><img src=x>'
    html = report.to_html(case)
    assert "<script>" not in html and "<img" not in html
    assert "&lt;script&gt;" in html


def test_only_a_named_doctor_with_a_decision_can_finish_a_report(case):
    with pytest.raises(ValueError):
        report.review(case, doctor="", decision="agree", interpretation="Clear lungs", when="2026-12-24 10:00")
    with pytest.raises(ValueError):
        report.review(case, doctor="Dr A", decision="maybe", interpretation="Clear lungs", when="2026-12-24 10:00")
    with pytest.raises(ValueError):
        report.review(case, doctor="Dr A", decision="disagree", interpretation="  ", when="2026-12-24 10:00")
    done = report.review(case, doctor="Dr A", decision="disagree", interpretation="Clear lungs", when="2026-12-24 10:00")
    html = report.to_html(done)
    assert "DRAFT" not in html and "Reviewed by Dr A" in html and "Clear lungs" in html
    assert "disagrees with the AI" in html
    assert case.reviewed is None  # the draft itself is unchanged


def test_a_doctor_cannot_agree_with_an_opinion_the_ai_did_not_give(case):
    case.light_on = True
    with pytest.raises(ValueError):
        report.review(case, doctor="Dr A", decision="agree", interpretation="x", when="2026-12-24 10:00")
    done = report.review(case, doctor="Dr A", decision="own reading", interpretation="Clear lungs", when="2026-12-24 10:00")
    assert "own reading" in report.to_html(done)


def test_quality_notes_name_the_real_fault_in_plain_words():
    clean = np.random.default_rng(0).normal([0, 5, 50, 120], [1, 1, 5, 10], (2000, 4))
    quality = QualityScore(clean)
    names = ("sharpness", "noise", "contrast", "brightness")
    assert report.quality_notes([0, 5, 50, 120], quality, names) == ["Quality looks like the clean examples the AI learned from."]
    dark = report.quality_notes([0, 5, 50, 40], quality, names)
    assert len(dark) == 1 and "darker" in dark[0]
    both = report.quality_notes([-9, 5, 50, 60], quality, names)
    assert "blurrier" in both[0] and "darker" in both[1]  # worst first
