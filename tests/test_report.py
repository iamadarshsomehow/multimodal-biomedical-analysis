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
    assert "Research prototype. Not for clinical use." in html and "not a medical device" in html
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
    with pytest.raises(ValueError, match="Choose a decision"):
        report.review(case, doctor="Dr A", decision=None, interpretation="Clear lungs", when="2026-12-24 10:00")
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
    assert report.quality_notes([0, 5, 50, 120], quality, names) == []
    dark = report.quality_notes([0, 5, 50, 40], quality, names)
    assert len(dark) == 1 and "darker" in dark[0]
    both = report.quality_notes([-9, 5, 50, 60], quality, names)
    assert "blurrier" in both[0] and "darker" in both[1]  # worst first


def judged(confidence=0.99, rank=0.5, reasons=()):
    return {"confidence": confidence, "confidence_rank": rank, "light_on": bool(reasons), "reasons": list(reasons)}


def test_the_card_says_which_of_the_two_checks_warns():
    low = report.light_card(True, report.checks(judged(rank=0.03, reasons=["confidence"]), []), [])
    assert "Warning light ON" in low and "Confidence check: warns" in low and "Quality check: passed" in low
    assert "97 of 100" in low  # explains why a high percentage can still be low for this AI
    odd = report.light_card(True, report.checks(judged(reasons=["quality"]), ["It is darker."]), ["It is darker."])
    assert "Confidence check: passed" in odd and "Quality check: warns" in odd
    both = report.light_card(True, report.checks(judged(reasons=["confidence", "quality"]), ["It is darker."]), ["It is darker."])
    assert both.count("warns") == 2 and "Two separate checks" in both


def test_no_green_all_clear_next_to_a_quality_note():
    clear, odd = ([report.light_card(False, report.checks(judged(), notes), notes), report.to_html(report.Case("xray", "Case 7", "normal", 0.9, False, notes=notes))] for notes in ([], ["It is darker."]))
    assert all('class="card off"' in html for html in clear)
    assert not any('class="card off"' in html or "Nothing unusual" in html for html in odd)
    assert "a little unusual" in odd[0]


def test_heart_rate_is_hidden_when_the_signal_looks_unusual():
    text = str(report.heart_rate(np.arange(0, 3600, 360), False, ["More noise than usual."]))
    assert "not shown" in text and "60" not in text and "looks unusual" in text


def test_heart_rate_is_hidden_when_the_light_is_on():
    beats = np.arange(0, 30 * 360, 338)  # 64 beats per minute
    on, off = str(report.heart_rate(beats, True)), str(report.heart_rate(beats, False))
    assert "64" in off and "does not check" in off
    assert "64" not in on and str(len(beats)) not in on and "warning light is on" in on
    assert "not measurable" in str(report.heart_rate(beats[:1], False))


def test_report_holds_the_picture_and_the_reason(case):
    case.picture = report.image_uri(np.zeros((8, 8), np.uint8))
    case.light_on, case.checks = True, report.checks(judged(rank=0.03, reasons=["confidence"]), [])
    html = report.to_html(case)
    assert '<img src="data:image/png;base64,' in html and "Confidence check: warns" in html
    assert report.trace_uri(np.sin(np.arange(2000)), 360).startswith("data:image/png;base64,")


def test_stated_confidence_is_never_rounded_up_to_certainty():
    assert report.percent(0.9999) == "more than 99%" and report.percent(0.93) == "93%"
