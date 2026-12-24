"""The demo app runs from start to finish. Skipped where the trained models are missing, as on GitHub."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not (ROOT / "models/xray_0.pt").exists() or not (ROOT / "app/examples.npz").exists(), reason="needs the trained models and the examples")


def start(name="xray", level=0, page=None, number=0, kind=None):
    from streamlit.testing.v1 import AppTest
    from streamlit.util import calc_hash

    t = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
    t.session_state["choice"] = {"name": name, "number": number, "kind": kind, "level": level}
    if page:
        t._page_hash = calc_hash(page)  # AppTest can only switch between files, and our pages are functions
    return t.run()


def text(t):
    return " ".join(str(m.value) for m in t.markdown)


def report(t):
    return t.get("html")[0].proto.body


def sign(t, decision="own reading"):
    t.text_input(key="doctor").input("Dr A")
    t.text_area[0].input("My own words")
    t.radio[0].set_value(decision)
    return t.button[0].click().run()


CT = pytest.param("ct", marks=pytest.mark.skipif(not (ROOT / "app/examples_ct.npz").exists(), reason="CT examples are not in the repository"))


@pytest.mark.parametrize("name", ["xray", CT, "ultrasound", "ecg"])
def test_every_input_gives_an_answer_and_a_light(name):
    for level in (0, 5):
        t = start(name, level)
        assert not t.exception
        assert "The AI says" in text(t) and "Warning light" in text(t)


def test_heavy_noise_on_an_xray_turns_the_light_on():
    t = start("xray", 0)
    t.selectbox(key="w_kind_xray").select("gaussian_noise").run()
    t.slider(key="w_level_xray").set_value(5).run()
    assert not t.exception and "Warning light ON" in text(t)


def test_the_right_answer_is_hidden_until_asked():
    t = start()
    assert "Right answer" not in text(t)
    t.toggle[0].set_value(True).run()
    assert "Right answer" in text(t)


@pytest.mark.parametrize("page", ["fool", "doctor", "tools", "results"])
def test_banner_is_on_every_page(page):
    t = start(page=page)
    assert not t.exception
    assert "Research prototype. Not for clinical use." in t.markdown[1].value  # right after the style sheet


NOISE = {"xray": "gaussian_noise", "ct": "gaussian_noise", "ultrasound": "speckle_noise", "ecg": "muscle"}


@pytest.mark.parametrize("name", ["xray", CT, "ultrasound", "ecg"])
def test_every_report_has_a_picture_and_matches_the_light(name):
    seen = set()
    for number in range(4):
        for level in (0, 5):
            t = start(name, level, "doctor", number, NOISE[name])
            assert not t.exception
            page = report(t)
            on = "Warning light ON" in page
            seen.add(on)
            assert '<img src="data:image/png;base64,' in page and "Not for clinical use" in page
            assert ("gave no opinion" in page) == on == ("check: warns" in page) and ("The AI suggests" in page) != on
            if name == "ecg":
                hidden = on or "a little unusual" in page  # a quality note is enough to hide the heart rate
                assert ("beats per minute" in page) != hidden and ("not shown" in page) == hidden
    assert seen == {True, False}


def test_no_decision_is_preselected_and_none_means_no_report():
    t = start(page="doctor", number=1)
    assert t.radio[0].value is None
    sign(t, None)
    assert "Choose a decision" in t.error[0].value and "DRAFT" in report(t)


def test_an_approved_report_survives_a_rerun_and_the_download():
    t = start(page="doctor", number=1)
    sign(t)
    assert "Reviewed by Dr A" in report(t)
    assert "Reviewed by Dr A" in report(t.run())
    assert t.get("download_button")[0].proto.ignore_rerun


@pytest.mark.parametrize("change", ["number", "kind", "level", "input"])
def test_notes_and_decision_are_cleared_when_the_case_changes(change):
    t = start("xray", 1, "doctor", 1)
    sign(t)
    assert "Reviewed by Dr A" in report(t)
    if change == "number":
        t.selectbox(key="w_number_xray").select(2).run()
    elif change == "kind":
        t.selectbox(key="w_kind_xray").select("gaussian_blur").run()
    elif change == "level":
        t.slider(key="w_level_xray").set_value(2).run()
    else:
        t.segmented_control(key="w_name").set_value("ultrasound").run()
    assert not t.exception
    assert t.radio[0].value is None and t.text_area[0].value == "" and "DRAFT" in report(t)


def test_changing_the_age_after_approval_makes_it_a_draft_again():
    t = start(page="doctor", number=1)
    sign(t)
    t.number_input[0].set_value(9).run()
    assert "DRAFT" in report(t)


def test_age_goes_from_0_to_120():
    age = start(page="doctor").number_input[0]
    assert (age.min, age.max) == (0, 120)


@pytest.mark.parametrize("name", ["xray", CT])
def test_x_ray_dose_is_not_called_light(name):
    words = " ".join(start(name).selectbox(key=f"w_kind_{name}").options)
    assert "light (shot" not in words and "X-ray dose" in words


def test_ecg_says_how_its_damage_differs_from_the_paper():
    says = lambda t: "30-second clip" in " ".join(c.value for c in t.caption)
    assert says(start("ecg")) and not says(start("xray"))
