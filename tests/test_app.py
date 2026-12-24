"""The demo app runs from start to finish. Skipped where the trained models are missing, as on GitHub."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(not (ROOT / "models/xray_0.pt").exists() or not (ROOT / "app/examples.npz").exists(), reason="needs the trained models and the examples")


def start(name="xray", level=0, page=None):
    from streamlit.testing.v1 import AppTest

    t = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
    t.session_state["choice"] = {"name": name, "number": 0, "kind": None, "level": level}
    return t.run()


def text(t):
    return " ".join(str(m.value) for m in t.markdown)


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
