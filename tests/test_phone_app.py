"""The phone page is complete in itself, shows only what may be shared, and still says something where scripts are blocked."""
import json
import re

import pytest
from conftest import REPO

PAGE = (REPO / "app/warning-light-demo.html").read_text(encoding="utf-8")
DATA = json.loads(re.search(r'id="data">(.*?)</script>', PAGE, re.S)[1])
SHELL = PAGE.replace(re.search(r'id="data">(.*?)</script>', PAGE, re.S)[1], "")


def test_it_needs_nothing_from_the_internet_and_fits_in_a_message():
    assert set(re.findall(r"https?://[^\"' )<]+", PAGE)) == {"http://www.w3.org/2000/svg"}  # a name, not an address
    assert not re.search(r"fetch\(|XMLHttpRequest|sendBeacon|localStorage", SHELL)
    assert len(PAGE) < 16e6


def test_it_holds_no_ct_picture_and_says_why():
    assert {k for k in DATA if isinstance(DATA[k], dict)} == {"xray", "ultrasound", "ecg"}
    assert "do not pass on CT images" in SHELL


def test_findings_can_be_read_where_scripts_are_blocked():
    for name in ("findings", "circuit"):
        assert "hidden" not in re.search(rf'<section id="{name}"([^>]*)>', SHELL)[1]
    assert "<noscript>" in SHELL and "{{" not in SHELL and "Not for clinical use" in SHELL


@pytest.mark.parametrize("name,examples,kinds", [("xray", 8, 13), ("ultrasound", 8, 7), ("ecg", 6, 6)])
def test_every_choice_has_an_answer_and_reasons_that_fit_the_light(name, examples, kinds):
    d = DATA[name]
    assert set(d["cases"]) == {f"{i}||0" for i in range(examples)} | {f"{i}|{k}|{v}" for i in range(examples) for k in d["kinds"] for v in range(1, 6)}
    assert len(d["truth"]) == examples and len(d["kinds"]) == kinds
    for c in d["cases"].values():
        warns = any(": warns." in DATA["words"][i] for i in c["s"])
        assert warns == bool(c["on"])
