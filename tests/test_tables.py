"""Tables show the numbers of results.json, rounded, and nothing else."""
from warnlight import tables

R = {"xray": {"main": {"combined": {"relative": 0.123, "relative_low": -0.05, "relative_high": 0.3, "verdict": "unclear"}, "gated": {"relative": -0.2, "relative_low": -0.31, "relative_high": -0.111, "verdict": "helps"}}}}


def test_main_table():
    head, rows = tables.main(R)
    assert rows == [["X-ray", "A, lower rank", "+12", "-5 to +30", "unclear"], ["X-ray", "B, gate", "-20", "-31 to -11", "helps"]]


def test_latex_has_real_minus_signs_and_escaped_percent():
    tex = tables.latex(tables.main(R))
    assert r"$-$31 to $-$11" in tex and r"99.375 \% interval" in tex
    assert tex.count("X-ray") == 1  # the input name is not repeated
    assert "$-$ray" not in tex


def test_markdown():
    assert "| X-ray | B, gate | -20 | -31 to -11 | helps |" in tables.markdown(tables.main(R))
