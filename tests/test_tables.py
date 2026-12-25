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


def test_long_headings_wrap_and_groups_share_one_heading():
    table = (["Score", "X-ray|10 %", "X-ray|20 %", "CT|10 %", "Mistakes\ncaught (%)"], [["a", "1", "2", "3", "4"]])
    tex = tables.latex(table)
    assert r"\multicolumn{2}{c}{\textbf{X-ray}} & \multicolumn{1}{c}{\textbf{CT}}" in tex
    assert r"\cmidrule(lr){2-3}" in tex and r"\cmidrule(lr){4-4}" in tex
    assert tex.count("X-ray") == 1 and r"\textbf{Mistakes}\\\textbf{caught (\%)}" in tex
    assert tables.markdown(table).startswith("| Score | X-ray, 10 % | X-ray, 20 % | CT, 10 % | Mistakes caught (%) |")


def test_settings_table_shows_the_settings_of_the_code():
    head, rows = tables.settings()
    by_name = {row[0]: row[2:] for row in rows}
    assert head[2:] == ["X-ray", "CT", "Ultrasound"]
    assert by_name["Gaussian noise"] == ["0.04, 0.05, 0.06, 0.07, 0.08", "0.04, 0.08, 0.12, 0.16, 0.2", "not used"]
    assert by_name["Motion blur"] == ["not used", "not used", "5/5, 9/7, 9/10, 13/10, 17/12"]
    assert len(rows) == 14


def test_round_two_gives_a_verdict_only_to_the_planned_tests():
    change = {"relative": 0.14, "relative_low": 0.06, "relative_high": 0.22, "confidence": 0.026, "verdict": "harms"}
    box = {"accuracy": {"clean": 0.93, "damaged": 0.8}, "main": change, "groups": {"all other damage": change}, "kinds": {"jpeg": {"trial": 0.0, "measured": -0.6931471805599453}}}
    two = {"inputs": {n: {"clean": box, "noise": box} for n in tables.INPUTS}}
    last = {(row[0], row[1]): row[-1] for row in tables.round2(two)[1]}
    assert last["X-ray", "clean"] == "1: harms" and last["CT", "with noise"] == "4: harms"
    assert last["Ultrasound", "clean"] == last["ECG", "with noise"] == "not a test"
    assert tables.round2_groups(two)[1][0] == ["X-ray", "clean", "not used", "not used", "not used", "+14 (+6 to +22)"]
    assert tables.round2_kinds(two)[1] == [["JPEG"] + ["+0 / -50"] * 8]
