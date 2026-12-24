"""Numbers reach the papers only by name, and stray digits in the text are caught."""
import pytest

from warnlight import paper

RESULTS = {"xray": {"accuracy": {"clean": 0.9134}, "main": {"difference": -0.00123, "verdict": "helps"}, "n_test": 49317, "temps": [1.5, 2.25]}}


@pytest.mark.parametrize("key,text", [
    ("xray.accuracy.clean|pct1", "91.3"),
    ("xray.accuracy.clean|pct0", "91"),
    ("xray.main.difference|k2", r"\ensuremath{-}1.23"),
    ("xray.main.difference|+k1", r"\ensuremath{-}1.2"),
    ("xray.accuracy.clean|+k0", "+913"),
    ("xray.main.verdict|word", "helps"),
    ("xray.n_test|int", "49{,}317"),
    ("xray.temps.1|f2", "2.25"),
])
def test_formats(key, text):
    assert paper.value(RESULTS, key) == text


def test_minus_zero_is_written_as_zero():
    assert paper.value({"a": -0.00001}, "a|k1") == "0.0"


def test_definitions_cover_every_name_used_once():
    tex = r"Accuracy was \val{xray.accuracy.clean|pct1}\,\% (\val{xray.n_test|int} beats). % \val{ignored.comment|int}" "\n" r"Again \val{xray.n_test|int}."
    out = paper.definitions(RESULTS, [tex])
    assert out.count("xray.n_test|int") == 1 and "91.3" in out and "ignored" not in out


def test_unknown_names_stop_the_build():
    with pytest.raises(KeyError, match="xray.nothing"):
        paper.definitions(RESULTS, [r"\val{xray.nothing|pct1}"])


def test_audit_finds_typed_numbers_but_not_names_references_or_allowed_ones():
    tex = r"""\section{Results}\label{sec:r2}
The AI was right in \val{xray.accuracy.clean|pct1}\,\% of cases, see Table~\ref{tab:x1} and \cite{traub2024}.
Images have 224 pixels. % 999 in a comment
It caught 73.5\,\% of mistakes with ResNet-18.
\includegraphics[width=0.8\textwidth]{fig1.pdf}"""
    assert paper.stray_numbers(tex, allowed={"224": "image size", "ResNet-18": "name"}) == ["73.5"]


def test_layout_lengths_and_drawing_positions_are_not_numbers_in_the_text():
    tex = r"\begin{tabular}{@{}p{0.36\textwidth}l@{}} \node[box, text width=30mm] (in) at (4.6,-1.1) {Input}; [leftmargin=1.2em] we saw 17 cases"
    assert paper.stray_numbers(tex, {}) == ["17"]
