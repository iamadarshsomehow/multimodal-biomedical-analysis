r"""Numbers for the papers. The text says \val{xray.accuracy.clean|pct1}; this module looks the name up
in results.json, formats it, and stops the build if the name does not exist.

Formats: pct1 (share as percent, 1 decimal), k2 (times 1000, 2 decimals), f2 (as is, 2 decimals), int, word.
A leading + writes the sign of positive numbers too.
"""
import ast
import re
import textwrap

_NAME = re.compile(r"\\val\{([^}]+)\}")
_COMMENT = re.compile(r"(?<!\\)%.*")


def _find(results, path):
    node = results
    for step in path.split("."):
        try:
            node = node[int(step)] if isinstance(node, list) else node[step]
        except (KeyError, IndexError, ValueError, TypeError):
            raise KeyError(f"{path} (at '{step}')") from None
    return node


def value(results, name):
    path, form = name.split("|")
    x = _find(results, path)
    if form == "word":
        return str(x)
    if form == "int":
        return f"{int(round(x)):,}".replace(",", "{,}")
    sign, kind, digits = re.fullmatch(r"(\+?)(pct|k|f)(\d)", form).groups()
    x = float(x) * {"pct": 100, "k": 1000, "f": 1}[kind]
    text = f"{abs(x):.{digits}f}"
    if float(text) == 0:
        return text
    return (r"\ensuremath{-}" if x < 0 else sign) + text


def names(tex):
    return _NAME.findall(_COMMENT.sub("", tex))


def definitions(results, texts):
    """LaTeX definitions for every name used in the given texts."""
    used = sorted({n for t in texts for n in names(t)})
    lines = [r"\expandafter\def\csname val@%s\endcsname{%s}" % (n, value(results, n)) for n in used]
    return "% Written by scripts/build.py from results/results.json. Do not edit.\n" + "\n".join(lines) + "\n"


# parts of the source that hold digits but are not statements of a number
_SKIP = [
    r"\\(?:val|ref|eqref|autoref|label|cite[a-z]*|input|include|bibliography|url|href|doi|usepackage|documentclass|includegraphics|vspace|hspace|setlength|definecolor|graphicspath|pdfoutput|newcommand|renewcommand)\*?(?:\[[^\]]*\])*(?:\{[^{}]*\})+",
    r"-?[\d.]+(?:\\textwidth|mm\b|cm\b|em\b|pt\b)",  # lengths
    r"\bat\s*\([^)]*\)",  # positions in drawings
    r"!\d+",  # colour shades
    r"_(?:\d(?!\d)|\{\d\})",  # names such as C_1
    r"\\begin\{(?:tabular|tabularx|longtable|minipage|figure|table|thebibliography)\*?\}(?:\[[^\]]*\])?(?:\{[^{}]*\})*",
]


def allowed_for(listed, name):
    """Allowed numbers of one source file: those for every file plus its own."""
    return listed["every file"] | listed.get(name, {})


def stray_numbers(tex, allowed):
    """Digits typed by hand in the text, apart from allowed ones (a dict of text -> reason)."""
    tex = _COMMENT.sub("", tex)
    for pattern in _SKIP:
        tex = re.sub(pattern, " ", tex)
    for text in sorted(allowed, key=len, reverse=True):
        tex = re.sub(r"(?<![\w.])" + re.escape(text) + r"(?![\w]|\.\d)", " ", tex)
    return re.findall(r"(?<![A-Za-z\d.])\d[\d,.{}]*\d|(?<![A-Za-z\d.])\d", tex)


def snippet(source, what):
    """A piece of real code for the paper. what is the name of a Python function or class ("Class.method" for a method),
    shown without its description, or a pair of texts: from the first line that starts with one to the next that starts with the other."""
    lines = source.splitlines()
    if isinstance(what, str):
        nodes = [ast.parse(source)]
        for name in what.split("."):
            nodes = [n for n in nodes[0].body if getattr(n, "name", None) == name]
            if not nodes:
                raise KeyError(what)
        node = nodes[0]
        first = node.body[0]
        text = range(first.lineno, first.end_lineno + 1) if ast.get_docstring(node) is not None else ()
        lines = [lines[i - 1] for i in range(node.lineno, node.end_lineno + 1) if i not in text]
    else:
        start = next((i for i, x in enumerate(lines) if x.startswith(what[0])), None)
        end = None if start is None else next((i for i, x in enumerate(lines) if i >= start and x.startswith(what[1])), None)
        if end is None:
            raise KeyError(str(what))
        lines = lines[start : end + 1]
    return textwrap.dedent("\n".join(lines)) + "\n"
