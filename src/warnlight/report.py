"""The draft report: what the AI says, whether to trust it, and the doctor's decision.

Two rules are built in. If the warning light is on, neither the AI's answer nor a heart rate is shown, and the report says so.
And no report loses its DRAFT mark until a named doctor has recorded a decision.
"""
import base64
from dataclasses import dataclass, field, replace
from html import escape
from io import BytesIO

import cv2
import numpy as np
from matplotlib.figure import Figure

from . import ecg, look

BANNER = "Research prototype. Not for clinical use."
NOTICE = (
    "Research prototype for education. It is not a medical device, is not approved by any regulator and must "
    "not be used to diagnose, treat or triage anyone. Do not enter real patients' details."
)
WITHHELD = (
    "The warning light is on, so the AI gave no opinion. This is not a negative result: it does not mean "
    "that nothing is wrong. A doctor must look at the original."
)
INPUTS = {"xray": "Chest X-ray", "ct": "Abdominal CT slice", "ultrasound": "Breast ultrasound", "ecg": "ECG, single lead"}
CARD_STYLE = """.card{border-radius:8px;padding:14px 16px;margin:10px 0;color:#191919;line-height:1.45}
.on{background:#fff1e6;border-left:8px solid #dc3c3d}.odd{background:#fff8dc;border-left:8px solid #f2a600}.off{background:#eaf7ec;border-left:8px solid #0aac23}
.banner{background:#8a1c1c;color:#fff;font-weight:600;border-radius:8px;padding:8px 16px;margin:0 0 12px}"""
DECISIONS = {"agree": "agrees with the AI", "disagree": "disagrees with the AI", "own reading": "gives an own reading"}

# what a low and a high value of each measure means to a person
MEANING = {
    "sharpness": ("blurrier", "sharper or grainier"),
    "noise": ("smoother", "noisier"),
    "contrast": ("flatter, with less contrast,", "harsher, with more contrast,"),
    "brightness": ("darker", "brighter"),
    "drift": ("steadier", "more wandering at the baseline"),
    "high_frequency": ("smoother", "buzzier, as with muscle tremor or mains hum,"),
    "spikiness": ("noisier between the beats", "spikier, as after a sudden jolt,"),
    "flat": ("less flat", "flatter or more stepped, as with a loose electrode,"),
}


@dataclass
class Case:
    input_type: str
    label: str
    answer: str
    confidence: float
    light_on: bool
    checks: list = field(default_factory=list)
    entered: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    measurements: list = field(default_factory=list)
    picture: str = ""
    reviewed: dict | None = None


def percent(confidence):
    return "more than 99%" if confidence > 0.99 else f"{confidence:.0%}"


def image_uri(img):
    """A grey image as text that fits inside a web page."""
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def trace_uri(piece, rate):
    """A piece of ECG, centred on the judged beat, drawn as a picture."""
    fig = Figure(figsize=(look.WIDTH, 2.4))
    ax = fig.subplots()
    ax.axvspan(-0.3, 0.3, color=look.YELLOW, alpha=0.15, lw=0)
    ax.plot((np.arange(len(piece)) - len(piece) / 2) / rate, piece, color=look.BLUE, lw=1)
    ax.set(xlabel="Seconds from the marked beat", ylabel="Millivolts")
    out = BytesIO()
    fig.savefig(out, format="png")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def heart_rate(beats, light_on, notes=()):
    """Rows for the measurements table. A damaged signal gives false beats, so nothing is shown when the light is on or
    the signal looks unusual."""
    if light_on:
        return [("Heart rate", "not shown", "The warning light is on, so the number could be wrong.")]
    if notes:
        return [("Heart rate", "not shown", "The signal looks unusual, so the number could be wrong.")]
    rate = f"{60 * ecg.FS / np.diff(beats).mean():.0f} beats per minute" if len(beats) > 1 else "not measurable"
    return [("Beats found", str(len(beats)), ""), ("Average heart rate", rate, "The warning light does not check this number.")]


def checks(judged, notes):
    """One sentence for each of the two separate reasons that can turn the light on."""
    surer = int(100 * (1 - judged["confidence_rank"]))
    return [
        f"Confidence check: warns. On {surer} of 100 clean examples the AI was surer than here, so even a high percentage can be low for this AI."
        if "confidence" in judged["reasons"] else "Confidence check: passed.",
        "Quality check: warns. The input does not look like the clean examples the AI learned from." if "quality" in judged["reasons"]
        else "Quality check: passed, but the input is a little unusual." if notes else "Quality check: passed.",
    ]


def light_card(light_on, checks, notes):
    """The state of the light and both checks. Green only if there is no quality note either."""
    if light_on:
        style, title = "on", "\u26a0\ufe0f Warning light ON"
    elif notes:
        style, title = "odd", "Warning light off, but the input is a little unusual"
    else:
        style, title = "off", "\u2713 Warning light off"
    lines = ["Two separate checks can turn it on:", *checks] if light_on else [*checks, "The AI can still be wrong."]
    return f'<div class="card {style}"><b>{title}</b><br>{"<br>".join(map(escape, lines))}</div>'


def quality_notes(measures, quality, names):
    """Plain sentences about every measure outside the range of 90 % of clean examples, worst first."""
    found = []
    for value, middle, below, above, name in zip(measures, quality.middle, quality.below, quality.above, names):
        size = (value - middle) / (above if value > middle else below)
        if abs(size) > 1:
            found.append((abs(size), f"It is {MEANING[name][int(size > 0)]} than the clean examples the AI learned from ({abs(size):.1f} times the usual spread)."))
    return [text for _, text in sorted(found, reverse=True)]


def review(case, doctor, decision, interpretation, when):
    """A copy of the case with the doctor's decision. Refuses anything incomplete."""
    if not doctor.strip():
        raise ValueError("The doctor's name is missing.")
    if decision not in DECISIONS:
        raise ValueError("Choose a decision first.")
    if case.light_on and decision != "own reading":
        raise ValueError("The AI gave no opinion, so only an own reading can be recorded.")
    if decision != "agree" and not interpretation.strip():
        raise ValueError("Write the doctor's own reading.")
    return replace(case, reviewed={"doctor": doctor.strip(), "decision": decision, "interpretation": interpretation.strip(), "when": when})


def _table(rows):
    cells = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table>{cells}</table>" if rows else "<p>None.</p>"


def to_html(case):
    """The report as one self-contained page. Everything typed by a person is escaped."""
    if case.light_on:
        opinion = f"<p>{escape(WITHHELD)}</p>"
    else:
        opinion = f"<p>The AI suggests: <b>{escape(case.answer)}</b>, with a stated confidence of {percent(case.confidence)}. It can be wrong.</p>"
    r = case.reviewed
    if r:
        status = f"Reviewed by {escape(r['doctor'])} on {escape(r['when'])}"
        doctor = f"<p>The doctor {DECISIONS[r['decision']]}.</p><p>{escape(r['interpretation'])}</p>"
    else:
        status = "DRAFT. Not reviewed by a doctor."
        doctor = "<p>Waiting for a doctor.</p>"
    notes = "".join(f"<li>{escape(n)}</li>" for n in case.notes or ["Quality looks like the clean examples the AI learned from."])
    picture = f'<img src="{escape(case.picture)}" alt="The input that the AI was given" style="max-width:100%;min-width:18rem">' if case.picture else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Draft report</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:44rem;margin:2rem auto;padding:0 1rem;color:#1c2430}}
h1{{font-size:1.5rem}}h2{{font-size:1.05rem;margin-top:1.6rem;border-bottom:1px solid #cdd5df}}
table{{border-collapse:collapse}}td{{padding:.25rem 1rem .25rem 0;border-bottom:1px solid #e6eaf0}}
.status{{font-weight:600}}.notice{{font-size:.9rem;color:#4a5565}}
{CARD_STYLE}
</style></head><body>
<p class="banner">{BANNER}</p>
<h1>{escape(INPUTS[case.input_type])}: {escape(case.label)}</h1>
<p class="status">{status}</p>
{picture}
<h2>Entered by the user</h2>{_table(list(case.entered.items()))}
<h2>Quality of the input</h2><ul>{notes}</ul>
<h2>Measurements</h2>{_table(case.measurements)}
<h2>Warning light</h2>{light_card(case.light_on, case.checks, case.notes)}
<h2>AI opinion</h2>{opinion}
<h2>Doctor's reading</h2>{doctor}
<p class="notice">{escape(NOTICE)}</p>
</body></html>"""
