"""The draft report: what the AI says, whether to trust it, and the doctor's decision.

Two rules are built in. If the warning light is on, the AI's answer is not shown and the report says so.
And no report loses its DRAFT mark until a named doctor has recorded a decision.
"""
from dataclasses import dataclass, field, replace
from html import escape

NOTICE = (
    "Research prototype for education. It is not a medical device, is not approved by any regulator and must "
    "not be used to diagnose, treat or triage anyone. Do not enter real patients' details."
)
WITHHELD = (
    "The warning light is on, so the AI gave no opinion. This is not a negative result: it does not mean "
    "that nothing is wrong. A doctor must look at the original."
)
INPUTS = {"xray": "Chest X-ray", "ct": "Abdominal CT slice", "ultrasound": "Breast ultrasound", "ecg": "ECG, single lead"}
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
    entered: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    measurements: list = field(default_factory=list)
    reviewed: dict | None = None


def quality_notes(measures, quality, names):
    """Plain sentences about every measure outside the range of 90 % of clean examples, worst first."""
    found = []
    for value, middle, below, above, name in zip(measures, quality.middle, quality.below, quality.above, names):
        size = (value - middle) / (above if value > middle else below)
        if abs(size) > 1:
            found.append((abs(size), f"It is {MEANING[name][int(size > 0)]} than the clean examples the AI learned from ({abs(size):.1f} times the usual spread)."))
    return [text for _, text in sorted(found, reverse=True)] or ["Quality looks like the clean examples the AI learned from."]


def review(case, doctor, decision, interpretation, when):
    """A copy of the case with the doctor's decision. Refuses anything incomplete."""
    if not doctor.strip():
        raise ValueError("The doctor's name is missing.")
    if decision not in DECISIONS:
        raise ValueError("Choose one of: " + ", ".join(DECISIONS))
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
        opinion = f'<p class="on">{escape(WITHHELD)}</p>'
    else:
        opinion = f'<p class="off">The AI suggests: <b>{escape(case.answer)}</b>, with a stated confidence of {case.confidence:.0%}. It can be wrong.</p>'
    r = case.reviewed
    if r:
        status = f"Reviewed by {escape(r['doctor'])} on {escape(r['when'])}"
        doctor = f"<p>The doctor {DECISIONS[r['decision']]}.</p><p>{escape(r['interpretation'])}</p>"
    else:
        status = "DRAFT. Not reviewed by a doctor."
        doctor = "<p>Waiting for a doctor.</p>"
    notes = "".join(f"<li>{escape(n)}</li>" for n in case.notes)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Draft report</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:44rem;margin:2rem auto;padding:0 1rem;color:#1c2430}}
h1{{font-size:1.5rem}}h2{{font-size:1.05rem;margin-top:1.6rem;border-bottom:1px solid #cdd5df}}
table{{border-collapse:collapse}}td{{padding:.25rem 1rem .25rem 0;border-bottom:1px solid #e6eaf0}}
.status{{font-weight:600}}.on{{background:#fff1e6;border-left:6px solid #c2410c;padding:.7rem 1rem}}
.off{{background:#eef6f1;border-left:6px solid #2f7d57;padding:.7rem 1rem}}.notice{{font-size:.9rem;color:#4a5565}}
</style></head><body>
<h1>{escape(INPUTS[case.input_type])}: {escape(case.label)}</h1>
<p class="status">{status}</p>
<h2>Entered by the user</h2>{_table(list(case.entered.items()))}
<h2>Quality of the input</h2><ul>{notes}</ul>
<h2>Measurements</h2>{_table(case.measurements)}
<h2>AI opinion</h2>{opinion}
<h2>Doctor's reading</h2>{doctor}
<p class="notice">{escape(NOTICE)}</p>
</body></html>"""
