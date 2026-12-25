"""Tables of the papers and the README, made from results.json so that no number is typed by hand."""
from itertools import accumulate, groupby

from .damage import IMAGE_SETTINGS

INPUTS = {"xray": "X-ray", "ct": "CT", "ultrasound": "Ultrasound", "ecg": "ECG"}
SCORES = {"random": "Random", "quality": "Quality alone", "familiarity": "Familiarity alone", "combined": "Recipe A: lower rank", "gated": "Recipe B: gate", "mean_rank": "Mean of ranks",
          "mean_z": "Mean of z-scores", "familiarity_combined": "Recipe A with familiarity", "familiarity_gated": "Recipe B with familiarity", "confidence": "Confidence, raw",
          "calibrated": "Confidence, calibrated", "committee": "Committee of five", "committee_combined": "Committee, recipe A", "committee_gated": "Committee, recipe B",
          "damage_detector": "Perfect damage detector (reference)", "reference_confidence": "Trained on damage, no quality (reference)", "reference": "Trained on damage, with quality (reference)"}
KIND = {"gaussian_noise": "Gaussian noise", "speckle_noise": "Speckle", "shot_noise": "Shot noise", "impulse_noise": "Impulse noise", "gaussian_blur": "Blur", "motion_blur": "Motion blur",
        "brightness_up": "Brighter", "brightness_down": "Darker", "contrast_up": "More contrast", "contrast_down": "Less contrast", "gamma_up": "Gamma up", "gamma_down": "Gamma down",
        "pixelate": "Pixelated", "jpeg": "JPEG", "baseline_wander": "Baseline drift", "muscle": "Muscle noise", "electrode_motion": "Electrode motion", "mains_hum": "Mains hum",
        "dropout": "Signal gaps", "coarse_adc": "Coarse converter"}


SETTING = {"gaussian_noise": "spread of the noise", "speckle_noise": "spread, relative to the pixel", "shot_noise": "photons at full white", "impulse_noise": "share of pixels hit", "gaussian_blur": "window (pixels)",
           "motion_blur": "radius / spread (pixels)", "brightness_up": "factor", "brightness_down": "factor", "contrast_up": "factor", "contrast_down": "factor", "gamma_up": "exponent", "gamma_down": "exponent",
           "pixelate": "remaining side length", "jpeg": "JPEG quality"}


def pct(x, digits=1, sign=False):
    return f"{100 * x:{'+' if sign else ''}.{digits}f}"


def k(x, digits=1, sign=False):
    return f"{1000 * x:{'+' if sign else ''}.{digits}f}"


def span(low, high, form, **kw):
    return f"{form(low, **kw)} to {form(high, **kw)}"


def used(r):
    return [n for n in INPUTS if n in r]


def main(r):
    head = ["Input", "Recipe", "Change in AUGRC (%)", "99.375 % interval", "Verdict"]
    rows = []
    for n in used(r):
        for c, label in (("combined", "A, lower rank"), ("gated", "B, gate")):
            m = r[n]["main"][c]
            rows.append([INPUTS[n], label, pct(m["relative"], 0, True), span(m["relative_low"], m["relative_high"], pct, digits=0, sign=True), m["verdict"]])
    return head, rows


def alarm(r):
    """The light at its fixed limit. The last column is the fair comparison: every light flags 20 % of the mix."""
    head = ["Input", "Light uses", "Light on,\nmix (%)", "Mistakes\ncaught (%)", "False alarms,\nclean (%)", "False alarms,\ndamaged (%)", "Same share: mistakes\ncaught (%)"]
    rows = []
    for n in used(r):
        for c, label in (("calibrated", "confidence"), ("combined", "recipe A"), ("gated", "recipe B")):
            a = r[n]["scores"][c]["alarm"]
            rows.append([INPUTS[n], label] + [pct(a[q], 0) for q in ("flagged", "mistakes_caught", "false_alarms_clean", "false_alarms_damaged")] + [pct(r[n]["scores"][c]["caught_when_flagging"]["20"], 0)])
    return head, rows


def luck(r):
    """Recipe B with error bars for new patients only, and for new patients and new training runs."""
    cell = lambda m: f"{span(m['relative_low'], m['relative_high'], pct, digits=0, sign=True)}"
    head = ["Input", "Change", "New patients,\n99.375 %", "New patients and\ntraining runs, 99.375 %", "New patients and\ntraining runs, 95 %", "Five networks, one by one"]
    return head, [[INPUTS[n], pct(r[n]["main"]["gated"]["relative"], 0, True), cell(r[n]["main"]["gated"]), f"{cell(v['corrected'])}, {v['corrected']['verdict']}", f"{cell(v['95'])}, {v['95']['verdict']}",
                   ", ".join(pct(x / v["95"]["confidence"], 0, True) for x in sorted(v["95"]["by_run"]))] for n, v in r["luck"].items()]


def settings():
    """The strength of every kind of image damage at levels 1 to 5, read from the code that makes the damage."""
    text = lambda v: "/".join(map(str, v)) if isinstance(v, tuple) else str(v)
    images = [n for n in INPUTS if n in IMAGE_SETTINGS]
    return ["Damage", "The number is"] + [INPUTS[n] for n in images], [
        [KIND[c], SETTING[c]] + [", ".join(map(text, IMAGE_SETTINGS[n][c])) if c in IMAGE_SETTINGS[n] else "not used" for n in images] for c in SETTING]


def accuracy(r):
    head = ["Input", "Test\ninputs", "Groups", "Clean\n(%)", "Damaged\n(%)", "Committee,\nclean (%)", "Simple method,\nclean (%)", "Calibration error,\nclean / damaged (%)"]
    return head, [[INPUTS[n], f"{r[n]['n_test']:,}", f"{r[n]['n_groups']:,}", pct(r[n]["accuracy"]["clean"]), pct(r[n]["accuracy"]["damaged"]), pct(r[n]["accuracy"]["committee_clean"]), pct(r[n]["classical"]["clean"]),
                   f"{pct(r[n]['calibration_error']['calibrated_clean'])} / {pct(r[n]['calibration_error']['calibrated_damaged'])}"] for n in used(r)]


def scores(r):
    head = ["Score"] + [INPUTS[n] for n in used(r)]
    rows = [[label] + [f"{k(r[n]['scores'][c]['augrc'])} ({span(*r[n]['scores'][c]['augrc_95'], k)})" for n in used(r)] for c, label in SCORES.items()]
    return head, rows


def same_share(r):
    head = ["Score"] + [f"{INPUTS[n]}|{s} %" for n in used(r) for s in ("10", "20", "30")]
    rows = [[SCORES[c]] + [pct(r[n]["scores"][c]["caught_when_flagging"][s], 0) for n in used(r) for s in ("10", "20", "30")] for c in ("random", "calibrated", "combined", "gated", "familiarity", "familiarity_gated", "committee", "damage_detector")]
    return head, rows


def ledger(r):
    parts = ("clean mistake, clean right", "clean mistake, damaged right", "damaged mistake, clean right", "damaged mistake, damaged right")
    head = ["Input", "Recipe"] + [p.capitalize().replace(", ", ",\n") for p in parts] + ["Sum"]
    rows = []
    for n in used(r):
        for c, label in (("combined", "A"), ("gated", "B")):
            v = [r[n]["ledger"][c][p] - r[n]["ledger"]["calibrated"][p] for p in parts]
            rows.append([INPUTS[n], label] + [k(x, 2, True) for x in v] + [k(sum(v), 2, True)])
    return head, rows


def outside(r):
    head = ["Set", "Images", "Accuracy\n(%)", "Balanced\n(%)", "AUGRC,\nconfidence", "Recipe B minus\nconfidence", "Light on\n(%)"]
    rows = []
    for key, label in (("busi", "Curated BUSI"), ("breast", "BrEaST")):
        o = r["ultrasound"]["outside"][key]
        g = o["gated - calibrated"]
        rows.append([label, str(o["n"]), pct(o["accuracy"]), pct(o["balanced"]), k(o["scores"]["calibrated"]["augrc"]), f"{k(g['difference'], 1, True)} ({span(g['low'], g['high'], k, sign=True)})", pct(o["flagged"]["gated"])])
    return head, rows


FAMILY = {"noise": "pixel noise only", "hum_or_converter": "mains hum and coarse converter only", "other": "all other damage"}


def families(r):
    cell = lambda m: f"{pct(m['relative'], 0, True)} ({span(m['relative_low'], m['relative_high'], pct, digits=0, sign=True)})"
    return ["Input", "Damage in the mix", "Recipe A", "Recipe B"], [[INPUTS[n], FAMILY[f], cell(v["combined"]), cell(v["gated"])] for n in used(r) for f, v in r[n]["families"].items()]


def sure(r):
    head = ["Mistakes made"] + [INPUTS[n] for n in used(r)]
    return head, [[f"on {part} inputs"] + [f"{pct(r[n]['sure_mistakes'][part], 0)} %" for n in used(r)] for part in ("clean", "damaged")]


def detector(r):
    d = r["ecg"]["detector"]
    head = ["Damage"] + [f"Level {i}" for i in range(1, 6)]
    show = lambda c: f"{pct(c['missed'])} / {pct(c['false_per_beat'])}"
    kinds = dict.fromkeys(c.split(":")[0] for c in d if ":" in c)
    return head, [["None", show(d["clean"])] + [""] * 4] + [[KIND[c]] + [show(d[f"{c}:{i}"]) for i in range(1, 6)] for c in kinds]


def lungs(r):
    head = ["Damage level", "U-Net", "Brightness method", "Average shape"]
    cell = lambda v: f"{v['mean']:.3f} ({v['low']:.3f} to {v['high']:.3f})"
    rows = [["None"] + [cell(r["lungs"]["clean"][m]) for m in ("unet", "threshold", "template")]]
    return head, rows + [[str(i)] + [cell(r["lungs"]["levels"][str(i)][m]) for m in ("unet", "threshold", "template")] for i in range(1, 6)]


def by_damage(r, n):
    head = ["Damage"] + [f"Level {i}" for i in range(1, 6)]
    cell = lambda c: f"{pct(c['accuracy'], 0)} / {pct(c['calibrated']['flagged'], 0)} / {pct(c['gated']['flagged'], 0)}"
    return head, [[KIND[c]] + [cell(v[str(i)]) for i in range(1, 6)] for c, v in r[n]["kinds"].items()]


def data(audit):
    head = ["Input", "Training", "Validation", "Test", "Test groups"]
    groups = {"ultrasound": f"{audit['ultrasound']['patients']['test']} patients", "ecg": f"{sum(v['part'] == 'test' for v in audit['ecg']['records'].values())} patients"}
    names = INPUTS | {"lungs": "Lungs (outlines)"}
    total = lambda n, p: sum(v for c, v in audit[n][p].items() if n != "ecg" or c in "NSV")
    return head, [[label] + [f"{total(n, p):,}" for p in ("train", "valid", "test")] + [groups.get(n, "unknown" if n != "lungs" else f"{total(n, 'test')} patients")] for n, label in names.items()]


VERSION = {"clean": "clean", "noise": "with noise"}
TEST = {("xray", "clean"): 1, ("ct", "clean"): 2, ("xray", "noise"): 3, ("ct", "noise"): 4}  # round two; the other rows carry no verdict


def boxes(two):
    return [(n, v, two["inputs"][n][v]) for n in INPUTS for v in VERSION]


def round2(two):
    """Round two: the main change for every input and version. Only the planned tests get a verdict."""
    head = ["Input", "Training", "Clean\n(%)", "Damaged\n(%)", "AUGRC,\nconfidence", "Change with\nrecipe B (%)", "99.17 %\ninterval", "Test and\nverdict"]
    rows = []
    for n, v, b in boxes(two):
        m = b["main"]
        rows.append([INPUTS[n], VERSION[v], pct(b["accuracy"]["clean"]), pct(b["accuracy"]["damaged"]), k(m["confidence"], 2), pct(m["relative"], 0, True), span(m["relative_low"], m["relative_high"], pct, digits=0, sign=True),
                     f"{TEST[n, v]}: {m['verdict']}" if (n, v) in TEST else "not a test"])
    return head, rows


def round2_groups(two):
    head = ["Input", "Training", "Noise used\nin training", "Related noise", "Impulse noise", "All other damage"]
    cell = lambda m: f"{pct(m['relative'], 0, True)} ({span(m['relative_low'], m['relative_high'], pct, digits=0, sign=True)})" if m else "not used"
    return head, [[INPUTS[n], VERSION[v]] + [cell(b["groups"].get(g)) for g in ("noise used in training", "related noise", "impulse noise", "all other damage")] for n, v, b in boxes(two)]


def round2_kinds(two):
    """For every damage type: the change in the trial on validation inputs, and the change measured on test inputs."""
    found = {(n, v): b["kinds"] for n, v, b in boxes(two)}
    cell = lambda c: f"{pct(2.718281828459045 ** c['trial'] - 1, 0, True)} / {pct(2.718281828459045 ** c['measured'] - 1, 0, True)}" if c else ""
    return ["Damage"] + [f"{INPUTS[n]}|{VERSION[v]}" for n, v in found], [[KIND[c]] + [cell(b.get(c)) for b in found.values()] for c in KIND if any(c in b for b in found.values())]


def latex(table, columns=None):
    """A booktabs table. The first column repeats only when it changes. In a heading, "a|b" puts b under the shared
    heading a, and a line break wraps it."""
    head, rows = table
    safe = lambda s: s.replace("%", r"\%").replace("+", r"$+$").replace("-", r"$-$") if any(ch.isdigit() for ch in s) else s.replace("%", r"\%")
    out, last = [], None
    for row in rows:
        first = "" if row[0] == last else safe(row[0])
        if last is not None and row[0] != last and len({x[0] for x in rows}) < len(rows):
            out.append(r"\addlinespace")
        last = row[0]
        out.append(" & ".join([first] + [safe(c) for c in row[1:]]) + r" \\")
    bold = lambda s: r"\textbf{" + s.replace("%", r"\%") + "}"
    wrap = lambda s: r"\begin{tabular}[b]{@{}r@{}}" + r"\\".join(bold(x) for x in s.split("\n")) + r"\end{tabular}" if "\n" in s else bold(s)
    top = []
    if any("|" in h for h in head):
        groups = [(g, len(list(same))) for g, same in groupby(h.split("|")[0] if "|" in h else "" for h in head)]
        ends = list(accumulate(size for _, size in groups))
        top = [" & ".join(rf"\multicolumn{{{size}}}{{c}}{{{bold(g)}}}" if g else " & " * (size - 1) for g, size in groups) + r" \\",
               "".join(rf"\cmidrule(lr){{{end - size + 1}-{end}}}" for (g, size), end in zip(groups, ends) if g)]
    return "\n".join([r"\begin{tabular}{" + (columns or "l" + "r" * (len(head) - 1)) + "}", r"\toprule", *top, " & ".join(wrap(h.split("|")[-1]) for h in head) + r" \\", r"\midrule", *out, r"\bottomrule", r"\end{tabular}", ""])


def markdown(table):
    head, rows = table
    head = [h.replace("|", ", ").replace("\n", " ") for h in head]
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)])
