"""Tables of the papers and the README, made from results.json so that no number is typed by hand."""

INPUTS = {"xray": "X-ray", "ct": "CT", "ultrasound": "Ultrasound", "ecg": "ECG"}
SCORES = {"random": "Random", "quality": "Quality alone", "familiarity": "Familiarity alone", "combined": "Recipe A: lower rank", "gated": "Recipe B: gate", "mean_rank": "Mean of ranks",
          "mean_z": "Mean of z-scores", "familiarity_combined": "Recipe A with familiarity", "familiarity_gated": "Recipe B with familiarity", "confidence": "Confidence, raw",
          "calibrated": "Confidence, calibrated", "committee": "Committee of five", "committee_combined": "Committee, recipe A", "committee_gated": "Committee, recipe B",
          "damage_detector": "Perfect damage detector (reference)", "reference_confidence": "Trained on damage, no quality (reference)", "reference": "Trained on damage, with quality (reference)"}
KIND = {"gaussian_noise": "Gaussian noise", "speckle_noise": "Speckle", "shot_noise": "Shot noise", "impulse_noise": "Impulse noise", "gaussian_blur": "Blur", "motion_blur": "Motion blur",
        "brightness_up": "Brighter", "brightness_down": "Darker", "contrast_up": "More contrast", "contrast_down": "Less contrast", "gamma_up": "Gamma up", "gamma_down": "Gamma down",
        "pixelate": "Pixelated", "jpeg": "JPEG", "baseline_wander": "Baseline drift", "muscle": "Muscle noise", "electrode_motion": "Electrode motion", "mains_hum": "Mains hum",
        "dropout": "Signal gaps", "coarse_adc": "Coarse converter"}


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
    head = ["Input", "Light uses", "Mistakes caught (%)", "Light on, clean (%)", "False alarms, clean (%)", "False alarms, damaged (%)"]
    rows = []
    for n in used(r):
        for c, label in (("calibrated", "confidence"), ("combined", "recipe A"), ("gated", "recipe B")):
            a = r[n]["scores"][c]["alarm"]
            rows.append([INPUTS[n], label] + [pct(a[q]) for q in ("mistakes_caught", "flagged_clean", "false_alarms_clean", "false_alarms_damaged")])
    return head, rows


def accuracy(r):
    head = ["Input", "Test inputs", "Groups", "Clean (%)", "Damaged (%)", "Committee, clean (%)", "Simple method, clean (%)", "Calibration error, clean / damaged (%)"]
    return head, [[INPUTS[n], f"{r[n]['n_test']:,}", f"{r[n]['n_groups']:,}", pct(r[n]["accuracy"]["clean"]), pct(r[n]["accuracy"]["damaged"]), pct(r[n]["accuracy"]["committee_clean"]), pct(r[n]["classical"]["clean"]),
                   f"{pct(r[n]['calibration_error']['calibrated_clean'])} / {pct(r[n]['calibration_error']['calibrated_damaged'])}"] for n in used(r)]


def scores(r):
    head = ["Score"] + [INPUTS[n] for n in used(r)]
    rows = [[label] + [f"{k(r[n]['scores'][c]['augrc'])} ({span(*r[n]['scores'][c]['augrc_95'], k)})" for n in used(r)] for c, label in SCORES.items()]
    return head, rows


def same_share(r):
    head = ["Score"] + [f"{INPUTS[n]}, {s} %" for n in used(r) for s in ("10", "20", "30")]
    rows = [[SCORES[c]] + [pct(r[n]["scores"][c]["caught_when_flagging"][s], 0) for n in used(r) for s in ("10", "20", "30")] for c in ("random", "calibrated", "combined", "gated", "familiarity", "familiarity_gated", "committee", "damage_detector")]
    return head, rows


def ledger(r):
    parts = ("clean mistake, clean right", "clean mistake, damaged right", "damaged mistake, clean right", "damaged mistake, damaged right")
    head = ["Input", "Recipe"] + [p.replace("mistake", "mistake").replace(", ", " / ") for p in parts] + ["Sum"]
    rows = []
    for n in used(r):
        for c, label in (("combined", "A"), ("gated", "B")):
            v = [r[n]["ledger"][c][p] - r[n]["ledger"]["calibrated"][p] for p in parts]
            rows.append([INPUTS[n], label] + [k(x, 2, True) for x in v] + [k(sum(v), 2, True)])
    return head, rows


def outside(r):
    head = ["Set", "Images", "Accuracy (%)", "Balanced (%)", "AUGRC, confidence", "Recipe B minus confidence", "Light on (%)"]
    rows = []
    for key, label in (("busi", "Curated BUSI"), ("breast", "BrEaST")):
        o = r["ultrasound"]["outside"][key]
        g = o["gated - calibrated"]
        rows.append([label, str(o["n"]), pct(o["accuracy"]), pct(o["balanced"]), k(o["scores"]["calibrated"]["augrc"]), f"{k(g['difference'], 1, True)} ({span(g['low'], g['high'], k, sign=True)})", pct(o["flagged"]["gated"])])
    return head, rows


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


def latex(table, columns=None):
    """A booktabs table. The first column repeats only when it changes."""
    head, rows = table
    safe = lambda s: s.replace("%", r"\%").replace("+", r"$+$").replace("-", r"$-$") if any(ch.isdigit() for ch in s) else s.replace("%", r"\%")
    out, last = [], None
    for row in rows:
        first = "" if row[0] == last else safe(row[0])
        if last is not None and row[0] != last and len({x[0] for x in rows}) < len(rows):
            out.append(r"\addlinespace")
        last = row[0]
        out.append(" & ".join([first] + [safe(c) for c in row[1:]]) + r" \\")
    return "\n".join([r"\begin{tabular}{" + (columns or "l" + "r" * (len(head) - 1)) + "}", r"\toprule", " & ".join(r"\textbf{" + h.replace("%", r"\%") + "}" for h in head) + r" \\", r"\midrule", *out, r"\bottomrule", r"\end{tabular}", ""])


def markdown(table):
    head, rows = table
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)])
