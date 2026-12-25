"""Pack the demo into one web page that works on a phone without a connection: app/warning-light-demo.html.

Usage: python scripts/phone_app.py          needs models/ and app/examples.npz, takes about a minute

A phone cannot run our networks, so every answer for every example, damage and level is worked out here with the code of the
demo app. The page only looks them up. CT is left out because we do not pass on CT images.
"""
import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import damage, ecg, light, models, report  # noqa: E402
from warnlight import front_end as fe  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

OUT, TEMPLATE = ROOT / "app/warning-light-demo.html", ROOT / "app/phone_template.html"
CLASSES = {"xray": 2, "ultrasound": 2, "ecg": 3}
LEVELS, QUALITY = range(1, 6), 60


def network(name, settings):
    net = models.build("ecg" if name == "ecg" else "image", CLASSES[name], pretrained=False)
    net.load_state_dict(torch.load(ROOT / "models" / settings["model"], map_location="cpu"))
    return net.eval()


def picture(img):
    """A smaller copy for the screen. The AI was given the exact picture, not this copy."""
    out = BytesIO()
    Image.fromarray(img).save(out, "WEBP", quality=QUALITY, method=6)
    return base64.b64encode(out.getvalue()).decode()


def trace(sig):
    """Six seconds around the judged beat, 180 points a second, in hundredths of a millivolt."""
    mid = len(sig) // 2
    return np.round(100 * sig[mid - 3 * ecg.FS : mid + 3 * ecg.FS : 2]).astype(int).tolist()


def inputs(name, z):
    """(example, damage, level, shown input, what the AI gets, quality measures, right answer) for every choice in the app."""
    if name != "ecg":
        for i, img in enumerate(z[f"{name}_images"]):
            for kind, level in [("", 0), *((k, v) for k in damage.IMAGE_SETTINGS[name] for v in LEVELS)]:
                shown = damage.damage_image(img, name, kind, level, seed=i) if level else img
                q = image_quality(shown)
                yield i, kind, level, shown, shown, [q[m] for m in IMAGE_MEASURES], int(z[f"{name}_labels"][i])
        return
    noises = {k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE}
    for i in range(sum(k.startswith("ecg_signal") for k in z)):
        sig, beats = z[f"ecg_signal_{i}"].astype(float), z[f"ecg_beats_{i}"]
        middle = [int(beats[np.argmin(np.abs(beats - len(sig) // 2))])]
        for kind, level in [("", 0), *((k, v) for k in ecg.ECG_KINDS for v in LEVELS)]:
            shown = ecg.damage_ecg(sig, beats, kind or ecg.ECG_KINDS[0], level, noises, seed=int(z[f"ecg_seed_{i}"]))
            yield i, kind, level, shown, ecg.beat_windows(ecg.filter_ecg(shown), middle)[0], ecg.ecg_quality(shown, middle)[0], int(z[f"ecg_label_{i}"])


def answers(name, z, settings, words):
    """For the page: the right answers, and for "example|damage|level" the picture and everything that is said about it."""
    say = lambda text: words.setdefault(text, len(words))
    cases, given, truth = {}, [], {}
    quality, names = light.quality_score(settings), ecg.ECG_MEASURES if name == "ecg" else IMAGE_MEASURES
    rows = list(inputs(name, z))
    for *_, x, _, _ in rows:
        given.append(x)
    logits = models.predict(network(name, settings), np.array(given), device="cpu", batch=64)
    for (i, kind, level, shown, _, measures, right), out in zip(rows, logits):
        judged = light.judge(out, measures, settings)
        notes = report.quality_notes(measures, quality, names)
        if name == "ecg":
            facts = report.heart_rate(ecg.detect_beats(shown), judged["light_on"], notes)
        else:
            facts = [("Average brightness", f"{shown.mean():.0f}", "of 255"), ("Contrast (spread of brightness)", f"{shown.std():.0f}", "of 255")]
        truth[i] = right
        cases[f"{i}|{kind}|{level}"] = {"p": trace(shown) if name == "ecg" else picture(shown), "a": judged["answer"], "c": report.percent(judged["confidence"]), "on": int(judged["light_on"]),
                                        "s": [say(t) for t in report.checks(judged, notes)], "n": [say(t) for t in notes], "f": [say("\t".join(f)) for f in facts]}
    return {"truth": [truth[i] for i in sorted(truth)], "kinds": list(dict.fromkeys(k for _, k, *_ in rows if k)), "cases": cases}


def beat_drawing(z, example=2):
    """A V beat before the simulated ECG circuit, after it, and with the delays undone, as lines for a drawing 320 x 150."""
    sig = z[f"ecg_signal_{example}"].astype(float)
    nano, mid = fe.CONVERTERS["nano"], len(sig) // 2
    late = fe.notch(fe.to_millivolts(fe.convert(fe.amplify(sig, ecg.FS) / 1000, nano), nano))
    lines = [ecg.filter_ecg(x)[mid - 160 : mid + 240 : 2] for x in (sig, late, fe.undo_delay(late, ecg.FS))]
    low, high = min(x.min() for x in lines), max(x.max() for x in lines)
    return {f"BEAT_{i}": " ".join(f"{320 * k / (len(x) - 1):.1f},{145 - 140 * (v - low) / (high - low):.1f}" for k, v in enumerate(x)) for i, x in enumerate(lines)}


def bars():
    """Change in risk with the quality check in both rounds, for AIs trained without noise, as rows of a small chart."""
    one, two = (json.loads((ROOT / f"results/{f}.json").read_text(encoding="utf-8")) for f in ("results", "results_2"))
    out = []
    for name, title in {"xray": "X-ray", "ct": "CT", "ultrasound": "Ultrasound", "ecg": "ECG"}.items():
        rows = ""
        for words, change in (("round 1", one[name]["main"]["gated"]["relative"]), ("round 2", two["inputs"][name]["clean"]["main"]["relative"])):
            c = 100 * change
            left, width = (40 + min(c, 0)) / 95 * 100, abs(c) / 95 * 100  # the scale runs from -40 to +55
            sign, colour = ("+", "worse") if c > 0 else ("\u2212", "better")
            rows += f'<div class="row"><span>{words}</span><i><b class="{colour}" style="left:{left:.1f}%;width:{width:.1f}%"></b></i><em>{sign}{abs(c):.0f} %</em></div>'
        out.append(f'<div class="pair"><h4>{title}</h4>{rows}</div>')
    return "".join(out)


def facts():
    """Numbers for the text of the page, from the results files."""
    two, check, front = (json.loads((ROOT / f"results/{f}.json").read_text(encoding="utf-8")) for f in ("results_2", "round2_check", "ecg_front_end"))
    one, risk = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8")), two["inputs"]
    lost = {n: 100 * (1 - risk[n]["noise"]["main"]["confidence"] / risk[n]["clean"]["main"]["confidence"]) for n in ("xray", "ct", "ultrasound", "ecg")}
    v = {k: front["ai"]["setups"][s]["accuracy_by_class"][2] for k, s in {"V_BEFORE": "none", "V_AFTER": "ours", "V_FIXED": "ours, notch, in step"}.items()}
    return {f"LESS_{n.upper()}": f"{x:.0f}" for n, x in lost.items()} | {k: f"{100 * x:.0f}" for k, x in v.items()} | {
        "SILENT_ONE": f"{100 * one['xray']['sure_mistakes']['damaged']:.0f}", "SILENT_TWO": f"{100 * check['xray']['clean']['sure_mistakes_damaged']:.0f}",
        "NOISE_UV": f"{front['noise_uv']['total']:.0f}", "BOARDS": f"{front['tolerance']['boards']:,}"}


def main():
    torch.set_num_threads(4)
    z, settings = dict(np.load(ROOT / "app/examples.npz")), json.loads((ROOT / "app/settings.json").read_text(encoding="utf-8"))
    words = {}
    data = {name: answers(name, z, settings[name], words) for name in CLASSES} | {"withheld": report.WITHHELD, "notice": report.NOTICE}
    data["words"] = list(words)  # filled while the answers were made
    fill = facts() | beat_drawing(z) | {"BARS": bars(), "NOTICE": report.NOTICE, "BANNER": report.BANNER, "DATA": json.dumps(data, separators=(",", ":")).replace("</", "<\\/")}
    page = TEMPLATE.read_text(encoding="utf-8")
    for name, text in fill.items():
        page = page.replace("{{" + name + "}}", text)
    if "{{" in page.split('type="application/json"')[0]:
        sys.exit("a value is missing in the template")
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
