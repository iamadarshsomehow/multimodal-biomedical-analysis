"""Demo app: damage a medical input, see whether the AI still gets it right, and whether the light warns you.

Start it with:  streamlit run app/app.py
Research prototype for education. Uses only the public examples in app/examples.npz; nothing can be uploaded.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import damage, ecg, light, models, report  # noqa: E402
from warnlight.quality import IMAGE_MEASURES, image_quality  # noqa: E402

ORGANS = ("bladder", "left thigh bone", "right thigh bone", "heart", "left kidney", "right kidney", "liver", "left lung", "right lung", "pancreas", "spleen")
CLASSES = {"xray": ("normal", "pneumonia"), "ct": ORGANS, "ultrasound": ("benign", "malignant"), "ecg": ("normal beat", "early beat from above the ventricles (S)", "early beat from the ventricles (V)")}
QUESTION = {"xray": "Is this child's chest X-ray normal, or does it show pneumonia?", "ct": "Which organ is in the middle of this CT slice?",
            "ultrasound": "Is this breast lump benign or malignant?", "ecg": "What kind of heartbeat is marked in the middle?"}
SHORT = {"xray": "Chest X-ray", "ct": "CT slice", "ultrasound": "Ultrasound", "ecg": "ECG"}
WORDS = {"gaussian_noise": "Grainy noise", "speckle_noise": "Speckle", "shot_noise": "Low X-ray dose (shot noise)", "impulse_noise": "Black and white dots", "gaussian_blur": "Blur",
         "motion_blur": "Probe or patient moved", "brightness_up": "Too bright", "brightness_down": "Too dark", "contrast_up": "Too much contrast", "contrast_down": "Washed out",
         "gamma_up": "Tone shift, darker", "gamma_down": "Tone shift, lighter", "pixelate": "Low resolution", "jpeg": "Squeezed file (JPEG)", "baseline_wander": "Breathing drift",
         "muscle": "Muscle tremor", "electrode_motion": "Loose electrode", "mains_hum": "Mains hum", "dropout": "Signal gaps", "coarse_adc": "Cheap converter"}

st.set_page_config(page_title="Warning light for medical AI", page_icon="\U0001f6a6", layout="wide")


@st.cache_resource
def pack():
    """Examples and settings. CT examples are a local file that is not in the repository."""
    files = [f for f in (ROOT / "app/examples.npz", ROOT / "app/examples_ct.npz") if f.exists()]
    return {k: v for f in files for k, v in np.load(f).items()}, json.loads((ROOT / "app/settings.json").read_text(encoding="utf-8"))


@st.cache_resource
def network(name):
    torch.set_num_threads(4)
    net = models.build("ecg" if name == "ecg" else "image", len(CLASSES[name]), pretrained=False)
    net.load_state_dict(torch.load(ROOT / "models" / pack()[1][name]["model"], map_location="cpu"))
    return net.eval()


def example_count(name):
    z = pack()[0]
    return sum(k.startswith("ecg_signal") for k in z) if name == "ecg" else len(z[f"{name}_labels"])


@st.cache_data(show_spinner="The AI is looking...")
def look_at(name, number, kind, level):
    """The damaged input, the light's decision, the right answer, quality notes and any measurements."""
    z, settings = pack()
    if name == "ecg":
        sig, beats = z[f"ecg_signal_{number}"].astype(float), z[f"ecg_beats_{number}"]
        noises = {k: z[f"noise_{k}"].astype(float) for k in ecg.RECORDED_NOISE}
        shown = ecg.damage_ecg(sig, beats, kind, level, noises, seed=int(z[f"ecg_seed_{number}"]))
        middle = [int(beats[np.argmin(np.abs(beats - len(sig) // 2))])]
        x, measures, right = ecg.beat_windows(ecg.filter_ecg(shown), middle), ecg.ecg_quality(shown, middle)[0], int(z[f"ecg_label_{number}"])
    else:
        shown = damage.damage_image(z[f"{name}_images"][number], name, kind, level, seed=number) if level else z[f"{name}_images"][number]
        q = image_quality(shown)
        x, measures, right = shown[None], [q[k] for k in IMAGE_MEASURES], int(z[f"{name}_labels"][number])
        facts = [("Average brightness", f"{shown.mean():.0f}", "of 255"), ("Contrast (spread of brightness)", f"{shown.std():.0f}", "of 255")]
    judged = light.judge(models.predict(network(name), np.array(x), device="cpu")[0], measures, settings[name])
    names = ecg.ECG_MEASURES if name == "ecg" else IMAGE_MEASURES
    notes = report.quality_notes(measures, light.quality_score(settings[name]), names)
    if name == "ecg":
        facts = report.heart_rate(ecg.detect_beats(shown), judged["light_on"], notes)
    return shown, judged, right, notes, facts


def around_beat(sig, seconds=6):
    """The seconds around the judged beat, at half the rate."""
    mid, half = len(sig) // 2, seconds * ecg.FS // 2
    return sig[mid - half : mid + half : 2]


def trace(sig, seconds=6):
    """The middle of an ECG as a chart, with the judged beat marked."""
    import altair as alt
    import pandas as pd

    piece = around_beat(sig, seconds)
    t = np.arange(len(piece)) * 2 / ecg.FS - seconds / 2
    line = alt.Chart(pd.DataFrame({"seconds": t, "millivolts": piece})).mark_line(strokeWidth=1.6, color="#257de0").encode(
        x=alt.X("seconds", title="Seconds from the marked beat"), y=alt.Y("millivolts", title="Millivolts", scale=alt.Scale(zero=False)))
    band = alt.Chart(pd.DataFrame({"a": [-0.3], "b": [0.3]})).mark_rect(opacity=0.12, color="#f2a600").encode(x="a", x2="b")
    return (band + line).properties(height=330)


def show_input(name, shown):
    if name == "ecg":
        st.altair_chart(trace(shown), width="stretch")
    else:
        st.image(cv2.resize(shown, (448, 448), interpolation=cv2.INTER_CUBIC), width=448)


def pick():
    """The input, chosen above the columns so that all four names fit."""
    keep = st.session_state.setdefault("choice", {"name": "xray", "number": 0, "kind": None, "level": 0})
    ready = [n for n in SHORT if n in pack()[1] and (n == "ecg" or f"{n}_labels" in pack()[0])]
    name = st.segmented_control("Input", ready, format_func=SHORT.get, default=keep["name"], key="w_name") or keep["name"]
    if name != keep["name"]:
        keep |= {"name": name, "number": 0, "kind": None, "level": 0}
    return name


def choose(name):
    """The controls shared by all pages. The choice is kept when the page changes."""
    keep = st.session_state["choice"]
    kinds = list(ecg.ECG_KINDS if name == "ecg" else damage.IMAGE_SETTINGS[name])
    number = st.selectbox("Example", range(example_count(name)), index=keep["number"], format_func=lambda i: f"Example {i + 1}", key=f"w_number_{name}")
    kind = st.selectbox("Damage", kinds, index=kinds.index(keep["kind"]) if keep["kind"] in kinds else 0, format_func=WORDS.get, key=f"w_kind_{name}")
    level = st.slider("How bad? (0 is undamaged)", 0, 5, keep["level"], key=f"w_level_{name}")
    if name == "ecg":
        st.caption("The app damages a 30-second clip. The paper damaged whole 30-minute recordings, so the same level can look different here.")
    keep |= {"name": name, "number": number, "kind": kind, "level": level}
    return name, number, kind, level


def fool():
    st.title("Can you fool the AI?")
    st.write("Pick an input and damage it. Try to make the AI give a **wrong answer while the warning light stays off**.")
    name = pick()
    left, middle, right = st.columns((1, 1.6, 1.2), gap="large")
    with left:
        name, number, kind, level = choose(name)
    shown, judged, truth, notes, _ = look_at(name, number, kind, level)
    with middle:
        show_input(name, shown)
    with right:
        st.caption(QUESTION[name])
        st.markdown(f"The AI says: **{CLASSES[name][judged['answer']]}**, with a stated confidence of **{report.percent(judged['confidence'])}**.")
        st.markdown(report.light_card(judged["light_on"], report.checks(judged, notes), notes), unsafe_allow_html=True)
        for n in notes[:2]:
            st.caption(n)
        if st.toggle("Show the right answer", key=f"truth_{name}_{number}"):
            wrong, on = judged["answer"] != truth, judged["light_on"]
            text = {(True, False): "**You fooled it.** The AI is wrong and the light stayed off.", (True, True): "**Caught.** The AI is wrong, and the light warned you.",
                    (False, True): "**False alarm.** The AI is right, but the light came on.", (False, False): "**All good.** The AI is right and the light is off."}[(wrong, on)]
            st.markdown(f"Right answer: **{CLASSES[name][truth]}**")
            st.markdown(text)
            tries = st.session_state.setdefault("tries", {})
            tries[(name, number, kind if level else "", level)] = (wrong, on)
            total = lambda w, o: sum(v == (w, o) for v in tries.values())
            st.caption(f"Your tries so far: fooled {total(True, False)}, caught {total(True, True)}, false alarms {total(False, True)}, all good {total(False, False)}")


def doctor():
    st.title("Draft report and doctor's decision")
    st.write("How the AI would fit into real work: it only drafts. If the light is on it stays silent, and nothing is final until a doctor decides.")
    name = pick()
    left, right = st.columns((1, 1.5), gap="large")
    with left:
        name, number, kind, level = choose(name)
        shown, judged, _, notes, facts = look_at(name, number, kind, level)
        show_input(name, shown)
        st.caption("Made-up details only. Never type a real patient's name or data.")
        age = st.number_input("Age (made up)", 0, 120, 4 if name == "xray" else 52, key=f"age_{name}")
        reason = st.text_input("Reason for the test (made up)", "Cough for one week" if name == "xray" else "Check-up", key=f"reason_{name}")
    case = report.Case(name, f"Example {number + 1}", CLASSES[name][judged["answer"]], judged["confidence"], judged["light_on"], report.checks(judged, notes),
                       {"Age": age, "Reason for the test": reason, "Damage added": f"{WORDS[kind]}, level {level}" if level else "none"}, notes, facts,
                       report.trace_uri(around_beat(shown), ecg.FS / 2) if name == "ecg" else report.image_uri(shown))
    if st.session_state.get("signed", (case,))[0] != case:
        del st.session_state["signed"]  # an approval counts only for exactly this case
    this = f"{name}_{number}_{kind}_{level}"  # new keys for a new case, so nothing written about the last one stays
    with right:
        with st.form("review"):
            options = ["own reading"] if case.light_on else list(report.DECISIONS)
            who = st.text_input("Doctor's name (for this demo)", key="doctor")
            decision = st.radio("Decision", options, format_func=lambda d: {"agree": "I agree with the AI", "disagree": "I disagree with the AI", "own reading": "I give my own reading"}[d], index=None, horizontal=True, key=f"decision_{this}")
            words = st.text_area("Doctor's own words", key=f"words_{this}")
            sent = st.form_submit_button("Approve the report", type="primary")
        if sent:
            st.session_state.pop("signed", None)
            try:
                st.session_state["signed"] = (case, report.review(case, who, decision, words, datetime.now().strftime("%Y-%m-%d %H:%M")))
            except ValueError as error:
                st.error(str(error))
        page = report.to_html(st.session_state.get("signed", (case, case))[1])
        st.html(page)
        st.download_button("Save this report", page, f"report_{name}_{number + 1}.html", "text/html", on_click="ignore")


def tools():
    st.title("What a computer does to a picture")
    st.write("Simple image tools, without any AI. They are the building blocks that came before networks like ours.")
    name = pick()
    left, right = st.columns((1, 2.6), gap="large")
    with left:
        name, number, kind, level = choose(name)
    shown, *_ = look_at(name, number, kind, level)
    with right:
        if name == "ecg":
            st.caption("Before")
            st.altair_chart(trace(shown), width="stretch")
            st.caption("After a 0.5 to 40 Hz filter, which removes drift and much of the hum")
            st.altair_chart(trace(ecg.filter_ecg(shown)), width="stretch")
            return
        limit, dark = cv2.threshold(shown, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        views = {"Original": shown, "Noise removed (median filter)": cv2.medianBlur(shown, 5), "Contrast boosted (CLAHE)": cv2.createCLAHE(3.0, (8, 8)).apply(shown),
                 "Edges (Canny)": cv2.Canny(cv2.GaussianBlur(shown, (5, 5), 0), 40, 110), f"Split by brightness at {limit:.0f} (Otsu)": dark}
        cells = st.columns(3)
        for i, (title, image) in enumerate(views.items()):
            cells[i % 3].image(image, caption=title, width="stretch")


def results():
    st.title("How well does the light work?")
    path = ROOT / "results/results.json"
    if not path.exists():
        st.info("The results file is not there yet.")
        return
    r = json.loads(path.read_text(encoding="utf-8"))
    st.write("Measured on test data that the AIs had never seen. The rules were fixed before the test.")
    rows = []
    for k, title in SHORT.items():
        m, a = r[k]["main"]["gated"], r[k]["scores"]["gated"]["alarm"]
        rows.append({"Input": title, "AI right, clean inputs": f"{r[k]['accuracy']['clean']:.0%}", "AI right, damaged inputs": f"{r[k]['accuracy']['damaged']:.0%}",
                     "Mistakes the light caught": f"{a['mistakes_caught']:.0%}", "Light on": f"{a['flagged']:.0%}", "False alarms, clean inputs": f"{a['false_alarms_clean']:.0%}", "False alarms, damaged inputs": f"{a['false_alarms_damaged']:.0%}",
                     "Same share, with quality": f"{r[k]['scores']['gated']['caught_when_flagging']['20']:.0%}", "Same share, confidence only": f"{r[k]['scores']['calibrated']['caught_when_flagging']['20']:.0%}", "Quality check": m["verdict"]})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Mistakes caught: on a mix of half clean and half damaged inputs. Same share: mistakes caught when the light may flag exactly 20 % of the inputs, which is the fair comparison. "
               "The last column holds for the five AIs tested. On X-ray and CT the gain came only from pixel noise. A second round with new data and 100 newly trained AIs did not repeat it: there the check harmed on X-ray and CT. So do not take the light in this app as proof that a quality check helps.")
    picture = ROOT / "paper/figures/main_result.png"
    if picture.exists():
        st.image(str(picture), width=760)


st.markdown(f"<style>{report.CARD_STYLE}</style>", unsafe_allow_html=True)
pages = [st.Page(fool, title="Fool the AI", icon=":material/sports_esports:", default=True), st.Page(doctor, title="Report and doctor", icon=":material/assignment:"),
         st.Page(tools, title="Image tools", icon=":material/tune:"), st.Page(results, title="Results", icon=":material/monitoring:")]
page = st.navigation(pages, position="top")
st.markdown(f'<div class="banner">{report.BANNER}</div>', unsafe_allow_html=True)
if not all((ROOT / "app" / f).exists() for f in ("examples.npz", "settings.json")) or not (ROOT / "models").exists():
    st.error("The app's data pack or the trained models are missing. See the README.")
    st.stop()
page.run()
st.divider()
st.caption(report.NOTICE)
st.caption("Examples: X-rays from Kermany et al. 2018 via MedMNIST (CC BY 4.0), ultrasound from BUS-BRA (CC BY 4.0), ECG from the MIT-BIH databases on PhysioNet (ODC-By). "
           "CT examples, if you made them, come from LiTS via MedMNIST and stay on this computer. Resized; damage added by this app.")
