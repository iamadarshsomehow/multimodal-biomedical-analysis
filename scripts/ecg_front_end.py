"""Test the planned ECG front end further, in simulation (runs on the laptop in about three minutes).

Usage: python scripts/ecg_front_end.py PREPARED_DATA_FOLDER     the folder holds ecg.npz; models/ holds the trained networks
Uses the five validation patients of MIT-BIH, never a test patient. Asks how far real parts spread the filter, how
much noise is left, and whether the networks still read heartbeats after the circuit. Writes results/ecg_front_end.json
and four figures. Nothing has been built.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import signal as sg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import ecg, front_end as fe, light, look, models, stream  # noqa: E402
from warnlight.look import plt  # noqa: E402

OUT, HUM_MV, SEED, BOARDS = ROOT / "paper/figures", 0.1, 2026, 2000
SETUPS = {"none": "Recording as it is", "none, hum": "Hum added, no circuit", "datasheet": "Datasheet gain 1100", "ours": "Our gain 400", "ours, notch": "Our gain 400 and 50 Hz filter", "ours, notch, in step": "The same, delays undone", "esp32": "Our gain 400, ESP32 converter"}


def through(sig, setup, rng):
    """One recording in millivolts at the electrodes, as the laptop would receive it."""
    if setup == "none":
        return sig
    t = np.arange(len(sig)) / ecg.FS
    x = sig + HUM_MV * np.sin(2 * np.pi * 50 * t)
    if setup == "none, hum":
        return x
    noise = fe.noise_uv()
    x = x + rng.normal(0, np.hypot(noise["chip"], noise["resistors"]) / 1000, len(x))
    stage, converter = fe.DATASHEET if setup == "datasheet" else fe.LOW, fe.CONVERTERS["esp32" if setup == "esp32" else "nano"]
    seen = fe.to_millivolts(fe.convert(fe.amplify(x, ecg.FS, stage) / 1000, converter), converter, fe.AMPLIFIER_GAIN * stage["gain"])
    if "notch" in setup:
        seen = fe.notch(seen)
    return fe.undo_delay(seen, ecg.FS) if setup.endswith("in step") else seen


def one_record(job):
    folder, r, beats, setup = job
    z = np.load(Path(folder) / "ecg.npz")
    seen = through(z[f"sig_{r}"].astype(float), setup, np.random.default_rng([SEED, r]))
    return ecg.beat_windows(ecg.filter_ecg(seen), beats), ecg.ecg_quality(seen, beats), ecg.match_beats(z[f"beat_{r}"], ecg.detect_beats(seen))


def ai_test(folder, pool):
    """Right answers, answers that stay the same, and how often the light comes on, for every setup."""
    z = np.load(folder / "ecg.npz")
    p = np.load(ROOT / "results/predictions/ecg.npz")
    nets, lights = [], []
    for s in range(5):
        net = models.build("ecg", 3)
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ROOT / f"models/{p['models']}_{s}.pt", map_location="cpu").items()})
        nets.append(net.eval())
        lights.append(light.settings(p["valid_logits"][s] / 1000, p["valid_labels"], p["valid_quality"], p["quality_reference"], "gated"))
    truth, rows = [], {}
    for r in ecg.VALID:
        assert r not in ecg.TEST
        use = np.isin(z[f"group_{r}"], list("NSV"))
        rows[r] = z[f"beat_{r}"][use]
        truth += ["NSV".index(g) for g in z[f"group_{r}"][use]]
    truth, out, answers = np.array(truth), {}, {}
    for setup in SETUPS:
        x, q, missed, false = [], [], 0, 0
        for windows, quality, hits in pool.map(one_record, [(str(folder), r, beats, setup) for r, beats in rows.items()]):
            x.append(windows)
            q.append(quality)
            missed, false = missed + hits["missed"], false + hits["false"]
        x, q = np.concatenate(x), np.concatenate(q)
        with torch.no_grad():
            z_out = np.stack([np.concatenate([n(models.to_input(torch.tensor(x[i : i + 512]))).numpy() for i in range(0, len(x), 512)]) for n in nets])
        a = answers[setup] = z_out.argmax(-1)
        on = [np.mean(light.RULES["gated"](fe_softmax(z_out[s] / k["temperature"]), light.quality_score(k)(q), np.array(k["clean_confidence"]), np.array(k["clean_quality"])) < k["limit"]) for s, k in enumerate(lights)]
        k = lights[0]
        out[setup] = {"accuracy": np.mean(a == truth), "accuracy_by_class": [np.mean(a[:, truth == c] == c) for c in range(3)], "same_answer": np.mean(a == answers["none"]), "light_on": np.mean(on),
                      "poor_quality": np.mean(light.scores.rank(light.quality_score(k)(q), np.array(k["clean_quality"])) <= light.scores.GATE), "missed_beats": missed, "false_beats": false}
        print(setup, {k: np.round(v, 4) for k, v in out[setup].items()}, flush=True)
    return {"beats": len(truth), "patients": len(rows), "by_class": np.bincount(truth).tolist(), "setups": out}


def fe_softmax(z):
    return light.scores.softmax(z).max(-1)


def link_test(lost=0.01):
    """An hour of packets with a random share lost: does every lost reading keep its place and force the light on?"""
    rng = np.random.default_rng(SEED)
    count = 3600 * ecg.FS // stream.READINGS
    arrive = rng.random(count) >= lost
    arrive[0] = arrive[-1] = True
    data = b"".join(stream.pack(n, 0, [n % 1024] * stream.READINGS) for n in range(count) if arrive[n])
    signal, good = stream.assemble(stream.unpack(data))
    beats = np.arange(ecg.FS, len(signal) - ecg.FS, ecg.FS * 60 // 75)  # 75 beats a minute
    return {"packets": count, "lost": int((~arrive).sum()), "readings_in_place": bool(len(signal) == count * stream.READINGS and np.array_equal(good, np.repeat(arrive, stream.READINGS))),
            "beats_with_forced_light": float(stream.light_forced(good, beats).mean()), "bytes_per_second": stream.SIZE * ecg.FS / stream.READINGS}


def settling(offset_mv=300, wanted_mv=0.1):
    """Seconds until a sudden electrode offset has faded to the wanted size at the input, in the linear model."""
    r, rc, c, a = fe.HIGH["r"], fe.HIGH["r_comp"], fe.HIGH["c"], fe.AMPLIFIER_GAIN
    t = np.linspace(0, 12, 60001)
    _, y = sg.step(([r * c * (r + 2 * rc) * c, 2 * r * c, 0], [r * c * (r + 2 * rc) * c, 2 * r * c + a * rc * c, a]), T=t)
    return float(t[np.nonzero(np.abs(y) * offset_mv > wanted_mv)[0][-1]])


def tidy(x):
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tidy(v) for v in x]
    return round(float(x), 5) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, np.integer) else x


def draw_tolerance(spread):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(look.WIDTH, 2.3), width_ratios=(1.5, 1, 1), layout="constrained")
    f, rng = np.geomspace(0.05, 500, 400), np.random.default_rng(SEED)
    for _ in range(60):
        p = {k: v * (1 + rng.uniform(-1, 1) * (0.01 if k[0] == "r" else 0.10)) for k, v in fe.parts().items()}
        a.semilogx(f, 20 * np.log10(np.abs(fe.response_of(p, f))), color=look.BLUE, lw=0.5, alpha=0.25)
    a.semilogx(f, 20 * np.log10(np.abs(fe.response(f))), color=look.INK, lw=1.2)
    a.set(title="60 imagined boards", xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(0, 58), xticks=[0.1, 1, 10, 100], xticklabels=["0.1", "1", "10", "100"])
    for ax, k, title in ((b, "low_corner_hz", "Lower corner (Hz)"), (c, "high_corner_hz", "Upper corner (Hz)")):
        ax.hist(spread[k], bins=18, color=look.BLUE)
        ax.set(title=title, yticks=[])
        ax.grid(axis="y", visible=False)
    look.save(fig, OUT, "ecg_tolerance")


def draw_notch(sig):
    f = np.geomspace(1, 170, 2000)
    b, a = fe.notch_design()
    n = np.abs(sg.freqz(b, a, f, fs=ecg.FS)[1])
    fig, axes = plt.subplots(1, 2, figsize=(look.WIDTH, 2.6), width_ratios=(1, 1.5), layout="constrained")
    circuit = np.abs(fe.response(f)) / np.abs(fe.response([10.0]))
    for y, colour, words in ((circuit, look.GREY, "circuit"), (circuit * n, look.BLUE, "circuit and 50 Hz filter")):
        axes[0].semilogx(f, 20 * np.log10(np.maximum(y, 1e-4)), color=colour, label=words)
    axes[0].set(title="Response", xlabel="Frequency (Hz)", ylabel="dB, against 10 Hz", ylim=(-45, 5), xticks=[1, 10, 100], xticklabels=["1", "10", "100"])
    axes[0].legend(loc="lower left")
    s, t = slice(60 * 360, 63 * 360), np.arange(3 * 360) / 360
    for setup, colour, shift, words in (("none", look.GREY, 7.2, "at the electrodes, before hum"), ("ours", look.ORANGE, 3.6, "after the circuit, 0.1 mV of hum added"), ("ours, notch", look.BLUE, 0, "after the 50 Hz filter")):
        y = through(sig, setup, np.random.default_rng(SEED))[s]
        axes[1].plot(t, y - np.median(y) + shift, color=colour, lw=1)
        axes[1].text(3.05, shift - 1.2, words, color=look.SOFT, fontsize=7, ha="right")
    axes[1].set(title="Three seconds of recording 223", xlabel="Time (s)", ylabel="mV (traces shifted)", yticks=[0, 1, 2], ylim=(-1.9, None))
    look.save(fig, OUT, "ecg_notch")


def draw_chain(sig):
    """The same three seconds at five places between the skin and the network."""
    t = np.arange(len(sig)) / ecg.FS
    skin = sig + 150 + 0.4 * np.sin(2 * np.pi * 0.15 * t) + HUM_MV * np.sin(2 * np.pi * 50 * t)
    volts = fe.amplify(skin, ecg.FS) / 1000 + fe.SUPPLY / 2
    counts = fe.convert(volts - fe.SUPPLY / 2, fe.CONVERTERS["nano"])
    clean = fe.notch(fe.to_millivolts(counts, fe.CONVERTERS["nano"]))
    ready = ecg.filter_ecg(clean)
    rows = ((skin, "1. At the electrodes (mV): tiny beats on a large offset, drift and hum", look.GREY), (volts, "2. After the amplifier (V): no offset, less drift, 400 times larger", look.ORANGE), (counts, "3. Readings of the converter (0 to 1023)", look.ORANGE),
            (clean, "4. On the laptop after the 50 Hz filter (mV)", look.BLUE), (ready, "5. After the 0.5 to 40 Hz filter, as the network sees it (mV)", look.BLUE))
    s = slice(60 * 360, 63 * 360)
    fig, axes = plt.subplots(5, 1, figsize=(look.WIDTH, 5.6), sharex=True, layout="constrained")
    for ax, (y, words, colour) in zip(axes, rows):
        ax.plot(np.arange(3 * 360) / 360, y[s], color=colour, lw=1.1)
        ax.set_title(words, fontsize=7.5)
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[-1].set_xlabel("Time (s)")
    look.save(fig, OUT, "ecg_chain")


def draw_ai(r):
    names = list(SETUPS)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(look.WIDTH, 2.5), sharey=True, layout="constrained")
    get = (lambda s: s["accuracy"], lambda s: s["accuracy_by_class"][2], lambda s: s["poor_quality"])
    for ax, value, title in zip(axes, get, ("Right answers (%)", "V beats found (%)", "Called poor (%)")):
        for i, n in enumerate(names):
            v = 100 * value(r["setups"][n])
            ax.barh(i, v, height=0.6, color=look.BLUE if n.startswith("ours") else look.GREY)
            ax.text(v + 1.5, i, f"{v:.1f}", va="center", fontsize=7, color=look.INK)
        ax.set(title=title, yticks=range(len(names)), yticklabels=[SETUPS[n] for n in names], xlim=(0, 118), xticks=(0, 50, 100))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=look.INK)
    look.save(fig, OUT, "ecg_ai")


def main(folder):
    with ProcessPoolExecutor(5) as pool:
        ai = ai_test(folder, pool)
    spread = fe.tolerance(BOARDS)
    low, high = fe.high_pass_theory(), fe.low_pass_theory()
    b, a = fe.notch_design()
    out = {"status": "simulated, not built", "theory": {"high_pass_hz": low[0], "damping": low[1], "low_pass_hz": high[0], "q": high[1], "settling_s": settling()},
           "tolerance": {"boards": BOARDS} | {k: {"low": np.percentile(v, 2.5), "middle": np.median(v), "high": np.percentile(v, 97.5)} for k, v in spread.items()},
           "noise_uv": fe.noise_uv(), "common_mode_uv": fe.common_mode_uv(100, 20e3), "notch": {"b": b, "a": a, "hum_after_circuit": np.abs(fe.response([50.0]))[0] / np.abs(fe.response([10.0]))[0]}, "link": link_test(), "ai": ai}
    (ROOT / "results/ecg_front_end.json").write_text(json.dumps(tidy(out), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(tidy({k: v for k, v in out.items() if k != "ai"})))
    sig = np.load(folder / "ecg.npz")["sig_223"].astype(float)
    draw_tolerance(spread), draw_notch(sig), draw_chain(sig), draw_ai(out["ai"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
