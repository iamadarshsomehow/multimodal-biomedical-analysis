"""Simulate the planned ECG amplifier on two real recordings (runs on the laptop, needs internet once).

Uses only training and validation records of MIT-BIH, never test records. Writes results/ecg_circuit.json
and the figure ecg_circuit. This is a simulation: nothing has been built.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warnlight import ecg, front_end as fe, look  # noqa: E402
from warnlight.look import plt  # noqa: E402

RECORDS = {"119": "training", "223": "validation"}
HUM_MV = 0.1  # mains hum added at the electrodes, as an example
STORE = ROOT / "data/ecg_examples.npz"


def recordings():
    if not STORE.exists():
        import wfdb

        out = {}
        for r in RECORDS:
            assert int(r) not in ecg.TEST
            rec = wfdb.read_record(f"physionet://mitdb/latest/{r}", layout="uniform", channel_names=["MLII"])
            ann = wfdb.read_annotations(f"physionet://mitdb/latest/{r}.atr")
            out[f"sig_{r}"] = np.asarray(rec.signals.values)[:, 0].astype(np.float32)
            out[f"beat_{r}"] = np.array([s for s, c in zip(ann.sample, ann.symbol) if ecg.beat_group(c)])
        STORE.parent.mkdir(exist_ok=True)
        np.savez_compressed(STORE, **out)
    return np.load(STORE)


def detection(sig, beats):
    return ecg.match_beats(beats, ecg.detect_beats(sig))


def main():
    f = np.geomspace(0.05, 500, 4000)
    designs = {"datasheet": fe.DATASHEET, "ours": fe.LOW}
    report = {"status": "simulated, not built", "fault_current_ua": fe.fault_current_ua(fe.SUPPLY), "fault_current_5v_ua": fe.fault_current_ua(5), "designs": {}, "records": {}}
    for name, stage in designs.items():
        size, gain = np.abs(fe.response(f, stage)), fe.AMPLIFIER_GAIN * stage["gain"]
        pass_band = f[size >= size.max() / np.sqrt(2)]
        report["designs"][name] = {
            "gain": gain, "low_corner_hz": pass_band[0], "high_corner_hz": pass_band[-1],
            "at_50_hz_relative_to_10_hz": float(np.abs(fe.response([50.0], stage))[0] / np.abs(fe.response([10.0], stage))[0]),
            "converters": {k: {"step_uv": fe.step_uv(c, gain), "low_mv": fe.limits_mv(c, gain)[0], "high_mv": fe.limits_mv(c, gain)[1]} for k, c in fe.CONVERTERS.items()},
        }
    z = recordings()
    for r, part in RECORDS.items():
        sig, beats = z[f"sig_{r}"].astype(float), z[f"beat_{r}"]
        t = np.arange(len(sig)) / ecg.FS
        row = {"part": part, "beats": len(beats), "before": detection(sig, beats)}
        for design, stage in designs.items():
            volts = fe.amplify(sig + HUM_MV * np.sin(2 * np.pi * 50 * t), ecg.FS, stage) / 1000
            for name, c in fe.CONVERTERS.items():
                seen = fe.to_millivolts(fe.convert(volts, c), c, fe.AMPLIFIER_GAIN * stage["gain"])
                mid = volts + fe.SUPPLY / 2
                row[f"{design}, {name}"] = {"detection": detection(seen, beats), "clipped_share": float(np.mean((mid <= c["low"]) | (mid >= c["high"])))}
                if r == "119" and name == "nano":
                    keep = {**(keep if design == "ours" else {"electrodes": sig}), design: seen}
        report["records"][r] = row
    clean = lambda x: {k: clean(v) for k, v in x.items()} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, (list, tuple)) else round(float(x), 5) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, np.integer) else x
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/ecg_circuit.json").write_text(json.dumps(clean(report), indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(clean(report), indent=1))

    fig, (left, right) = plt.subplots(1, 2, figsize=(look.WIDTH, 2.9), width_ratios=(1, 1.5), layout="constrained")
    for (name, stage), colour in zip(designs.items(), (look.GREY, look.BLUE)):
        left.semilogx(f, 20 * np.log10(np.abs(fe.response(f, stage))), color=colour)
    left.text(2, 62.5, "Datasheet: gain 1100", color=look.SOFT, fontsize=7, ha="center")
    left.text(4, 47, "Ours: gain 400", color=look.SOFT, fontsize=7, ha="center")
    left.axvline(50, color=look.SOFT, lw=1, ls=(0, (6, 4)))
    left.text(60, 8, "50 Hz\nmains", color=look.SOFT, fontsize=7)
    left.set(title="Gain of the simulated circuit", xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(0, 68), xticks=[0.1, 1, 10, 100], xticklabels=["0.1", "1", "10", "100"])
    s = slice(3 * 360, 9 * 360)
    t = np.arange(6 * 360) / 360
    rows = (("electrodes", "Recording 119 at the electrodes", look.GREY, 10), ("datasheet", "Datasheet gain: tall beats are cut flat", look.ORANGE, 5), ("ours", "Our lower gain: beats keep their shape", look.BLUE, 0))
    for name, words, colour, shift in rows:
        right.plot(t, keep[name][s] - np.median(keep[name]) + shift, color=colour, lw=1.2)
        right.text(0, shift + 2.7, words, color=look.SOFT, fontsize=7)
    right.set(title="Six seconds of a real heartbeat", xlabel="Time (s)", ylabel="mV (traces shifted)", ylim=(-2.5, 14))
    look.save(fig, ROOT / "paper/figures", "ecg_circuit")


if __name__ == "__main__":
    main()
