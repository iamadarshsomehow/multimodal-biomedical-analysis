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
    size = np.abs(fe.response(f))
    pass_band = f[size >= size.max() / np.sqrt(2)]
    report = {
        "status": "simulated, not built", "gain": fe.GAIN, "low_corner_hz": pass_band[0], "high_corner_hz": pass_band[-1],
        "at_50_hz_relative_to_10_hz": float(np.abs(fe.response([50.0]))[0] / np.abs(fe.response([10.0]))[0]),
        "fault_current_ua": fe.fault_current_ua(fe.SUPPLY),
        "converters": {k: {"step_uv": fe.step_uv(c), "low_mv": fe.limits_mv(c)[0], "high_mv": fe.limits_mv(c)[1]} for k, c in fe.CONVERTERS.items()},
        "records": {},
    }
    z = recordings()
    t = None
    for r, part in RECORDS.items():
        sig, beats = z[f"sig_{r}"].astype(float), z[f"beat_{r}"]
        t = np.arange(len(sig)) / ecg.FS
        volts = fe.amplify(sig + HUM_MV * np.sin(2 * np.pi * 50 * t), ecg.FS) / 1000
        row = {"part": part, "beats": len(beats), "before": detection(sig, beats)}
        for name, c in fe.CONVERTERS.items():
            seen = fe.to_millivolts(fe.convert(volts, c), c)
            mid = volts + fe.SUPPLY / 2
            row[name] = {"detection": detection(seen, beats), "clipped_share": float(np.mean((mid <= c["low"]) | (mid >= c["high"])))}
            if name == "uno":
                shown = seen
        a, b = ecg.filter_ecg(sig), ecg.filter_ecg(shown)
        lags = np.arange(0, 40)
        row["delay_ms"] = float(lags[np.argmax([np.corrcoef(a[: -40], b[k : len(b) - 40 + k])[0, 1] for k in lags])] / ecg.FS * 1000)
        report["records"][r] = row
        if r == "119":
            keep = (sig, shown)
    clean = lambda x: {k: clean(v) for k, v in x.items()} if isinstance(x, dict) else [clean(v) for v in x] if isinstance(x, (list, tuple)) else round(float(x), 5) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, np.integer) else x
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/ecg_circuit.json").write_text(json.dumps(clean(report), indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(clean(report), indent=1))

    fig, (left, right) = plt.subplots(1, 2, figsize=(look.WIDTH, 2.3), width_ratios=(1, 1.5), layout="constrained")
    left.semilogx(f, 20 * np.log10(size), color=look.BLUE)
    left.axvline(50, color=look.SOFT, lw=1, ls=(0, (6, 4)))
    left.text(56, 57, "50 Hz\nmains", color=look.SOFT, fontsize=7, va="top")
    left.set(title="Gain of the simulated circuit", xlabel="Frequency (Hz)", ylabel="Gain (dB)", ylim=(0, 65), xticks=[0.1, 1, 10, 100], xticklabels=["0.1", "1", "10", "100"])
    s = slice(3 * 360, 9 * 360)
    right.plot(t[s] - 3, keep[0][s] - np.median(keep[0]) + 3.2, color=look.GREY)
    right.plot(t[s] - 3, keep[1][s], color=look.BLUE)
    right.text(0, 6.5, "Recording 119 at the electrodes", color=look.SOFT, fontsize=7)
    right.text(0, 1.85, "After the circuit and a 10-bit converter", color=look.SOFT, fontsize=7)
    right.set(title="Six seconds of a real heartbeat", xlabel="Time (s)", ylabel="mV (upper trace shifted)", ylim=(-2.4, 7.2))
    look.save(fig, ROOT / "paper/figures", "ecg_circuit")


if __name__ == "__main__":
    main()
