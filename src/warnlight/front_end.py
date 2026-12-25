"""The planned ECG amplifier, simulated. Designed on paper and never built or tested on a person.

The circuit is the "cardiac monitor" of the Analog Devices AD8232 datasheet, Rev. A, Figure 66. Its second
stage (DATASHEET) clips tall heartbeats, so ours (LOW) has a lower gain with the same filter. Signals are in millivolts at the electrodes and volts at the converter.
"""
import numpy as np

AMPLIFIER_GAIN = 100  # fixed inside the chip
HIGH = {"r": 10e6, "r_comp": 1.4e6, "c": 0.33e-6}  # two-pole high-pass, Figure 56 of the datasheet
# second stage: Sallen-Key low-pass
DATASHEET = {"r": 1e6, "c_feedback": 1.5e-9, "c_ground": 10e-9, "gain": 1 + 1e6 / 100e3}
LOW = {"r": 1.1e6, "c_feedback": 2.2e-9, "c_ground": 5.6e-9, "gain": 1 + 300e3 / 100e3}
GAIN = AMPLIFIER_GAIN * LOW["gain"]
SUPPLY = 3.3
SERIES = {"LA": 180e3, "RA": 180e3, "RL": 360e3}  # resistor between each electrode and the chip, in ohms

# usable input range in volts. ESP32: the range its datasheet gives for the highest attenuation; the ESP32
# only sends data in our design, and is kept here to show why it does not do the measuring
CONVERTERS = {
    "nano": {"bits": 10, "reference": 3.3, "low": 0.0, "high": 3.3},
    "esp32": {"bits": 12, "reference": 3.3, "low": 0.15, "high": 2.45},
}


def high_pass(f):
    """Amplifier with its offset-blocking feedback: gain 100 above about 0.5 Hz, none for a steady offset."""
    s = 2j * np.pi * np.asarray(f, float)
    r, shunt = HIGH["r"], HIGH["r_comp"] + 1 / (s * HIGH["c"])
    node = 1 / (2 + r / shunt)  # voltage between the two 10 M resistors, per volt of output
    feedback = node / (s * HIGH["c"] * r)  # integrator
    return AMPLIFIER_GAIN / (1 + AMPLIFIER_GAIN * feedback)


def low_pass(f, stage=LOW):
    s = 2j * np.pi * np.asarray(f, float)
    r, c1, c2, g = stage["r"], stage["c_feedback"], stage["c_ground"], stage["gain"]
    return g / (1 + s * r * (2 * c2 + c1 * (1 - g)) + (s * r) ** 2 * c1 * c2)


def response(f, stage=LOW):
    return high_pass(f) * low_pass(f, stage)


def amplify(signal, rate, stage=LOW):
    """Pass a signal through the circuit. The ends are padded with 10 s of their own value."""
    x = np.asarray(signal, float)
    pad = int(10 * rate)
    x = np.pad(x, pad, mode="edge")
    f = np.fft.rfftfreq(len(x), 1 / rate)
    h = np.zeros(len(f), complex)
    h[1:] = response(f[1:], stage)
    return np.fft.irfft(np.fft.rfft(x) * h, len(x))[pad:-pad]


def convert(volts, converter):
    """Centre on half the supply, clip to the usable range, and round to whole steps."""
    v = np.clip(np.asarray(volts) + SUPPLY / 2, converter["low"], converter["high"])
    top = 2 ** converter["bits"]
    return np.minimum(np.floor(v / converter["reference"] * top), top - 1).astype(int)


def to_millivolts(reading, converter, gain=GAIN):
    volts = (np.asarray(reading) + 0.5) / 2 ** converter["bits"] * converter["reference"] - SUPPLY / 2
    return volts / gain * 1000


def step_uv(converter, gain=GAIN):
    """Size of one converter step, as microvolts at the electrodes."""
    return converter["reference"] / 2 ** converter["bits"] / gain * 1e6


def limits_mv(converter, gain=GAIN):
    """Smallest and largest signal at the electrodes that is not clipped."""
    return tuple((converter[k] - SUPPLY / 2) / gain * 1000 for k in ("low", "high"))


def fault_current_ua(supply):
    """Largest steady current between any two electrodes if the chip puts the full supply across them."""
    r = sorted(SERIES.values())
    return supply / (r[0] + r[1]) * 1e6


# ---- theory, tolerances, noise and hum ----------------------------------------------------------------------------------
BOLTZMANN, BODY_K = 1.380649e-23, 310
AMPLIFIER_NOISE_PP = 14e-6  # AD8232 datasheet, Table 1: 0.5 to 40 Hz, at the input
OP_AMP_NOISE_PP = 8e-6  # the same table, second stage
CMRR_DB, INPUT_FARAD = 80, 15e-12  # the lowest value of the same table, and the common-mode input capacitance
PEAKS = 6.6  # peak-to-peak size of random noise in units of its spread


def high_pass_theory():
    """Natural frequency (Hz) and damping of the high-pass, from its second-order denominator."""
    r, rc, c, a = HIGH["r"], HIGH["r_comp"], HIGH["c"], AMPLIFIER_GAIN
    w0 = np.sqrt(a / (r * (r + 2 * rc))) / c
    return w0 / (2 * np.pi), (2 * r + a * rc) / (r * (r + 2 * rc) * c) / (2 * w0)


def low_pass_theory(stage=LOW):
    """Natural frequency (Hz) and Q of the Sallen-Key stage."""
    r, c1, c2, g = stage["r"], stage["c_feedback"], stage["c_ground"], stage["gain"]
    return 1 / (2 * np.pi * r * np.sqrt(c1 * c2)), np.sqrt(c1 * c2) / (2 * c2 + c1 * (1 - g))


def parts(stage=LOW):
    """Every part that sets the response, on its own, so that each can miss its value."""
    return {"r1": HIGH["r"], "r2": HIGH["r"], "r_comp": HIGH["r_comp"], "c1": HIGH["c"], "c2": HIGH["c"],
            "r3": stage["r"], "r4": stage["r"], "c3": stage["c_feedback"], "c4": stage["c_ground"], "r_top": (stage["gain"] - 1) * 100e3, "r_bottom": 100e3}


def response_of(p, f):
    """The whole circuit with separate values for all parts."""
    s = 2j * np.pi * np.asarray(f, float)
    node = 1 / (1 + p["r2"] / p["r1"] + p["r2"] / (p["r_comp"] + 1 / (s * p["c2"])))
    high = AMPLIFIER_GAIN / (1 + AMPLIFIER_GAIN * node / (s * p["c1"] * p["r1"]))
    g = 1 + p["r_top"] / p["r_bottom"]
    return high * g / (1 + s * (p["c4"] * (p["r3"] + p["r4"]) + p["r3"] * p["c3"] * (1 - g)) + s**2 * p["r3"] * p["r4"] * p["c3"] * p["c4"])


def tolerance(boards, resistor=0.01, capacitor=0.10, stage=LOW, seed=2026):
    """Many imagined boards whose parts miss their values by up to the given share, all misses equally likely."""
    rng, f = np.random.default_rng(seed), np.geomspace(0.1, 200, 6000)
    out = {"gain_10_hz": [], "low_corner_hz": [], "high_corner_hz": [], "at_50_hz": []}
    for _ in range(boards):
        p = {k: v * (1 + rng.uniform(-1, 1) * (resistor if k[0] == "r" else capacitor)) for k, v in parts(stage).items()}
        size = np.abs(response_of(p, f))
        ten, fifty = np.abs(response_of(p, [10.0, 50.0]))
        inside = np.nonzero(size >= ten / np.sqrt(2))[0]
        for k, v in zip(out, (ten, f[inside[0]], f[inside[-1]], fifty / ten)):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def noise_uv(converter=CONVERTERS["nano"], gain=GAIN, band=43.4):
    """Random noise as microvolts (spread) at the electrodes, by source. The electrodes' own noise is not included."""
    n = {"chip": AMPLIFIER_NOISE_PP / PEAKS * 1e6, "resistors": np.sqrt(4 * BOLTZMANN * BODY_K * (SERIES["LA"] + SERIES["RA"]) * band) * 1e6,
         "second stage": OP_AMP_NOISE_PP / PEAKS / AMPLIFIER_GAIN * 1e6, "converter": step_uv(converter, gain) / np.sqrt(12)}
    return n | {"total": np.sqrt(sum(v**2 for v in n.values()))}


def common_mode_uv(body_mv, mismatch_ohm, f=50):
    """Hum that both electrodes share, as the false signal it leaves between them: through the chip's limited
    rejection, and through unequal electrode resistances working against the input capacitance."""
    return {"chip": body_mv * 1e3 / 10 ** (CMRR_DB / 20), "mismatch": body_mv * 1e3 * 2 * np.pi * f * mismatch_ohm * INPUT_FARAD}


def notch_design(hum=50, width=5, rate=360):
    """Second-order digital filter with a zero at the mains frequency. width is its 3 dB width in Hz."""
    w, edge = 2 * np.pi * hum / rate, np.tan(np.pi * width / rate)
    b = 1 / (1 + edge)
    return b * np.array([1, -2 * np.cos(w), 1]), np.array([1, -2 * b * np.cos(w), 2 * b - 1])


def notch(signal, **design):
    """The filter as a device would run it: forwards only, started at the first reading."""
    from scipy.signal import lfilter, lfilter_zi

    b, a = notch_design(**design)
    x = np.asarray(signal, float)
    return lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])[0]


def undo_delay(signal, rate, stage=LOW, with_notch=True):
    """Put slow and fast parts of a beat back in step: every frequency is moved back by the phase that the designed
    circuit (and the 50 Hz filter) gave it. Sizes stay as they are. It works on stored signal, not reading by reading."""
    from scipy.signal import freqz

    x = np.asarray(signal, float)
    pad = int(10 * rate)
    x = np.pad(x, pad, mode="edge")
    f = np.fft.rfftfreq(len(x), 1 / rate)
    h = np.ones(len(f), complex)
    h[1:] = response(f[1:], stage)
    if with_notch:
        h = h * freqz(*notch_design(rate=rate), f, fs=rate)[1]
    size = np.abs(h)
    turn = np.where(size > 1e-9, np.conj(h) / np.maximum(size, 1e-9), 1)
    return np.fft.irfft(np.fft.rfft(x) * turn, len(x))[pad:-pad]
