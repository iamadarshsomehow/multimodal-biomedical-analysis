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
