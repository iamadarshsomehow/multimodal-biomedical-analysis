"""PTB-XL recordings of round two: 12 leads, 10 seconds, stored at 360 samples per second in steps of 5 microvolts.

Signals are arrays [lead, sample] in millivolts. Damage follows ecg.py, scaled for each lead.
"""
import numpy as np
from scipy.signal import resample_poly

from . import ecg
from .ecg import FS, STEPS_PER_MV

SAMPLES = 10 * FS
GAP_SECONDS = (1, 2, 3, 4, 5)
LEAD_II = 1


def to_360(x):
    """From 500 to 360 samples per second, in recorder steps."""
    level = np.median(x, axis=1, keepdims=True)  # taken out first so the ends do not ring
    return np.round((resample_poly(x - level, 18, 25, axis=1) + level) * STEPS_PER_MV).astype(np.int16)


def unit_noises(noises):
    """Noise recordings scaled to power 1, measured on their first 300 seconds as in round one."""
    return {k: v / np.sqrt(ecg.noise_power(v[: 300 * FS])) for k, v in noises.items()}


def beats_of(sig):
    """Beats found by the automatic detector in lead II. With fewer than 3, one mark per half second."""
    beats = ecg.detect_beats(sig[LEAD_II])
    return beats if len(beats) >= 3 else np.arange(FS // 2, SAMPLES - FS // 2, FS // 2)


def damage(sig, kind, level, noises, seed):
    """Damage one recording. Level 0 returns it unchanged. noises come from unit_noises."""
    if level == 0:
        return sig.copy()
    i, k = level - 1, ecg.ECG_KINDS.index(kind)
    if kind == "dropout":  # one gap, in all leads at once
        gap = GAP_SECONDS[i] * FS
        start = np.random.default_rng([seed, k, level]).integers(1, SAMPLES - gap)
        out = sig.copy()
        out[:, start : start + gap] = sig[:, [start]]
    elif kind == "coarse_adc":
        step = 10.0 / 2 ** ecg.ADC_BITS[i]
        out = np.clip(np.floor(sig / step) * step + step / 2, -5 + step / 2, 5 - step / 2)
    else:
        rng = np.random.default_rng([seed, k])  # the same stretch of noise at every level
        if kind == "mains_hum":
            noise = np.sqrt(2) * np.sin(2 * np.pi * 50 * np.arange(SAMPLES) / FS + rng.uniform(0, 2 * np.pi))
        else:
            starts = rng.integers(len(noises[kind]) - SAMPLES, size=len(sig))
            noise = np.stack([noises[kind][s : s + SAMPLES] for s in starts])
        beats = beats_of(sig)
        power = np.array([ecg.signal_power(s, beats) for s in sig])
        out = sig + noise * np.sqrt(power / 10 ** (ecg.SNR_DB[i] / 10))[:, None]
    return np.round(out * STEPS_PER_MV) / STEPS_PER_MV


def window(sig):
    """What the network sees: filtered, 180 samples per second, every lead with mean 0 and spread 1."""
    w = ecg.filter_ecg(sig)[:, ::2]
    return ((w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-3)).astype(np.float16)


def quality(sig):
    """The four measures of round one on all 10 seconds of every lead, in one row of 48 numbers."""
    flat = np.mean(np.diff(sig, axis=1) == 0, axis=1)
    return np.column_stack([ecg.power_measures(sig), flat]).ravel()
