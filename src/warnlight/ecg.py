"""MIT-BIH heartbeats: patient groups, filtering, damage, beat windows and quality measures.

Signals are lead MLII in millivolts at 360 samples per second.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

FS = 360
WINDOW = 540  # 3 s around the beat after halving the rate to 180 Hz, so neighbouring beats are visible
QUALITY_SECONDS = 10
STEPS_PER_MV = 200  # MIT-BIH recordings are stored in steps of 5 microvolts, 2,048 steps in all

# Inter-patient split of de Chazal et al. (2004). Record 201 is left out of training because it is
# the same man as test record 202 (stated in the PhysioNet documentation).
VALID = (114, 122, 205, 220, 223)
TRAIN = (101, 106, 108, 109, 112, 115, 116, 118, 119, 124, 203, 207, 208, 209, 215, 230)
TEST = (100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234)

# ANSI/AAMI EC57 beat groups
_GROUPS = {"N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ"}

SNR_DB = (24, 18, 12, 6, 0)
DROPOUT_SHARE = (0.05, 0.10, 0.20, 0.30, 0.50)
ADC_BITS = (8, 7, 6, 5, 4)
RECORDED_NOISE = {"baseline_wander": "bw", "muscle": "ma", "electrode_motion": "em"}  # NSTDB record names
ECG_KINDS = ("baseline_wander", "muscle", "electrode_motion", "mains_hum", "dropout", "coarse_adc")
ECG_MEASURES = ("drift", "high_frequency", "spikiness", "flat")


def beat_group(symbol):
    """AAMI group of an annotation symbol, or None if it does not mark a beat."""
    return next((g for g, symbols in _GROUPS.items() if symbol in symbols), None)


def _trimmed_mean(x, share=0.05):
    x = np.sort(x)
    k = int(share * len(x))
    return x[k : len(x) - k].mean()


def signal_power(sig, beats):
    """Power used by PhysioNet's nst tool: (typical QRS height)^2 / 8, height taken within 50 ms of the beat."""
    half = int(0.05 * FS)
    beats = np.asarray(beats)
    beats = beats[(beats >= half) & (beats < len(sig) - half)]
    around = sig[beats[:, None] + np.arange(-half, half + 1)]
    return _trimmed_mean(np.ptp(around, axis=1)) ** 2 / 8


def noise_power(noise):
    """Square of the typical RMS over one-second pieces, each measured about its own mean."""
    pieces = noise[: len(noise) // FS * FS].reshape(-1, FS)
    return _trimmed_mean(pieces.std(axis=1)) ** 2


def scale_noise(sig, beats, noise, snr_db):
    """Noise rescaled to the requested ratio in decibels, as PhysioNet's nst tool does: strengths are taken
    from the first 300 beats and the first 300 seconds of noise. nst uses normal beats only; we use any."""
    ratio = signal_power(sig, beats[:300]) / noise_power(noise[: 300 * FS])
    return noise * np.sqrt(ratio / 10 ** (snr_db / 10))


def _dropout(sig, share, rng):
    """Hold the signal flat in one-second gaps that together cover the requested share."""
    out = sig.copy()
    seconds = len(sig) // FS
    for s in rng.choice(seconds, int(round(share * seconds)), replace=False):
        out[s * FS : (s + 1) * FS] = sig[s * FS]
    return out


def damage_ecg(sig, beats, kind, level, noises, seed):
    """Damage a whole record. Level 0 returns it unchanged; levels run from 1 to 5.

    The result is stored in the recorder's own steps and range. Without this, a quality measure could
    recognise damage by its number format alone.
    """
    if level == 0:
        return sig.copy()
    return np.clip(np.round(_damage(sig, beats, kind, level, noises, seed) * STEPS_PER_MV), -1024, 1023) / STEPS_PER_MV


def _damage(sig, beats, kind, level, noises, seed):
    i = level - 1
    rng = np.random.default_rng([seed, ECG_KINDS.index(kind), level])
    if kind in RECORDED_NOISE:
        # each patient gets another stretch of the noise recording, the same one at every level
        start = np.random.default_rng([seed, ECG_KINDS.index(kind)]).integers(len(noises[kind]))
        return sig + np.roll(scale_noise(sig, beats, noises[kind], SNR_DB[i]), start)[: len(sig)]
    if kind == "mains_hum":
        hum = np.sin(2 * np.pi * 50 * np.arange(len(sig)) / FS + rng.uniform(0, 2 * np.pi))
        return sig + scale_noise(sig, beats, hum, SNR_DB[i])
    if kind == "dropout":
        return _dropout(sig, DROPOUT_SHARE[i], rng)
    if kind == "coarse_adc":
        step = 10.0 / 2 ** ADC_BITS[i]  # converter range of -5 to +5 mV
        return np.clip(np.floor(sig / step) * step + step / 2, -5 + step / 2, 5 - step / 2)
    raise ValueError(kind)


def filter_ecg(sig):
    """Standard 0.5-40 Hz monitoring filter, applied forwards and backwards so beats do not shift."""
    return sosfiltfilt(butter(2, (0.5, 40), "bandpass", fs=FS, output="sos"), sig)


def beat_windows(sig, beats):
    """Three-second windows centred on each beat, at 180 Hz, each scaled to zero mean and unit spread."""
    pad = WINDOW
    big = np.pad(sig, pad, mode="edge")
    rows = np.asarray(beats)[:, None] + pad + 2 * (np.arange(WINDOW) - WINDOW // 2)
    w = big[rows]
    return ((w - w.mean(1, keepdims=True)) / (w.std(1, keepdims=True) + 1e-3)).astype(np.float32)


def power_measures(x):
    """Drift, high frequency and spikiness of pieces of signal, one row each (see ecg_quality)."""
    x = x - x.mean(1, keepdims=True)
    var = np.mean(x**2, axis=1)
    freq = np.fft.rfftfreq(x.shape[1], 1 / FS)
    power = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2
    low, wide = power[:, freq < 1].sum(1), power[:, freq <= 40].sum(1)
    high, above5 = power[:, freq > 40].sum(1), power[:, freq > 5].sum(1)
    tiny = 1e-9
    return np.stack([low / (wide + tiny), high / (above5 + tiny), np.mean(x**4, axis=1) / (var**2 + tiny)], axis=1)


def ecg_quality(sig, beats):
    """Quality of the 10 s around each beat, measured before filtering; one row per beat.

    drift           share of 0-40 Hz power that lies below 1 Hz
    high_frequency  share of power above 5 Hz that lies above 40 Hz
    spikiness       kurtosis: high when flat stretches separate sharp beats, low when noise fills them
    flat            share of samples identical to the one before, in the 3 s that the AI sees
    """
    n = QUALITY_SECONDS * FS
    big = np.pad(sig, n // 2, mode="reflect")
    out = np.empty((len(beats), len(ECG_MEASURES)))
    for start in range(0, len(beats), 512):  # small batches keep memory low
        rows = np.asarray(beats[start : start + 512])[:, None] + np.arange(n)
        x = big[rows]
        flat = np.mean(np.diff(x[:, n // 2 - WINDOW : n // 2 + WINDOW], axis=1) == 0, axis=1)
        out[start : start + 512] = np.column_stack([power_measures(x), flat])
    return out


def detect_beats(sig):
    """Heartbeat positions, after Pan and Tompkins (1985): band-pass, slope, square, smooth, then two
    running thresholds and a second look when a beat seems to be missing."""
    from scipy.signal import find_peaks

    band = sosfiltfilt(butter(2, (5, 15), "bandpass", fs=FS, output="sos"), sig)
    slope = np.convolve(band, np.array([2, 1, 0, -1, -2]) * FS / 8, mode="same")
    width = int(0.15 * FS)
    energy = np.convolve(slope**2, np.ones(width) / width, mode="same")
    peaks, _ = find_peaks(energy, distance=int(0.2 * FS))  # beats cannot be closer than 200 ms
    if len(peaks) == 0:
        return np.array([], int)
    height = energy[peaks]
    start = height[peaks < 2 * FS]
    beat_level = start.max() if len(start) else height.max()
    noise_level = 0.5 * np.median(height)
    beats, gaps, skipped = [], [], []
    for p, h in zip(peaks, height):
        limit = noise_level + 0.25 * (beat_level - noise_level)
        if beats and gaps and skipped and p - beats[-1] > 1.66 * np.mean(gaps[-8:]):
            best = max(skipped, key=lambda q: q[1])  # second look, with half the limit
            if best[1] > 0.5 * limit:
                gaps.append(best[0] - beats[-1])
                beats.append(best[0])
                beat_level = 0.25 * best[1] + 0.75 * beat_level
                skipped = [q for q in skipped if q[0] > best[0]]
        is_beat = h > limit
        if is_beat and beats and p - beats[-1] < 0.36 * FS:
            # soon after a beat, a much gentler slope is a T wave
            steep = lambda c: np.abs(slope[max(c - width // 2, 0) : c + width // 2]).max()
            is_beat = steep(p) > 0.5 * steep(beats[-1])
        if is_beat:
            if beats:
                gaps.append(p - beats[-1])
            beats.append(p)
            beat_level = 0.125 * h + 0.875 * beat_level
            skipped = []
        else:
            noise_level = 0.125 * h + 0.875 * noise_level
            skipped.append((p, h))
    half = width // 2
    return np.array([max(b - half, 0) + np.abs(band[max(b - half, 0) : b + half + 1]).argmax() for b in beats])


def match_beats(real, found, tolerance=0.150):
    """Pair detected beats with real ones, each used once, within 150 ms."""
    i = j = hits = 0
    real, found = np.sort(real), np.sort(found)
    while i < len(real) and j < len(found):
        gap = found[j] - real[i]
        if abs(gap) <= tolerance * FS:
            hits, i, j = hits + 1, i + 1, j + 1
        elif gap < 0:
            j += 1
        else:
            i += 1
    return {"found": hits, "missed": len(real) - hits, "false": len(found) - hits}


def change_rate(sig, beats, rate):
    """Resample a recording to 360 samples per second and move its beat marks along."""
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(FS, rate)
    level = np.median(sig)  # taken out first so the ends do not ring
    new = resample_poly(sig - level, FS // g, rate // g) + level
    return new, np.minimum(np.rint(np.asarray(beats) * FS / rate).astype(int), len(new) - 1)


def thin_out(group, most_normal, seed):
    """Positions of all S and V beats and at most this many random N beats."""
    normal = np.nonzero(group == "N")[0]
    if len(normal) > most_normal:
        normal = np.random.default_rng(seed).choice(normal, most_normal, replace=False)
    return np.sort(np.r_[normal, np.nonzero((group == "S") | (group == "V"))[0]])


def spread_out(count, wanted):
    """Row numbers of up to `wanted` beats spread evenly over a record."""
    return np.unique(np.linspace(0, count - 1, min(count, wanted)).round().astype(int))
