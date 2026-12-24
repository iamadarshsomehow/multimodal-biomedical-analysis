"""ECG damage has the requested strength; quality measures and beat windows behave."""
import numpy as np
import pytest

from warnlight import ecg

FS = ecg.FS
SECONDS = 120


@pytest.fixture(scope="module")
def record():
    """Two minutes of ECG-like signal in mV: a 1 mV narrow spike every 0.8 s plus a T-wave bump."""
    t = np.arange(SECONDS * FS) / FS
    beats = np.arange(int(0.5 * FS), len(t) - FS, int(0.8 * FS))
    sig = np.zeros_like(t)
    for b in beats:
        sig += np.exp(-((t - t[b]) ** 2) / (2 * 0.01**2)) + 0.2 * np.exp(-((t - t[b] - 0.25) ** 2) / (2 * 0.04**2))
    return sig + np.random.default_rng(0).normal(0, 0.005, len(t)), beats


@pytest.fixture(scope="module")
def noises():
    rng = np.random.default_rng(1)
    n = SECONDS * FS
    drift = np.cumsum(rng.normal(0, 0.01, n))
    return {"baseline_wander": drift - drift.mean(), "muscle": rng.normal(0, 0.1, n), "electrode_motion": rng.normal(0, 0.3, n)}


def test_beat_groups_follow_the_aami_standard():
    assert [ecg.beat_group(s) for s in "NLRej"] == ["N"] * 5
    assert [ecg.beat_group(s) for s in "AaJS"] == ["S"] * 4
    assert [ecg.beat_group(s) for s in "VE"] == ["V"] * 2
    assert ecg.beat_group("F") == "F" and ecg.beat_group("/") == "Q"
    assert ecg.beat_group("+") is None


def test_records_are_separate_and_the_shared_patient_is_not_trained_on():
    train, valid, test = map(set, (ecg.TRAIN, ecg.VALID, ecg.TEST))
    assert not (train & valid or train & test or valid & test)
    assert len(test) == 22 and 202 in test
    assert 201 not in train | valid  # same man as record 202
    assert len(train | valid) == 21


def test_signal_power_matches_a_known_spike(record):
    sig, beats = record
    # peak-to-peak close to 1 mV, so power is close to 1 / 8
    assert ecg.signal_power(sig, beats) == pytest.approx(1 / 8, rel=0.06)


@pytest.mark.parametrize("snr", [24, 12, 0])
def test_added_noise_has_the_requested_snr(record, noises, snr):
    sig, beats = record
    scaled = ecg.scale_noise(sig, beats, noises["muscle"], snr)
    got = 10 * np.log10(ecg.signal_power(sig, beats) / ecg.noise_power(scaled))
    assert got == pytest.approx(snr, abs=0.01)


@pytest.mark.parametrize("kind", ecg.ECG_KINDS)
def test_damage_levels(record, noises, kind):
    sig, beats = record
    np.testing.assert_array_equal(ecg.damage_ecg(sig, beats, kind, 0, noises, seed=0), sig)
    errors = [np.sqrt(np.mean((ecg.damage_ecg(sig, beats, kind, s, noises, seed=0) - sig) ** 2)) for s in range(1, 6)]
    assert errors[0] > 0
    assert all(b > a for a, b in zip(errors, errors[1:])), errors


def test_dropout_flattens_the_requested_share(record, noises):
    sig, beats = record
    out = ecg._damage(sig, beats, "dropout", 5, noises, seed=0)  # before rounding, which also makes neighbours equal
    assert np.mean(np.diff(out) == 0) == pytest.approx(0.5, abs=0.02)


def test_coarse_adc_uses_few_levels(record, noises):
    sig, beats = record
    out = ecg.damage_ecg(sig, beats, "coarse_adc", 5, noises, seed=0)
    assert len(np.unique(out)) <= 2**4


def test_filter_removes_drift_and_hum_but_keeps_beats(record):
    sig, beats = record
    t = np.arange(len(sig)) / FS
    dirty = sig + 1.0 * np.sin(2 * np.pi * 0.1 * t) + 0.5 * np.sin(2 * np.pi * 60 * t)
    clean, out = ecg.filter_ecg(sig), ecg.filter_ecg(dirty)
    middle = slice(10 * FS, -10 * FS)
    assert np.sqrt(np.mean((out - clean)[middle] ** 2)) < 0.08
    assert clean[beats[20]] > 0.5


def test_windows_are_centred_and_handle_the_record_edges(record):
    sig, beats = record
    w = ecg.beat_windows(sig, np.r_[beats[:3], len(sig) - 5])
    assert w.shape == (4, ecg.WINDOW) and np.isfinite(w).all()
    centre = ecg.WINDOW // 2  # neighbouring beats are as tall, so look only near the middle
    assert abs(int(w[1][centre - 30 : centre + 30].argmax()) - 30) <= 1


def test_flat_window_does_not_break():
    assert np.isfinite(ecg.beat_windows(np.zeros(3600), [1800])).all()
    assert np.isfinite(ecg.ecg_quality(np.zeros(7200), [3600])).all()


@pytest.mark.parametrize("kind,name,sign", [
    ("baseline_wander", "drift", 1), ("muscle", "high_frequency", 1),
    ("mains_hum", "high_frequency", 1), ("muscle", "spikiness", -1), ("dropout", "flat", 1),
])
def test_quality_responds_to_the_matching_fault(record, noises, kind, name, sign):
    sig, beats = record
    i = ecg.ECG_MEASURES.index(name)
    before = ecg.ecg_quality(sig, beats)[:, i].mean()
    after = ecg.ecg_quality(ecg.damage_ecg(sig, beats, kind, 5, noises, seed=0), beats)[:, i].mean()
    assert sign * (after - before) > 0


def test_beat_detector_finds_every_beat_and_nothing_else(record):
    sig, beats = record
    found = ecg.detect_beats(sig)
    assert ecg.match_beats(beats, found) == {"found": len(beats), "missed": 0, "false": 0}


def test_beat_detector_copes_with_drift_noise_and_upside_down_beats(record):
    sig, beats = record
    t = np.arange(len(sig)) / FS
    dirty = -sig + np.sin(2 * np.pi * 0.2 * t) + np.random.default_rng(3).normal(0, 0.05, len(sig))
    r = ecg.match_beats(beats, ecg.detect_beats(dirty))
    assert r["missed"] + r["false"] <= 0.02 * len(beats)


def test_beat_matching_uses_each_beat_once_within_150_ms():
    real, found = np.array([1000, 2000, 3000]), np.array([1010, 1040, 2100, 3050])
    # 1010 matches 1000; 1040 is extra; 2100 is 278 ms away, so 2000 is missed; 3050 matches 3000
    assert ecg.match_beats(real, found) == {"found": 2, "missed": 1, "false": 2}


@pytest.mark.parametrize("rate", [128, 257])
def test_change_rate_keeps_beats_on_their_peaks(rate):
    t = np.arange(20 * rate) / rate
    beats = np.arange(rate, 18 * rate, rate)
    sig = sum(np.exp(-((t - t[b]) ** 2) / (2 * 0.02**2)) for b in beats)
    new, moved = ecg.change_rate(sig, beats, rate)
    assert len(new) == pytest.approx(20 * FS, abs=2)
    assert all(abs(new[m - 60 : m + 60].argmax() - 60) <= 2 for m in moved)


def test_thin_out_limits_normal_beats_only():
    group = np.array(["N"] * 1000 + ["S"] * 30 + ["V"] * 40 + ["F"] * 5)
    kept = group[ecg.thin_out(group, 200, seed=0)]
    assert {g: int((kept == g).sum()) for g in "NSVF"} == {"N": 200, "S": 30, "V": 40, "F": 0}


@pytest.fixture(scope="module")
def stored(record):
    """The same record in the 5 microvolt steps that MIT-BIH recordings are stored in."""
    sig, beats = record
    return np.round(sig * ecg.STEPS_PER_MV) / ecg.STEPS_PER_MV, beats


@pytest.mark.parametrize("kind", ecg.ECG_KINDS)
def test_damaged_signals_keep_the_recorder_steps_and_range(stored, noises, kind):
    sig, beats = stored
    out = ecg.damage_ecg(sig, beats, kind, 5, {k: 50 * v for k, v in noises.items()}, seed=0) * ecg.STEPS_PER_MV
    np.testing.assert_allclose(out, np.round(out), atol=1e-6)
    assert out.min() >= -1024 and out.max() <= 1023


def test_noise_too_small_to_matter_leaves_the_flat_measure_alone(stored, noises, monkeypatch):
    sig, beats = stored
    monkeypatch.setattr(ecg, "SNR_DB", (80,) * 5)
    i = ecg.ECG_MEASURES.index("flat")
    before, after = (ecg.ecg_quality(s, beats)[:, i].mean() for s in (sig, ecg.damage_ecg(sig, beats, "muscle", 1, noises, seed=0)))
    assert before > 0.1 and after == pytest.approx(before, rel=0.05)


def test_each_patient_gets_another_stretch_of_the_noise_recording(stored, noises):
    sig, beats = stored
    added = [ecg.damage_ecg(sig, beats, "muscle", 5, noises, seed=s) - sig for s in (100, 103)]
    assert abs(np.corrcoef(*added)[0, 1]) < 0.1


def test_flat_measure_covers_only_the_three_seconds_the_ai_sees(record):
    sig, beats = record
    i, b = ecg.ECG_MEASURES.index("flat"), beats[40]
    outside, inside = sig.copy(), sig.copy()
    outside[b + 2 * FS : b + 4 * FS] = 0
    inside[b + FS // 2 : b + FS] = 0
    values = [ecg.ecg_quality(s, [b])[0, i] for s in (sig, outside, inside)]
    assert values[0] == values[1] and values[2] > values[0] + 0.1


def test_strength_is_set_on_the_first_five_minutes_and_300_beats_as_in_the_nst_tool():
    """The published noise test of record 118 at 6 dB electrode motion multiplies the noise by 1.483."""
    n = 600 * FS
    noise = np.random.default_rng(0).normal(0, 1, n)
    noise[300 * FS :] *= 3  # a louder second half must not count
    beats = np.arange(FS, n - FS, FS)
    sig = np.zeros(n)
    sig[beats[:300]], sig[beats[300:]] = 1, 5
    gain = np.std(ecg.scale_noise(sig, beats, noise, 0)[: 300 * FS])
    assert gain == pytest.approx(np.sqrt(1 / 8), rel=0.03)


def test_even_choice_takes_the_same_number_from_every_patient():
    pick = ecg.spread_out(2000, 300)
    assert len(pick) == 300 == len(set(pick)) and pick[0] == 0 and pick[-1] == 1999
    assert list(ecg.spread_out(5, 300)) == [0, 1, 2, 3, 4]
