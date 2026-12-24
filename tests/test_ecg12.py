"""Ten-second recordings with twelve leads: damage strength, gaps, network input and quality."""
import numpy as np
import pytest

from warnlight import ecg, ecg12

FS = ecg.FS


@pytest.fixture(scope="module")
def record():
    t = np.arange(10 * FS) / FS
    beat = sum(np.exp(-((t - b) ** 2) / (2 * 0.01**2)) + 0.2 * np.exp(-((t - b - 0.25) ** 2) / (2 * 0.04**2)) for b in np.arange(0.5, 9.6, 0.8))
    sizes = np.linspace(0.3, 1.5, 12)[:, None]
    return np.round((sizes * beat + np.random.default_rng(0).normal(0, 0.005, (12, len(t)))) * 200) / 200


@pytest.fixture(scope="module")
def noises():
    rng = np.random.default_rng(1)
    n = 400 * FS
    drift = np.sin(2 * np.pi * 0.3 * np.arange(n) / FS) * (1 + 0.1 * rng.random())
    return ecg12.unit_noises({"baseline_wander": drift, "muscle": rng.normal(0, 0.1, n), "electrode_motion": rng.normal(0, 0.3, n)})


@pytest.mark.parametrize("kind", ["baseline_wander", "muscle", "electrode_motion", "mains_hum"])
def test_every_lead_gets_the_requested_noise_strength(record, noises, kind):
    beats = ecg12.beats_of(record)
    for level, db in ((1, 24), (3, 12), (5, 0)):
        added = ecg12.damage(record, kind, level, noises, seed=3) - record
        got = [10 * np.log10(ecg.signal_power(s, beats) / ecg.noise_power(a)) for s, a in zip(record, added)]
        assert np.allclose(got, db, atol=1.5), (kind, level, got)


def test_gap_is_flat_in_all_leads_for_one_three_and_five_seconds(record, noises):
    for level, seconds in ((1, 1), (3, 3), (5, 5)):
        out = ecg12.damage(record, "dropout", level, noises, seed=4)
        flat = (np.diff(out, axis=1) == 0).all(0)
        edges = np.diff(np.r_[0, flat, 0])
        longest = (np.nonzero(edges == -1)[0] - np.nonzero(edges == 1)[0]).max()
        assert abs(longest - seconds * FS) <= 3
        assert (out != record).any(0).sum() <= seconds * FS


def test_coarse_converter_steps_and_repeatability(record, noises):
    for level, bits in ((1, 8), (3, 6), (5, 4)):
        assert len(np.unique(ecg12.damage(record, "coarse_adc", level, noises, 0))) <= 2**bits
    for kind in ecg.ECG_KINDS:
        a, b = (ecg12.damage(record, kind, 3, noises, 7) for _ in range(2))
        assert (a == b).all() and np.allclose(a * 200, np.round(a * 200))
        assert (ecg12.damage(record, kind, 0, noises, 7) == record).all()


def test_a_dead_lead_stays_dead_and_breaks_nothing(record, noises):
    dead = record.copy()
    dead[4] = 0
    out = ecg12.damage(dead, "muscle", 5, noises, 1)
    assert (out[4] == 0).all() and np.isfinite(ecg12.quality(out)).all() and np.isfinite(ecg12.window(out)).all()
    silent = np.zeros_like(record)
    assert np.isfinite(ecg12.damage(silent, "electrode_motion", 5, noises, 1)).all()


def test_network_input_has_twelve_scaled_leads(record):
    w = ecg12.window(record)
    assert w.shape == (12, 1800) and w.dtype == np.float16
    assert np.allclose(w.mean(1), 0, atol=0.01) and np.allclose(w.std(1), 1, atol=0.03)


def test_quality_is_the_round_one_measures_on_every_lead(record):
    q = ecg12.quality(record).reshape(12, 4)
    for lead in (0, 11):
        old = ecg.ecg_quality(np.pad(record[lead], 0), [1800])[0]
        assert q[lead, :3] == pytest.approx(old[:3])
        assert q[lead, 3] == pytest.approx(np.mean(np.diff(record[lead]) == 0))


def test_change_from_500_to_360_samples_keeps_a_slow_wave():
    t = np.arange(5000) / 500
    x = np.stack([np.sin(2 * np.pi * 3 * t) + 0.5] * 12)
    out = ecg12.to_360(x)
    assert out.shape == (12, 3600) and out.dtype == np.int16
    assert np.abs(out[0, 100:-100] / 200 - (np.sin(2 * np.pi * 3 * np.arange(3600) / 360) + 0.5)[100:-100]).max() < 0.01
