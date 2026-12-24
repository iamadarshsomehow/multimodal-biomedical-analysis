"""Noise added to a whole recording has the intended strength."""
import numpy as np
import pytest
from test_ecg import record  # noqa: F401  (a made-up recording)

from warnlight import ecg


@pytest.mark.parametrize("kind", ["baseline_wander", "muscle", "electrode_motion", "mains_hum"])
def test_levels_1_to_5_are_24_18_12_6_and_0_decibels(record, kind):  # noqa: F811
    sig, beats = record
    noises = dict.fromkeys(ecg.RECORDED_NOISE, np.random.default_rng(1).normal(0, 0.1, len(sig)))
    for level, wanted in enumerate((24, 18, 12, 6, 0), 1):
        added = ecg.damage_ecg(sig, beats, kind, level, noises, seed=0) - sig
        got = 10 * np.log10(ecg.signal_power(sig, beats) / ecg.noise_power(added))
        assert got == pytest.approx(wanted, abs=0.5), level
