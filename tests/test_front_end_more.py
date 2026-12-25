"""Tolerances, noise, common-mode hum, the 50 Hz filter and the filter theory behind the front end."""
import re

import numpy as np
import pytest

from warnlight import front_end as fe


def test_formulas_with_separate_parts_equal_the_simple_ones():
    f = np.geomspace(0.05, 500, 50)
    np.testing.assert_allclose(fe.response_of(fe.parts(), f), fe.response(f), rtol=1e-9)


def test_high_pass_theory_gives_the_simulated_corner():
    f0, damping = fe.high_pass_theory()
    assert f0 == pytest.approx(0.426, abs=0.002) and damping == pytest.approx(0.707, abs=0.005)
    f = np.geomspace(0.05, 10, 20001)
    size = np.abs(fe.high_pass(f)) / fe.AMPLIFIER_GAIN
    assert f[np.argmax(size >= 1 / np.sqrt(2))] == pytest.approx(f0, rel=0.03)


def test_low_pass_theory():
    f0, q = fe.low_pass_theory(fe.LOW)
    assert f0 == pytest.approx(41.2, abs=0.2) and q == pytest.approx(0.763, abs=0.002)


def test_exact_parts_do_not_spread_and_worse_parts_spread_more():
    none, fine, coarse = (fe.tolerance(50, r, c)["high_corner_hz"] for r, c in ((0, 0), (0.01, 0.05), (0.01, 0.10)))
    assert np.ptp(none) < 1e-9 < np.ptp(fine) < np.ptp(coarse)


def test_noise_adds_as_squares():
    n = fe.noise_uv()
    assert n["total"] == pytest.approx(np.sqrt(sum(v**2 for k, v in n.items() if k != "total")))
    assert n["converter"] == pytest.approx(fe.step_uv(fe.CONVERTERS["nano"]) / np.sqrt(12))


def test_common_mode_hum_without_mismatch_comes_from_the_chip_alone():
    assert fe.common_mode_uv(100, 0)["chip"] == pytest.approx(10) and fe.common_mode_uv(100, 0)["mismatch"] == 0
    assert fe.common_mode_uv(100, 20e3)["mismatch"] == pytest.approx(100e3 * 2 * np.pi * 50 * 20e3 * 15e-12, rel=1e-6)


def test_notch_removes_hum_and_keeps_the_rest():
    t = np.arange(20 * 360) / 360
    late = slice(10 * 360, None)
    assert np.abs(fe.notch(np.sin(2 * np.pi * 50 * t))[late]).max() < 1e-3
    assert np.abs(fe.notch(np.sin(2 * np.pi * 10 * t))[late]).max() == pytest.approx(1, abs=0.02)
    assert fe.notch(np.full(1000, 2.0))[-1] == pytest.approx(2, abs=1e-6)


def test_undoing_the_delay_brings_a_beat_back_to_its_place_and_shape():
    t = np.arange(30 * 360) / 360
    beat = np.exp(-(((t % 1) - 0.5) / 0.03) ** 2)  # one narrow bump a second
    seen = fe.notch(fe.amplify(beat, 360) / fe.GAIN)
    back = fe.undo_delay(seen, 360)
    middle = slice(10 * 360, 20 * 360)
    alike = lambda a: np.corrcoef(a[middle], beat[middle])[0, 1]
    assert alike(back) > 0.99 > alike(seen)
    assert np.argmax(back[3600:3960]) == np.argmax(beat[3600:3960])


def test_the_drawn_circuit_shows_the_values_that_were_simulated():
    from conftest import REPO

    drawing = (REPO / "paper/drawings/schematic.tex").read_text(encoding="utf-8")
    shown = {name: float(value) * {"M": 1e6, "k": 1e3, "u": 1e-6, "n": 1e-9}[unit] for name, value, unit in re.findall(r"\\pv\{(\w+)\}\{([\d.]+)\}\{([Mkun])\}", drawing)}
    want = fe.parts() | {"r_la": fe.SERIES["LA"], "r_ra": fe.SERIES["RA"], "r_rl": fe.SERIES["RL"]}
    assert shown.keys() >= want.keys()
    assert all(shown[k] == pytest.approx(want[k]) for k in want)
