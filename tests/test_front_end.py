"""The simulated ECG amplifier against hand formulas and the AD8232 datasheet."""
import numpy as np
import pytest

from warnlight import front_end as fe


def test_lower_gain_design_keeps_the_filter_and_widens_the_range():
    low, high, top = edges(lambda f: np.abs(fe.response(f)))
    assert fe.GAIN == pytest.approx(400)
    assert low == pytest.approx(0.5, abs=0.1) and high == pytest.approx(43, abs=4)
    assert top < 1.1 * abs(fe.response(np.array([8.0]))[0])  # no sharp peak near the corner
    assert fe.limits_mv(fe.CONVERTERS["nano"])[1] == pytest.approx(4.125, abs=0.01)


def edges(size):
    f = np.geomspace(0.05, 500, 20001)
    db = 20 * np.log10(size(f))
    inside = f[db >= db.max() - 3.0103]
    return inside[0], inside[-1], 10 ** (db.max() / 20)


def test_corners_and_gain_match_the_datasheet():
    low, high, top = edges(lambda f: np.abs(fe.response(f, fe.DATASHEET)))
    assert low == pytest.approx(0.5, abs=0.1) and high == pytest.approx(41, abs=4)
    assert abs(fe.response(np.array([8.0]), fe.DATASHEET)[0]) == pytest.approx(1100, rel=0.06)


def test_low_pass_equals_the_textbook_second_order_form():
    r, c1, c2, g = fe.LOW["r"], fe.LOW["c_feedback"], fe.LOW["c_ground"], fe.LOW["gain"]
    w0 = 1 / (r * np.sqrt(c1 * c2))
    q = np.sqrt(c1 * c2) / (2 * c2 + c1 * (1 - g))
    f = np.array([1.0, 41.0, 100.0, 1000.0])
    s = 2j * np.pi * f
    np.testing.assert_allclose(fe.low_pass(f), g / (1 + s / (q * w0) + (s / w0) ** 2), rtol=1e-9)


def test_electrode_offset_is_blocked():
    assert abs(fe.response(np.array([1e-6]))[0]) < 0.01


def test_amplify_scales_a_sine_by_the_gain_at_its_frequency():
    t = np.arange(20 * 360) / 360
    out = fe.amplify(np.sin(2 * np.pi * 10 * t), 360)
    assert np.abs(out[1800:-1800]).max() == pytest.approx(abs(fe.response(np.array([10.0]))[0]), rel=0.01)


def test_converter_step_and_clipping():
    nano = fe.CONVERTERS["nano"]
    assert fe.step_uv(nano) == pytest.approx(3.3 / 1024 / 400 * 1e6, rel=1e-6)
    ramp = np.linspace(-5, 5, 10001)  # millivolts at the electrodes
    read = fe.convert(ramp * 0.4, nano)  # volts after a gain of 400
    assert read.min() >= 0 and read.max() == 1023
    back = fe.to_millivolts(read, nano)
    inside = np.abs(ramp) < 4
    assert np.abs(back - ramp)[inside].max() <= fe.step_uv(nano) / 1000
    low, high = fe.limits_mv(nano)
    assert low == pytest.approx(-4.125, abs=0.01) and high == pytest.approx(4.125, abs=0.01)


def test_safety_resistors_keep_fault_current_below_ten_microamps():
    assert fe.fault_current_ua(3.3) < 10
    assert fe.fault_current_ua(5) < 50  # one fault that puts the 5 V rail on the electrodes
