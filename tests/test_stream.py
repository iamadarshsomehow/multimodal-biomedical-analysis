"""The data link of the ECG front end: packets, gaps, and the two sketches run against a stand-in for the boards."""
import shutil
import subprocess
import sys

import numpy as np
import pytest
from conftest import REPO

from warnlight import stream


def packets(count, first=0):
    return [stream.pack(first + n, 0, [(n * 36 + i) % 1024 for i in range(36)]) for n in range(count)]


def test_checksum_is_the_published_one():
    assert stream.crc16(b"123456789") == 0x29B1  # check value of CRC-16/CCITT-FALSE


def test_packets_survive_noise_between_them_and_damaged_ones_are_dropped():
    p = packets(4)
    assert len(p[0]) == stream.SIZE
    hurt = bytearray(p[2])
    hurt[20] ^= 1
    found = stream.unpack(b"\x00\xa5" + p[0] + b"\xa5\x5a\x01" + p[1] + bytes(hurt) + p[3] + b"\xa5")
    assert [n for n, _, _ in found] == [0, 1, 3]
    assert found[1][2] == list(range(36, 72))


def test_a_lost_packet_keeps_its_place_and_is_marked():
    p = stream.unpack(b"".join(packets(4, first=65534)))  # the number starts again at 0 on the way
    signal, good = stream.assemble([p[0], p[1], p[3], p[3], p[2]])  # one lost, one repeated, one late
    assert len(signal) == 4 * 36
    assert good.tolist() == [True] * 72 + [False] * 36 + [True] * 36
    assert set(signal[72:108]) == {71} and signal[108] == 108


def test_light_is_forced_near_a_gap_and_with_a_loose_electrode():
    good = np.ones(5000, bool)
    good[2000:2036] = False
    assert stream.light_forced(good, [100, 1459, 1461, 2010, 2575, 2577]).tolist() == [False, False, True, True, True, False]
    _, good = stream.assemble([(0, 0, [5] * 36), (1, stream.LEAD_PLUS, [5] * 36)])
    assert good.tolist() == [True] * 36 + [False] * 36


def run_sketch(tmp_path, name, sketch, data=b""):
    """Compile and run one sketch with g++, here or in the Linux subsystem of Windows."""
    if shutil.which("g++"):
        shell = []
    elif sys.platform == "win32" and shutil.which("wsl") and subprocess.run(["wsl", "-e", "which", "g++"], capture_output=True).returncode == 0:
        shell = ["wsl", "-e"]
    else:
        pytest.skip("no C++ compiler")
    for f in [*(REPO / "tests/boards").iterdir(), *(REPO / "firmware" / sketch).iterdir()]:
        shutil.copy(f, tmp_path)
    built = subprocess.run([*shell, "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I.", f"{name}.cpp", "-o", "sketch"], cwd=tmp_path, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    done = subprocess.run([*shell, "./sketch"], cwd=tmp_path, input=data, capture_output=True)
    assert done.returncode == 0
    return done.stdout


def test_nano_sketch_sends_packets_that_python_reads(tmp_path):
    found = stream.unpack(run_sketch(tmp_path, "nano", "nano_ecg"))
    assert [(n, f) for n, f, _ in found] == [(0, 0), (1, 0), (2, stream.LEAD_PLUS), (3, 0), (4, 0), (5, 0)]
    signal, good = stream.assemble(found)
    assert signal.tolist() == [7 * i % 1024 for i in range(216)]
    assert np.nonzero(~good)[0].tolist() == list(range(72, 108))


def test_bridge_sketch_passes_good_packets_and_drops_damaged_ones(tmp_path):
    p = packets(3)
    hurt = bytearray(p[1])
    hurt[-1] ^= 255
    assert run_sketch(tmp_path, "bridge", "esp32_bridge", b"\x01\xa5" + p[0] + bytes(hurt) + p[2]) == p[0] + p[2]


def test_both_sketches_use_the_same_packet_file():
    a, b = ((REPO / f"firmware/{s}/packet.h").read_bytes() for s in ("nano_ecg", "esp32_bridge"))
    assert a == b
