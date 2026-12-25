"""The data link of the planned ECG front end: numbered packets with a checksum, and what the laptop does with gaps.

firmware/nano_ecg/packet.h writes the same packets in C. A packet is A5 5A, number (2 bytes), flags (1), 36 readings (2 bytes
each) and a CRC-16 of everything after the first two bytes. All values are little-endian.
"""
import struct

import numpy as np

START, READINGS, SIZE = b"\xa5\x5a", 36, 79
LEAD_PLUS, LEAD_MINUS = 1, 2  # flag bits: that electrode is loose


def crc16(data):
    """CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (crc << 1 ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def pack(number, flags, readings):
    body = struct.pack("<HB36H", number & 0xFFFF, flags, *readings)
    return START + body + struct.pack("<H", crc16(body))


def unpack(data):
    """All undamaged packets in a stretch of bytes, as (number, flags, readings). Damaged ones are skipped."""
    out, i = [], 0
    while (i := data.find(START, i)) >= 0 and i + SIZE <= len(data):
        body, (crc,) = data[i + 2 : i + SIZE - 2], struct.unpack("<H", data[i + SIZE - 2 : i + SIZE])
        if crc16(body) == crc:
            number, flags, *readings = struct.unpack("<HB36H", body)
            out.append((number, flags, readings))
            i += SIZE
        else:
            i += 1
    return out


def assemble(packets):
    """One signal in the right order. Lost packets keep their place: the last reading is held and marked as bad.

    Returns the readings and, for each, whether it may be used (it arrived and both electrodes were attached).
    A break of 32,768 packets (about 55 minutes) or more cannot be recognised."""
    signal, good, last = [], [], None
    for number, flags, readings in packets:
        step = 1 if last is None else (number - last) & 0xFFFF
        if step == 0 or step >= 0x8000:  # a repeated or late packet
            continue
        missing = (step - 1) * READINGS
        signal += [signal[-1]] * missing if missing else []
        good += [False] * missing
        signal += readings
        good += [flags == 0] * READINGS
        last = number
    return np.array(signal, int), np.array(good, bool)


def light_forced(good, beats, window=540):
    """Beats for which the light must be on whatever the AI says: a reading in the 3 s around the beat is bad."""
    bad = np.r_[0, np.cumsum(~np.asarray(good, bool))]
    beats = np.asarray(beats)
    low, high = np.clip(beats - window, 0, len(good)), np.clip(beats + window, 0, len(good))
    return bad[high] > bad[low]
