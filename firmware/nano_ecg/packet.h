// One packet of the ECG link: A5 5A, number, flags, 36 readings, CRC-16. The same format as src/warnlight/stream.py.
#pragma once
#include <stdint.h>

const uint8_t READINGS = 36;     // a tenth of a second at 360 readings per second
const uint8_t PACKET_SIZE = 79;

inline uint16_t crc16(const uint8_t *data, uint8_t count) {  // CRC-16/CCITT-FALSE
  uint16_t crc = 0xFFFF;
  while (count--) {
    crc ^= (uint16_t)(*data++) << 8;
    for (uint8_t bit = 0; bit < 8; bit++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : crc << 1;
  }
  return crc;
}

inline void put16(uint8_t *out, uint16_t value) { out[0] = value & 0xFF; out[1] = value >> 8; }

inline void writePacket(uint8_t *out, uint16_t number, uint8_t flags, const uint16_t *readings) {
  out[0] = 0xA5;
  out[1] = 0x5A;
  put16(out + 2, number);
  out[4] = flags;
  for (uint8_t i = 0; i < READINGS; i++) put16(out + 5 + 2 * i, readings[i]);
  put16(out + 77, crc16(out + 2, 75));
}

inline bool packetIsGood(const uint8_t *p) {
  return p[0] == 0xA5 && p[1] == 0x5A && crc16(p + 2, 75) == (uint16_t)(p[77] | p[78] << 8);
}
