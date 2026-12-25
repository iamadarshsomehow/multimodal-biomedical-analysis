#pragma once
#include "Arduino.h"
struct WiFiUDP { void beginPacket(const char *, int) {} void write(const uint8_t *d, size_t n) { fwrite(d, 1, n, stdout); } void endPacket() {} };
