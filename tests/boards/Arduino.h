// A stand-in for the parts of the Arduino library that the two sketches use, so that they run on a computer.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#define ISR(name) void name()
#define _BV(bit) (1 << (bit))
enum { INPUT, EXTERNAL, SERIAL_8N1, ADSC = 6, ADEN = 7, ADIE = 3, ADPS2 = 2, ADPS1 = 1, ADPS0 = 0, WGM12 = 3, CS11 = 1, OCIE1A = 1 };
inline volatile uint16_t ADC, OCR1A;
inline volatile uint8_t ADMUX, ADCSRA, TCCR1A, TCCR1B, TIMSK1;
inline bool pins[20];
inline int reference = -1;
inline void analogReference(int kind) { reference = kind; }
inline void pinMode(int, int) {}
inline bool digitalRead(int pin) { return pins[pin]; }
inline void noInterrupts() {}
inline void interrupts() {}
struct Port {
  std::deque<uint8_t> waiting;
  void begin(long, int = 0, int = 0, int = 0) {}
  size_t write(const uint8_t *data, size_t count) { return fwrite(data, 1, count, stdout); }
  int available() { return (int)waiting.size(); }
  int read() { int b = waiting.front(); waiting.pop_front(); return b; }
};
inline Port Serial, Serial2;
