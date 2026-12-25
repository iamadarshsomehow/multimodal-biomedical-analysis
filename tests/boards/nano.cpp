// Runs the Nano sketch: reading i of the simulated converter is (7 i) mod 1024; the plus electrode is off for a while.
#include "Arduino.h"
#include "nano_ecg.ino"
int main() {
  setup();
  if (reference != EXTERNAL || OCR1A != 5555) return 1;
  for (int i = 0; i < 36 * 6; i++) {
    TIMER1_COMPA_vect();
    if (!(ADCSRA & _BV(ADSC))) return 2;
    ADCSRA &= ~_BV(ADSC);
    ADC = 7 * i % 1024;
    pins[10] = i >= 80 && i < 90;
    ADC_vect();
    loop();
  }
}
