// ECG reader for a classic Arduino Nano (ATmega328P, 16 MHz). DRAFT: tested on a computer only, never on a board.
// Not a medical device. Battery power only; never connect USB while electrodes are attached.
#include "packet.h"

const uint8_t LEAD_PLUS_PIN = 10, LEAD_MINUS_PIN = 11;  // high when that electrode is loose

volatile uint16_t buffers[2][READINGS];  // one is filled while the other is sent
volatile uint8_t flags[2], filling = 0, position = 0;
volatile bool ready = false;
uint16_t number = 0;

ISR(TIMER1_COMPA_vect) { ADCSRA |= _BV(ADSC); }  // the timer starts every conversion

ISR(ADC_vect) {
  if (position == 0) flags[filling] = 0;
  buffers[filling][position] = ADC;
  if (digitalRead(LEAD_PLUS_PIN)) flags[filling] |= 1;
  if (digitalRead(LEAD_MINUS_PIN)) flags[filling] |= 2;
  if (++position == READINGS) {
    position = 0;
    filling ^= 1;
    ready = true;
  }
}

void setup() {
  analogReference(EXTERNAL);  // before the first reading: AREF is tied to 3.3 V
  pinMode(LEAD_PLUS_PIN, INPUT);
  pinMode(LEAD_MINUS_PIN, INPUT);
  Serial.begin(115200);
  noInterrupts();
  ADMUX = 0;                                                     // external reference, input A0
  ADCSRA = _BV(ADEN) | _BV(ADIE) | _BV(ADPS2) | _BV(ADPS1) | _BV(ADPS0);  // 125 kHz converter clock
  TCCR1A = 0;
  TCCR1B = _BV(WGM12) | _BV(CS11);  // count at 2 MHz, start again at OCR1A
  OCR1A = 5555;                     // 2 MHz / 5556 = 359.97 readings per second
  TIMSK1 = _BV(OCIE1A);
  interrupts();
}

void loop() {
  if (!ready) return;
  uint16_t readings[READINGS];
  uint8_t packet[PACKET_SIZE];
  noInterrupts();
  uint8_t full = filling ^ 1, state = flags[full];
  for (uint8_t i = 0; i < READINGS; i++) readings[i] = buffers[full][i];
  ready = false;
  interrupts();
  writePacket(packet, number++, state, readings);
  Serial.write(packet, PACKET_SIZE);
}
