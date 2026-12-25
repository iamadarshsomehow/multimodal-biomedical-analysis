// Runs the ESP32 sketch on the bytes that arrive on standard input.
#include "WiFi.h"
#include "esp32_bridge.ino"
int main() {
  setup();
  for (int b; (b = getchar()) != EOF;) { Serial2.waiting.push_back((uint8_t)b); loop(); }
}
