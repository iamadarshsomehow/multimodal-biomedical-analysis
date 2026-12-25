// Passes ECG packets from the Nano to a laptop over Wi-Fi. DRAFT: tested on a computer only, never on a board.
// The packets are not encrypted, so use a private network and never a real patient's signal.
#include <WiFi.h>
#include <WiFiUdp.h>
#include "packet.h"

const char *NETWORK = "your-network", *PASSWORD = "your-password", *LAPTOP = "192.168.0.2";
const uint16_t PORT = 5005;

WiFiUDP udp;
uint8_t packet[PACKET_SIZE];
uint8_t have = 0;

void setup() {
  Serial2.begin(115200, SERIAL_8N1, 16, 17);
  WiFi.begin(NETWORK, PASSWORD);
}

void loop() {
  while (Serial2.available()) {
    packet[have++] = Serial2.read();
    if (have == 1 && packet[0] != 0xA5) have = 0;       // wait for the start of a packet
    if (have == 2 && packet[1] != 0x5A) have = packet[1] == 0xA5;
    if (have < PACKET_SIZE) continue;
    if (packetIsGood(packet) && WiFi.status() == WL_CONNECTED) {
      udp.beginPacket(LAPTOP, PORT);
      udp.write(packet, PACKET_SIZE);
      udp.endPacket();
    }
    have = 0;
  }
}
