// I2C diagnostic for the KB2040 + MLX90393 breakout.
//
// 1. Line check: before I2C starts, reads SDA and SCL as plain inputs. The breakout's
//    pull-up resistors should hold both HIGH. LOW means that wire (or VIN/GND) isn't
//    connected, or a solder joint is bad.
// 2. Scan: asks every I2C address for a reply, every 2 seconds, and lists what answers.
//    The MLX90393 is usually at 0x0C, sometimes 0x0D-0x0F or 0x18-0x1B.
//
// Pins: 12 / 13 is the KB2040's STEMMA QT connector (eSkin-v1.0 board on its cable).
// The Adafruit breakout on jumpers uses 2 / 3, the same pins as mlx90393_stream.ino.

#include <Wire.h>

const uint8_t SDA_PIN = 12;  // GPIO numbers: 12 / 13 STEMMA QT, or 2 / 3 for KB2040 D2 / D3
const uint8_t SCL_PIN = 13;
TwoWire &I2C_BUS = (SDA_PIN % 4 == 0) ? Wire : Wire1;

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);

  pinMode(SDA_PIN, INPUT);
  pinMode(SCL_PIN, INPUT);
  delay(10);
  int sda = digitalRead(SDA_PIN);
  int scl = digitalRead(SCL_PIN);
  Serial.print("Line check: SDA (GPIO");
  Serial.print(SDA_PIN);
  Serial.print(") = ");
  Serial.print(sda ? "HIGH" : "LOW");
  Serial.print(", SCL (GPIO");
  Serial.print(SCL_PIN);
  Serial.print(") = ");
  Serial.println(scl ? "HIGH" : "LOW");
  if (!sda || !scl) {
    Serial.println("  A LOW line has no pull-up: check that wire, VIN -> 3V, GND -> GND, and the solder joints.");
  } else {
    Serial.println("  Both HIGH: power and both signal wires reach the breakout.");
  }

  I2C_BUS.setSDA(SDA_PIN);
  I2C_BUS.setSCL(SCL_PIN);
  I2C_BUS.begin();
}

void loop() {
  int found = 0;
  Serial.print("Scan:");
  for (uint8_t addr = 0x08; addr < 0x78; addr++) {
    I2C_BUS.beginTransmission(addr);
    if (I2C_BUS.endTransmission() == 0) {
      Serial.print(" 0x");
      if (addr < 16) Serial.print('0');
      Serial.print(addr, HEX);
      found++;
    }
  }
  Serial.println(found ? "" : " nothing answered");
  delay(2000);
}
