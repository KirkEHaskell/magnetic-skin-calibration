// Streams one MLX90393 (Adafruit breakout #4022) from an Adafruit KB2040 over USB serial.
//
// Wiring (jumper wires, no STEMMA QT cable):
//   breakout VIN -> KB2040 3V
//   breakout GND -> KB2040 GND
//   breakout SDA -> KB2040 D2  (GPIO2)
//   breakout SCL -> KB2040 D3  (GPIO3)
// The RP2040 routes its hardware I2C to these pins, so no SoftWire library is needed.
// Other valid SDA/SCL pairs: D4/D5 (GPIO4/5), D6/D7, D8/D9, A0/A1 (GPIO26/27).
// Using the STEMMA QT port instead? Set SDA_PIN 12 and SCL_PIN 13.
//
// Arduino IDE setup:
//   Board:   "Adafruit KB2040" from the "Raspberry Pi Pico/RP2040" package (Earle Philhower)
//   Library: "Adafruit MLX90393" (Library Manager; also installs its dependencies)
//
// Output: one line per sample, in mT, readable by the Serial Plotter and Serial Monitor:
//   Bx:0.123,By:-0.045,Bz:1.234,sat:0
// Send 'z' in the Serial Monitor to zero the readings (no magnet movement = 0).
// Send 'a' to average the next 200 raw readings (~4 s) and print them in microtesla.
// sat:1 means an axis is near its limit and the reading can't be trusted.

#include <Wire.h>
#include <Adafruit_MLX90393.h>

const uint8_t SDA_PIN = 2;  // GPIO numbers
const uint8_t SCL_PIN = 3;

// The RP2040 has two I2C blocks. SDA on GPIO 0, 4, 8, 12, 16, 20, 28 belongs to I2C0 (Wire);
// SDA on GPIO 2, 6, 10, 14, 18, 26 belongs to I2C1 (Wire1). SCL is always the next GPIO up.
TwoWire &I2C_BUS = (SDA_PIN % 4 == 0) ? Wire : Wire1;

Adafruit_MLX90393 mlx;

// Widest range: GAIN_SEL 0 (the library names it GAIN_5X, but it is the least sensitive
// setting) with 17-bit resolution gives about +-49 mT on X/Y and +-79 mT on Z.
// The library default (GAIN_1X, 16-bit) saturates near 5 mT, far too low with a magnet.
const float XY_LIMIT_UT = 47000.0;  // flag saturation a little below the limits
const float Z_LIMIT_UT = 76000.0;

float zero_x = 0, zero_y = 0, zero_z = 0;
bool zero_next = false;

// 'a' averages the next AVG_N raw readings (no zero applied) and prints them in microtesla.
const int AVG_N = 200;
int avg_left = 0;
double sum_x = 0, sum_y = 0, sum_z = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);  // wait for the Serial Monitor to open

  I2C_BUS.setSDA(SDA_PIN);
  I2C_BUS.setSCL(SCL_PIN);

  // The MLX90393's address depends on the chip variant and the breakout's address jumpers
  // (this breakout answered at 0x18). Probe with plain Wire first: calling mlx.begin_I2C()
  // more than once crashes, because the library reuses a pointer it has just deleted.
  I2C_BUS.begin();
  const uint8_t addrs[] = {0x18, 0x19, 0x1A, 0x1B, 0x0C, 0x0D, 0x0E, 0x0F};
  uint8_t addr = 0;
  for (uint8_t a : addrs) {
    I2C_BUS.beginTransmission(a);
    if (I2C_BUS.endTransmission() == 0) {
      addr = a;
      break;
    }
  }
  if (addr == 0 || !mlx.begin_I2C(addr, &I2C_BUS)) {
    Serial.println("MLX90393 not found. Run i2c_scanner.ino to check the wiring.");
    while (true) delay(100);
  }
  Serial.print("# MLX90393 found at 0x");
  Serial.println(addr, HEX);

  mlx.setGain(MLX90393_GAIN_5X);
  mlx.setResolution(MLX90393_X, MLX90393_RES_17);
  mlx.setResolution(MLX90393_Y, MLX90393_RES_17);
  mlx.setResolution(MLX90393_Z, MLX90393_RES_17);

  // Noise vs speed: FILTER_3 + OSR_2 takes ~8 ms per reading (~50 Hz with library overhead).
  // Raise either for less noise, lower for more speed.
  mlx.setOversampling(MLX90393_OSR_2);
  mlx.setFilter(MLX90393_FILTER_3);

  Serial.println("# MLX90393 ready. Units mT. Send 'z' to zero.");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'z' || c == 'Z') zero_next = true;
    if (c == 'a' || c == 'A') {
      avg_left = AVG_N;
      sum_x = sum_y = sum_z = 0;
    }
  }

  float x, y, z;  // microtesla
  if (!mlx.readData(&x, &y, &z)) {
    Serial.println("# read failed");
    delay(100);
    return;
  }

  if (zero_next) {
    zero_x = x;
    zero_y = y;
    zero_z = z;
    zero_next = false;
  }

  if (avg_left > 0) {
    sum_x += x;
    sum_y += y;
    sum_z += z;
    if (--avg_left == 0) {
      Serial.print("# avg of ");
      Serial.print(AVG_N);
      Serial.print(" raw readings (uT): Bx ");
      Serial.print(sum_x / AVG_N, 1);
      Serial.print("  By ");
      Serial.print(sum_y / AVG_N, 1);
      Serial.print("  Bz ");
      Serial.println(sum_z / AVG_N, 1);
    }
  }

  bool sat = fabs(x) > XY_LIMIT_UT || fabs(y) > XY_LIMIT_UT || fabs(z) > Z_LIMIT_UT;

  Serial.print("Bx:");
  Serial.print((x - zero_x) / 1000.0, 3);
  Serial.print(",By:");
  Serial.print((y - zero_y) / 1000.0, 3);
  Serial.print(",Bz:");
  Serial.print((z - zero_z) / 1000.0, 3);
  Serial.print(",sat:");
  Serial.println(sat ? 1 : 0);
}
