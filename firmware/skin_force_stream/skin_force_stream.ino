// Skin + load cell on one KB2040, one line per sample, for host/collect.py.
//
// Skin: eSkin-v1.0 (ReSkin 5X clone), 5 x MLX90393 on the STEMMA QT port (GPIO12 SDA / 13 SCL).
//   Same settings and board-frame rotation as reskin5x_stream.ino (see that file for how the
//   rotation was measured): gain 5x, 17-bit, filter 3, oversampling 2, values in mT.
// Load cell: HX711, DT -> D3, SCK -> D2, VCC -> 3V3 (same as hx711_test.ino). Raw counts, not
//   zeroed: the host tares before every press. Pressing reads NEGATIVE on this rig.
//
// Output (~40 lines/s; the HX711 itself updates at 10 or 80 Hz depending on the board):
//   X_ctr:..,Y_ctr:..,Z_ctr:..,X_rgt:.., ... ,Z_near:..,F:<counts>,Fn:<n>,sat:0
// Fn counts HX711 conversions since boot, so the host can tell a new force sample from a
// repeated one. F:nan means the HX711 has not answered yet. Lines starting with '#' are info.
//
// Dec 6 2026 additions (old hosts ignore the new fields, they only look up the keys they know):
//   T_<pos>:<deg C>  each chip's own temperature sensor, refreshed round robin (one chip every
//                    TEMP_EVERY_MS, so each chip about once a second; nan until its first read).
//                    T = 25 + (TDATA - TREF) / 45.2 C, TREF = the chip's factory register 0x24.
//   Two boards: the AliExpress eSkin-v1.0 clone (0x0C ctr, 0x0D rgt, 0x0E lft, 0x0F far, 0x18 near)
//   and the PCBWay ReSkin build (0x0C + 0x10-0x13). The ReSkin outer chips are NOT mapped to
//   positions yet: until they are (host/board_map.py), they print as X_10.. and the host refuses
//   to collect. Prints "# board: clone (eSkin-v1.0)" or "# board: reskin (PCBWay)" at startup and every 10 s.

#include <Wire.h>
#include <Adafruit_MLX90393.h>

// ---- skin ----
const uint8_t SDA_PIN = 12;
const uint8_t SCL_PIN = 13;
TwoWire &I2C_BUS = Wire;

const int N = 5;
uint8_t ADDRS[N];
Adafruit_MLX90393 mlx[N];
bool ok[N];
int n_addr = 0;

const float XY_LIMIT_UT = 47000.0;
const float Z_LIMIT_UT = 76000.0;
const mlx90393_filter FILTER = MLX90393_FILTER_3;
const mlx90393_oversampling OSR = MLX90393_OSR_2;
const int Z_SIGN = -1;
const int BOARD_QUARTER = 2;

struct Pos {
  uint8_t addr;
  const char *name;
  int quarter;
};
const Pos POSITIONS[] = {{0x0C, "ctr", 1}, {0x0D, "rgt", 1}, {0x0E, "lft", 0},
                         {0x0F, "far", 3}, {0x18, "near", 2},
                         // PCBWay ReSkin board (0x0C ctr shared), mapped Dec 6 2026 with host/board_map.py
                         // (magnet on each chip). Rotations ASSUMED = the clone's; check with a skin's rest field.
                         {0x10, "near", 2}, {0x11, "rgt", 1}, {0x12, "lft", 0}, {0x13, "far", 3}};

const Pos *findPos(uint8_t addr) {
  for (const Pos &p : POSITIONS)
    if (p.addr == addr) return &p;
  return nullptr;
}

// ---- chip temperature (the library reads X/Y/Z only, so raw MLX90393 commands) ----
const unsigned long TEMP_EVERY_MS = 200;
uint16_t tref[N];
float tempC[N];
int t_next = 0;
unsigned long t_last = 0;
const char *BOARD = "clone (eSkin-v1.0)";
unsigned long board_last = 0;  // the board line is repeated every 10 s: the host may connect after boot

// One command + reply, like the library's transceive(): returns status >> 2 (0 = OK, 0x08 = in
// single-measurement mode), 0xFF on a bus error.
uint8_t mlxRaw(uint8_t addr, const uint8_t *tx, uint8_t txlen, uint8_t *rx, uint8_t rxlen) {
  I2C_BUS.beginTransmission(addr);
  I2C_BUS.write(tx, txlen);
  if (I2C_BUS.endTransmission() != 0) return 0xFF;
  uint8_t n = rxlen + 1;
  if (I2C_BUS.requestFrom(addr, n) != n) return 0xFF;
  uint8_t status = I2C_BUS.read();
  for (uint8_t i = 0; i < rxlen; i++) rx[i] = I2C_BUS.read();
  return status >> 2;
}

// ---- load cell ----
const uint8_t DT_PIN = 3;
const uint8_t SCK_PIN = 2;
long force_counts = 0;
unsigned long force_n = 0;

// Reads one HX711 conversion if one is ready; never waits. Channel A, gain 128.
void pollHX711() {
  if (digitalRead(DT_PIN) == HIGH) return;
  uint32_t v = 0;
  noInterrupts();  // SCK high for over 60 us would power the chip down
  for (int i = 0; i < 25; i++) {
    digitalWrite(SCK_PIN, HIGH);
    delayMicroseconds(1);
    if (i < 24) v = (v << 1) | digitalRead(DT_PIN);
    digitalWrite(SCK_PIN, LOW);
    delayMicroseconds(1);
  }
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;
  force_counts = (int32_t)v;
  force_n++;
}

void pollHX711();

// One chip's temperature, round robin; only called while every chip is idle (after its X/Y/Z read).
void pollTemp() {
  if (n_addr == 0 || millis() - t_last < TEMP_EVERY_MS) return;
  t_last = millis();
  int i = t_next;
  t_next = (t_next + 1) % n_addr;
  if (!ok[i] || tref[i] == 0) return;
  const uint8_t sm = 0x31, rm = 0x41;  // start / read measurement, T only
  uint8_t rx[2];
  if (mlxRaw(ADDRS[i], &sm, 1, rx, 0) != 0x08) return;
  unsigned long until = micros() + 3000;  // T conversion is well under 1 ms at OSR2 = 0
  while ((long)(micros() - until) < 0) pollHX711();
  if (mlxRaw(ADDRS[i], &rm, 1, rx, 2) != 0) return;
  uint16_t td = ((uint16_t)rx[0] << 8) | rx[1];
  tempC[i] = 25.0 + ((float)td - (float)tref[i]) / 45.2;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);

  pinMode(SCK_PIN, OUTPUT);
  digitalWrite(SCK_PIN, LOW);
  pinMode(DT_PIN, INPUT_PULLUP);  // unplugged DT reads high = never ready

  I2C_BUS.setSDA(SDA_PIN);
  I2C_BUS.setSCL(SCL_PIN);
  I2C_BUS.begin();
  I2C_BUS.setClock(400000);

  // Probe with plain Wire, then begin_I2C() once per chip (twice crashes the library).
  for (uint8_t a = 0x0C; a <= 0x1B && n_addr < N; a++) {
    I2C_BUS.beginTransmission(a);
    if (I2C_BUS.endTransmission() == 0) ADDRS[n_addr++] = a;
  }
  int found = 0;
  for (int i = 0; i < n_addr; i++) {
    ok[i] = mlx[i].begin_I2C(ADDRS[i], &I2C_BUS);
    if (ok[i]) {
      mlx[i].setGain(MLX90393_GAIN_5X);
      mlx[i].setResolution(MLX90393_X, MLX90393_RES_17);
      mlx[i].setResolution(MLX90393_Y, MLX90393_RES_17);
      mlx[i].setResolution(MLX90393_Z, MLX90393_RES_17);
      mlx[i].setOversampling(OSR);
      mlx[i].setFilter(FILTER);
      found++;
      const uint8_t rr[2] = {0x50, 0x24 << 2};  // read register 0x24 = TREF
      uint8_t rx[2];
      tref[i] = (mlxRaw(ADDRS[i], rr, 2, rx, 2) == 0) ? (((uint16_t)rx[0] << 8) | rx[1]) : 0;
    }
    tempC[i] = NAN;
    const Pos *p = findPos(ADDRS[i]);
    Serial.print("# chip 0x");
    Serial.print(ADDRS[i], HEX);
    Serial.print(' ');
    Serial.print(p ? p->name : "?");
    Serial.print(ok[i] ? " ok" : " setup failed");
    Serial.print(", TREF ");
    Serial.println(tref[i]);
  }
  bool reskin = false, unmapped = false;
  for (int i = 0; i < n_addr; i++) {
    reskin |= ADDRS[i] >= 0x10 && ADDRS[i] <= 0x13;
    unmapped |= findPos(ADDRS[i]) == nullptr;
  }
  BOARD = reskin ? "reskin (PCBWay)" : "clone (eSkin-v1.0)";
  Serial.print("# board: ");
  Serial.println(BOARD);
  if (unmapped) Serial.println("# WARNING: chips without a position (printed as X_<hex>): run host/board_map.py");
  Serial.print("# skin_force_stream: ");
  Serial.print(found);
  Serial.println(" of 5 chips ready, mT; F = raw HX711 counts");

  unsigned long t0 = millis();
  while (force_n == 0 && millis() - t0 < 1000) pollHX711();
  Serial.println(force_n ? "# HX711 ok" : "# HX711 not answering: check DT->D3, SCK->D2, VCC, GND");
}

void printLabel(char axis, uint8_t addr) {
  Serial.print(axis);
  Serial.print('_');
  const Pos *p = findPos(addr);
  if (p) {
    Serial.print(p->name);
  } else {
    if (addr < 16) Serial.print('0');
    Serial.print(addr, HEX);
  }
  Serial.print(':');
}

void loop() {
  for (int i = 0; i < n_addr; i++)
    if (ok[i]) mlx[i].startSingleMeasurement();
  // Conversion wait (same as the library's, +10 ms), polling the HX711 meanwhile.
  unsigned long until = micros() + (unsigned long)((mlx90393_tconv[FILTER][OSR] + 10) * 1000);
  while ((long)(micros() - until) < 0) pollHX711();

  // Read every chip first, print only if all reads worked, so every data line is complete.
  float bb[N][3];
  for (int i = 0; i < n_addr; i++) {
    if (ok[i] && !mlx[i].readMeasurement(&bb[i][0], &bb[i][1], &bb[i][2])) {
      Serial.print("# read failed 0x");
      Serial.println(ADDRS[i], HEX);
      return;
    }
  }

  bool sat = false;
  for (int i = 0; i < n_addr; i++) {
    if (!ok[i]) continue;
    float *b = bb[i];
    sat |= fabs(b[0]) > XY_LIMIT_UT || fabs(b[1]) > XY_LIMIT_UT || fabs(b[2]) > Z_LIMIT_UT;
    const Pos *p = findPos(ADDRS[i]);
    float out[3] = {b[0], b[1], b[2]};
    if (p) {
      switch ((p->quarter + BOARD_QUARTER) % 4) {
        case 0: out[0] = b[0];  out[1] = b[1];  break;
        case 1: out[0] = -b[1]; out[1] = b[0];  break;
        case 2: out[0] = -b[0]; out[1] = -b[1]; break;
        case 3: out[0] = b[1];  out[1] = -b[0]; break;
      }
      out[2] = Z_SIGN * b[2];
    }
    for (int k = 0; k < 3; k++) {
      printLabel("XYZ"[k], ADDRS[i]);
      Serial.print(out[k] / 1000.0, 4);
      Serial.print(',');
    }
  }
  for (int i = 0; i < n_addr; i++) {
    Serial.print("T_");
    const Pos *p = findPos(ADDRS[i]);
    if (p) {
      Serial.print(p->name);
    } else {
      if (ADDRS[i] < 16) Serial.print('0');
      Serial.print(ADDRS[i], HEX);
    }
    Serial.print(':');
    Serial.print(tempC[i], 2);
    Serial.print(',');
  }
  pollHX711();
  Serial.print("F:");
  if (force_n) Serial.print(force_counts);
  else Serial.print("nan");
  Serial.print(",Fn:");
  Serial.print(force_n);
  Serial.print(",sat:");
  Serial.println(sat ? 1 : 0);
  pollTemp();
  if (millis() - board_last > 10000) {
    board_last = millis();
    Serial.print("# board: ");
    Serial.println(BOARD);
  }
}
