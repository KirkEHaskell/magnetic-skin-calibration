// Streams the five MLX90393s on a ReSkin 5X board (eSkin-v1.0) from an Adafruit KB2040.
//
// Board: github.com/raunaqbhirangi/reskin_sensor/tree/main/circuits. All five chips share
// one I2C bus with 4.7k pull-ups on the board. Addresses depend on the chip variants used:
//   ReSkin BOM (PCBWay order): 0x0C center, 0x10-0x13 outer
//   AliExpress eSkin-v1.0:     0x0C 0x0D 0x0E 0x0F 0x18 (packaging shows "C D / E F / 18")
// So the sketch scans every MLX90393 address and uses the first five that answer.
//
// eSkin-v1.0 positions, mapped with a magnet (top view, connector toward you):
//          F
//     E    C    D
//          18
//      (connector)
// Labels below use these names; unknown addresses (e.g. the PCBWay boards, not mapped yet)
// print as their hex address instead.
//
// Wiring: the board's 4-pin cable into the KB2040's STEMMA QT port (GPIO12 SDA / GPIO13 SCL).
//
// Arduino IDE setup is the same as mlx90393_stream.ino (Adafruit MLX90393 library).
// This uses that library, not the tesshellebrekers fork the ReSkin firmware needs.
//
// Output, one line per sample of all chips (~45 Hz), in mT, rotated into one board frame
// (see Z_SIGN below; uppercase labels):
//   X_ctr:..,Y_ctr:..,Z_ctr:..,X_rgt:.., ... ,sat:0
// Send 'w' to toggle raw chip axes (lowercase labels), as each chip reports them.
// Send 'c', 'f', 'n', 'l' or 'r' to show only that chip (center, far, near, left, right),
// '1'-'5' to pick a chip by its startup number, or 'a' to show all chips again.
// Send 'b' to toggle Bz-only output (5 traces, easier to read in the Serial Plotter).
// Send 'z' to zero all readings. sat:1 means some axis on a shown chip is near its limit.

#include <Wire.h>
#include <Adafruit_MLX90393.h>

const uint8_t SDA_PIN = 12;  // STEMMA QT port; both pins belong to I2C0 (Wire)
const uint8_t SCL_PIN = 13;
TwoWire &I2C_BUS = (SDA_PIN % 4 == 0) ? Wire : Wire1;

const int N = 5;
uint8_t ADDRS[N];  // filled by the scan in setup()
Adafruit_MLX90393 mlx[N];
bool ok[N];  // chip answered and configured

// Same widest-range settings as mlx90393_stream.ino: about +-49 mT X/Y, +-79 mT Z.
const float XY_LIMIT_UT = 47000.0;
const float Z_LIMIT_UT = 76000.0;
const mlx90393_filter FILTER = MLX90393_FILTER_3;
const mlx90393_oversampling OSR = MLX90393_OSR_2;

float zero[N][3];
bool zero_next = false;
bool bz_only = false;
int show = -1;  // index of the one chip to print, or -1 for all

bool raw = false;  // true: print each chip's own axes instead of the board frame

// Board frame (top view, connector toward you): X right, Y away from the connector, Z up
// out of the sensor side. The chips are turned in 90-degree steps on the board (same pattern
// as the ReSkin pick-and-place file), so each chip's x/y point a different way. Measured
// with a magnet on 2026-10-30, the chip x axes point:
//   lft +X   ctr +Y   rgt +Y   far -Y   near -X
// and every chip's reported z is positive pointing down, with y = 90 deg counterclockwise
// from x seen from the top (left-handed with that z). Same chip, same convention, five times.
const int Z_SIGN = -1;  // board Z = Z_SIGN * chip z
// Extra quarter turns applied to every chip. The first board-frame test (magnet beside the
// board) showed all five chips agreeing but with +X pointing left and +Y toward the
// connector, i.e. the x directions above were read off backwards; 2 turns them all 180 deg.
const int BOARD_QUARTER = 2;

// eSkin-v1.0 positions; 'key' is the serial command that shows only that chip, 'quarter'
// is how many 90-degree counterclockwise turns (top view) the chip's x is from board +X.
struct Pos {
  uint8_t addr;
  char key;
  const char *name;
  int quarter;
};
const Pos POSITIONS[] = {{0x0C, 'c', "ctr", 1}, {0x0D, 'r', "rgt", 1}, {0x0E, 'l', "lft", 0},
                         {0x0F, 'f', "far", 3}, {0x18, 'n', "near", 2}};

const Pos *findPos(uint8_t addr) {
  for (const Pos &p : POSITIONS)
    if (p.addr == addr) return &p;
  return nullptr;
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);

  I2C_BUS.setSDA(SDA_PIN);
  I2C_BUS.setSCL(SCL_PIN);
  I2C_BUS.begin();
  I2C_BUS.setClock(400000);

  // MLX90393 variants sit at 0x0C, 0x10, 0x14 or 0x18, each plus 0-3 from the A0/A1 pins.
  // Probe with plain Wire first and call begin_I2C() once per chip
  // (calling it twice on the same object crashes).
  int n_addr = 0;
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
    }
    const Pos *p = findPos(ADDRS[i]);
    Serial.print("# ");
    Serial.print(i + 1);
    Serial.print(": 0x");
    if (ADDRS[i] < 16) Serial.print('0');
    Serial.print(ADDRS[i], HEX);
    if (p) {
      Serial.print(' ');
      Serial.print(p->name);
      Serial.print(" ('");
      Serial.print(p->key);
      Serial.print("')");
    }
    Serial.println(ok[i] ? "  ok" : "  answered but setup failed");
  }
  if (found == 0) {
    Serial.println("No chips found. Run i2c_scanner.ino (pins 12/13) to check the cable.");
    while (true) delay(100);
  }
  Serial.print("# ");
  Serial.print(found);
  Serial.println(" of 5 chips ready. Units mT. 'z' zeros, 'b' toggles Bz only,");
  Serial.println("# c/f/n/l/r or 1-5 shows one chip, 'a' shows all, 'w' toggles raw chip axes.");
}

void printLabel(char axis, uint8_t addr) {
  Serial.print(axis);
  Serial.print('_');
  const Pos *p = findPos(addr);
  if (p) {
    Serial.print(p->name);
    Serial.print(':');
    return;
  }
  if (addr < 16) Serial.print('0');
  Serial.print(addr, HEX);
  Serial.print(':');
}

void loop() {
  sleep_ms(100);
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'z' || c == 'Z') zero_next = true;
    if (c == 'b' || c == 'B') bz_only = !bz_only;
    if (c == 'a' || c == 'A') show = -1;
    if (c == 'w' || c == 'W') raw = !raw;
    if (c >= '1' && c <= '0' + N && ok[c - '1']) show = c - '1';
    for (int i = 0; i < N; i++) {
      const Pos *p = findPos(ADDRS[i]);
      if (ok[i] && p && tolower(c) == p->key) show = i;
    }
  }

  // Start all five conversions, wait once, then read them all, so the chips sample
  // at the same moment instead of one after another.
  for (int i = 0; i < N; i++)
    if (ok[i]) mlx[i].startSingleMeasurement();
  delay(mlx90393_tconv[FILTER][OSR] + 10);  // the library's own wait, including its +10 ms

  bool sat = false;
  for (int i = 0; i < N; i++) {
    if (!ok[i]) continue;
    float b[3];  // microtesla
    if (!mlx[i].readMeasurement(&b[0], &b[1], &b[2])) {
      Serial.print("# read failed 0x");
      Serial.println(ADDRS[i], HEX);
      continue;
    }
    if (zero_next)
      for (int k = 0; k < 3; k++) zero[i][k] = b[k];
    if (show >= 0 && i != show) continue;
    sat |= fabs(b[0]) > XY_LIMIT_UT || fabs(b[1]) > XY_LIMIT_UT || fabs(b[2]) > Z_LIMIT_UT;

    float c[3];  // zeroed chip-axis reading
    for (int k = 0; k < 3; k++) c[k] = b[k] - zero[i][k];
    const Pos *p = findPos(ADDRS[i]);
    float out[3] = {c[0], c[1], c[2]};
    const char *axes = "xyz";  // lowercase = chip axes, uppercase = board frame
    if (!raw && p) {
      // Turn the chip's (x, y) counterclockwise by quarter * 90 degrees into the board frame.
      switch ((p->quarter + BOARD_QUARTER) % 4) {
        case 0: out[0] = c[0];  out[1] = c[1];  break;
        case 1: out[0] = -c[1]; out[1] = c[0];  break;
        case 2: out[0] = -c[0]; out[1] = -c[1]; break;
        case 3: out[0] = c[1];  out[1] = -c[0]; break;
      }
      out[2] = Z_SIGN * c[2];
      axes = "XYZ";
    }
    for (int k = bz_only ? 2 : 0; k < 3; k++) {
      printLabel(axes[k], ADDRS[i]);
      Serial.print(out[k] / 1000.0, 3);
      Serial.print(',');
    }
  }
  zero_next = false;
  Serial.print("sat:");
  Serial.println(sat ? 1 : 0);
}
