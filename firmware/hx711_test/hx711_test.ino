// Wiring check for a 4-wire load cell on an HX711 amplifier board, read by an Adafruit KB2040.
//
// Wiring (as built, Nov 2026):
//   load cell red -> E+   black -> E-   white -> A+   green -> A-
//   HX711 VCC -> 3V3   GND -> GND   DT -> D3   SCK -> D2
// Most cells are color coded green = A+, white = A-. This one is wired the other way round,
// which only flips the sign of the reading (pressing reads negative). Harmless.
//
// The HX711 isn't I2C: it has its own two-wire protocol, bit-banged below, so no library.
//
// On startup (and when you send 't') the sketch runs three checks:
//   1. HX711 answers: DT goes low within 1 s.          fails -> VCC/GND/DT/SCK wiring
//   2. Rest reading: not stuck at a limit, low noise.  fails -> A+/A- solder joints
//   3. Press test: the reading moves when you press.    fails -> E+/E- solder joints
// Then it streams one line per sample (~10 Hz) for the Serial Plotter:
//   load:<counts from zero>,jump:<0 or 1>
// jump:1 marks a sample-to-sample step much bigger than the rest noise. Without touching
// the cell, wiggle each wire at its solder joint: a good joint stays at jump:0.
// Send 'z' to re-zero, 't' to rerun the checks.
//
// Calibration to kg: with nothing on the cell send 'z', put a known mass on the free end,
// then send c<grams> (e.g. c500). The sketch prints COUNTS_PER_KG; paste it below so it
// survives a reset. Once calibrated the stream prints kg:<mass> instead of load:<counts>.

// Counts per kg for this cell and HX711. 0 = uncalibrated. Negative is fine (white on A+).
float COUNTS_PER_KG = 0;

const uint8_t DT_PIN = 3;
const uint8_t SCK_PIN = 2;

const long FULL_SCALE = 8388607;  // 24-bit signed limit
const long RAIL_MARGIN = 1000;    // this close to the limit counts as stuck there
const float NOISE_GOOD = 1000;    // rest noise (std, counts) below this is normal
const float NOISE_BAD = 20000;    // above this an input is floating
const long PRESS_MIN = 5000;      // smallest believable response to a press

long zero_counts = 0;
float rest_noise = NOISE_GOOD;
long last = 0;

bool waitReady(unsigned long timeout_ms) {
  unsigned long t0 = millis();
  while (digitalRead(DT_PIN) == HIGH) {
    if (millis() - t0 > timeout_ms) return false;
    delay(1);
  }
  return true;
}

// One conversion, channel A at gain 128. SCK high for over 60 us powers the chip down, so
// interrupts are off while clocking.
bool readRaw(long &value, unsigned long timeout_ms = 500) {
  if (!waitReady(timeout_ms)) return false;
  uint32_t v = 0;
  noInterrupts();
  for (int i = 0; i < 25; i++) {  // 24 data bits, then a 25th pulse selects A / 128 again
    digitalWrite(SCK_PIN, HIGH);
    delayMicroseconds(1);
    if (i < 24) v = (v << 1) | digitalRead(DT_PIN);
    digitalWrite(SCK_PIN, LOW);
    delayMicroseconds(1);
  }
  interrupts();
  if (v & 0x800000) v |= 0xFF000000;  // sign-extend 24 to 32 bits
  value = (int32_t)v;
  return true;
}

struct Stats {
  int n;
  double mean, std;
  long lo, hi;
};
Stats sample(int n);  // declared here so the Arduino IDE's auto prototype doesn't land above Stats

// n samples, or fewer if the HX711 stops answering.
Stats sample(int n) {
  Stats s = {0, 0, 0, FULL_SCALE, -FULL_SCALE - 1};
  double sum = 0, sum2 = 0;
  for (int i = 0; i < n; i++) {
    long x;
    if (!readRaw(x)) break;
    s.n++;
    sum += x;
    sum2 += (double)x * x;
    s.lo = min(s.lo, x);
    s.hi = max(s.hi, x);
  }
  if (s.n > 0) {
    s.mean = sum / s.n;
    s.std = sqrt(max(0.0, sum2 / s.n - s.mean * s.mean));
  }
  return s;
}

bool atRail(long x) { return x >= FULL_SCALE - RAIL_MARGIN || x <= -FULL_SCALE + RAIL_MARGIN; }

void runChecks() {
  Serial.println("#");
  Serial.println("# ---- HX711 load cell check ----");

  // Reset: SCK high > 60 us powers the chip down, low powers it back up.
  digitalWrite(SCK_PIN, HIGH);
  delayMicroseconds(100);
  digitalWrite(SCK_PIN, LOW);

  // 1. Does the HX711 answer at all?
  if (!waitReady(1000)) {
    Serial.println("# 1 FAIL: HX711 never signaled ready (DT stayed high).");
    Serial.println("#   Check VCC->3V3, GND->GND, DT->D3, SCK->D2 (DT and SCK swapped is common).");
    return;
  }
  Serial.println("# 1 ok: HX711 answers.");

  // 2. Rest reading, hands off.
  Serial.println("# 2 Hands off the cell, reading for ~4 s...");
  Stats rest = sample(40);
  if (rest.n < 40) {
    Serial.println("# 2 FAIL: HX711 stopped answering mid-read. Check the DT and SCK wires.");
    return;
  }
  Serial.print("#   mean ");
  Serial.print(rest.mean, 0);
  Serial.print("  noise ");
  Serial.print(rest.std, 0);
  Serial.print("  range ");
  Serial.print(rest.lo);
  Serial.print(" .. ");
  Serial.println(rest.hi);

  bool ok = true;
  if (atRail(rest.lo) || atRail(rest.hi)) {
    Serial.println("# 2 FAIL: reading stuck at the ADC limit.");
    Serial.println("#   A+ or A- is open or touching E+/E-. Check those two solder joints.");
    ok = false;
  } else if (rest.std == 0) {
    Serial.println("# 2 FAIL: every reading identical. DT or SCK is stuck; check those wires.");
    ok = false;
  } else if (rest.std > NOISE_BAD) {
    Serial.println("# 2 FAIL: very noisy, an input is floating. Check the A+ and A- solder joints.");
    ok = false;
  } else if (rest.std > NOISE_GOOD) {
    Serial.println("# 2 WARN: noisier than normal. Reflow suspect joints; keep the cell wires short.");
  } else {
    Serial.println("# 2 ok: steady reading, normal noise.");
  }
  if (fabs(rest.mean) > FULL_SCALE / 2)
    Serial.println("#   note: offset is over half of full scale. A gauge may be damaged or E-/A- mixed up.");
  rest_noise = max((float)rest.std, 50.0f);
  zero_counts = lround(rest.mean);
  if (!ok) return;

  // 3. Press test.
  Serial.println("# 3 PRESS the free end of the cell now and hold it (5 s)...");
  long peak = 0;
  for (int i = 0; i < 50; i++) {
    long x;
    if (!readRaw(x)) break;
    long d = x - zero_counts;
    if (labs(d) > labs(peak)) peak = d;
  }
  long needed = max(PRESS_MIN, (long)(20 * rest_noise));
  Serial.print("#   biggest change ");
  Serial.print(peak);
  Serial.print(" counts (need ");
  Serial.print(needed);
  Serial.println(")");
  if (labs(peak) < needed) {
    Serial.println("# 3 FAIL: barely moved. Check the E+ and E- solder joints (no excitation),");
    Serial.println("#   and make sure you pressed the free end, not the end that's held.");
  } else {
    Serial.print("# 3 ok: cell responds. Pressing reads ");
    Serial.println(peak < 0 ? "negative (expected with white on A+)." : "positive.");
  }
  Serial.println("# Streaming. Wiggle each wire at its joint without touching the cell: jump should stay 0.");
  Serial.println("# 'z' re-zeros, 't' reruns the checks, c<grams> calibrates (e.g. c500).");
  printResolution();
  Serial.println("#");
  last = zero_counts;
}

void printResolution() {
  if (COUNTS_PER_KG == 0) return;
  Serial.print("# noise at rest: about ");
  Serial.print(rest_noise / fabs(COUNTS_PER_KG) * 1000, 2);
  Serial.println(" g (1 std)");
}

void zero() {
  Stats s = sample(10);
  if (s.n > 0) zero_counts = lround(s.mean);
  Serial.println("# zeroed");
}

// Known mass on the cell, zeroed beforehand with nothing on it.
void calibrate(float grams) {
  if (grams <= 0) {
    Serial.println("# usage: c<grams>, e.g. c500 with a 500 g mass on the free end");
    return;
  }
  Serial.println("# measuring, keep the mass still...");
  Stats s = sample(20);
  if (s.n < 20) {
    Serial.println("# calibration failed: HX711 stopped answering");
    return;
  }
  double delta = s.mean - zero_counts;
  if (fabs(delta) < PRESS_MIN) {
    Serial.println("# barely changed from zero. Send 'z' with nothing on the cell first,");
    Serial.println("#   and put the mass on the free end.");
    return;
  }
  COUNTS_PER_KG = delta / (grams / 1000.0);
  Serial.print("# COUNTS_PER_KG = ");
  Serial.print(COUNTS_PER_KG, 1);
  Serial.println("   <- paste this into the sketch");
  printResolution();
}

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  pinMode(SCK_PIN, OUTPUT);
  digitalWrite(SCK_PIN, LOW);
  pinMode(DT_PIN, INPUT_PULLUP);  // a disconnected DT then reads high, i.e. "never ready"
  runChecks();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'z' || c == 'Z') zero();
    if (c == 't' || c == 'T') runChecks();
    if (c == 'c' || c == 'C') calibrate(Serial.parseFloat());
  }

  long x;
  if (!readRaw(x)) {
    Serial.println("# no data from HX711 (DT stuck high)");
    return;
  }
  bool jump = labs(x - last) > max(2000.0f, 10 * rest_noise);
  last = x;
  if (COUNTS_PER_KG == 0) {
    Serial.print("load:");
    Serial.print(x - zero_counts);
  } else {
    Serial.print("kg:");
    Serial.print((x - zero_counts) / COUNTS_PER_KG, 4);
  }
  Serial.print(",jump:");
  Serial.println(jump ? 1 : 0);
}
