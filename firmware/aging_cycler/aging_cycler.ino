// Aging rig cycler (cad/aging_rig.py): a KB2040 drives a TB6600-style "MicrostepDriver" box
// (opto-isolated PUL/DIR/ENA inputs, screw terminals) that turns the cam. One cam turn = one press.
// Use its OWN KB2040, not the rig's skin board.
//
// Wiring, "common cathode" (KB2040 pin = RP2040 GPIO number):
//   D2  -> PUL+          PUL-, DIR-, ENA-  -> all to KB2040 GND
//   D3  -> DIR+
//   D4  -> ENA+          (HIGH = motor OFF / free, LOW = motor on; the sketch starts with it OFF)
//   VCC / GND (High Voltage) <- 12-24 V supply (the box has its own capacitor)
//   A+ A- / B+ B- -> the motor's two coils (a multimeter beeps across each coil's pair)
// The inputs are opto-isolated: the KB2040 and the motor supply do NOT share a ground.
// DIP switches: SW1 OFF, SW2 ON, SW3 OFF = 1/8 microstep (1600 pulse/rev, matches MICROSTEPS)
//               SW4 ON, SW5 OFF, SW6 ON = 1.0 A (raise to 1.5 A: ON ON OFF, only if it skips)
// Never plug or unplug the motor while the supply is on: that can kill the driver.
//
// The cam's zero: turn the cam (with the motor released, 'x') until its SET SCREW points straight
// UP at the lever. That is cam angle 0 = the cam's lowest point = tip resting on the skin. Then 'z'.
// From there, in the run direction (the arrow on the cam):
//     0- 48 deg  tip on the skin (end of a press)       110-140  lifted 3 mm (dwell; PARK = 125)
//    48-110      lifting                                 140-310  lowering, slow near contact
//    ~255-360    tip on the skin again (next press)
// A press is counted when the cam passes 90 deg (tip leaving the skin).
//
// Serial commands (115200, end with Enter):
//   ?        status                       x        release the motor (turn by hand; forgets zero)
//   z        zero here (set screw up)     p        park: go to 125 deg (tip lifted)
//   r        run until 's'                n 5000   run 5000 presses, then park
//   s        stop (finishes at park)      v 0.5    speed, turns (presses) per second, 0.05-1.5
//   a 0      go forward to cam angle 0    d        flip the run direction (saved)
//   c        reset the total press count  (the total is saved every 1000 presses and at park)
// Nothing moves after power-up or reset until you send z and then a move command.
// The motor is powered ONLY while turning; it switches off 0.3 s after every stop (at park and at
// angle 0 the cam can't be back-driven by the lever, so it stays put). Keeps the motor cool.
//
// Arduino IDE: board "Adafruit KB2040" (Raspberry Pi Pico/RP2040 package by Earle Philhower).

#include <EEPROM.h>

const int PIN_EN = 4, PIN_STEP = 2, PIN_DIR = 3;
const long MICROSTEPS = 8;
const long SPR = 200 * MICROSTEPS;            // steps per cam turn
const float ACCEL = 2.0f * SPR;               // steps/s^2 (2 turns/s^2)
const float V_START = 0.04f * SPR;           // start/stop speed, steps/s
const long A_COUNT = SPR * 90 / 360;          // count a press here
const long A_PARK = SPR * 125 / 360;          // lifted dwell
const long DWELL_LO = SPR * 112 / 360, DWELL_HI = SPR * 138 / 360;

struct Saved { uint32_t magic; uint32_t total; uint8_t flip; float speed; };
const uint32_t MAGIC = 0xA61C0002;
Saved cfg;

int64_t pos = 0, target = 0;   // steps from zero; always moves forward
bool zeroed = false, moving = false, forever = false, enabled = false, saveDue = false;
float v = 0, vmax;             // steps/s
uint32_t lastStepUs = 0, session = 0, releaseAt = 0;  // motor power off this long after a stop
char line[32]; int lineLen = 0;

long angleSteps() { return (long)(pos % SPR); }
float angleDeg() { return angleSteps() * 360.0f / SPR; }

void save() {
  EEPROM.put(0, cfg);
  EEPROM.commit();
}

void enable(bool on) {
  digitalWrite(PIN_EN, on ? LOW : HIGH);
  enabled = on;
}

int64_t nextAt(int64_t from, long a) {  // first position >= from with angle a
  int64_t q = from - (from % SPR) + a;
  return q < from ? q + SPR : q;
}

float stopDist() { return (v * v - V_START * V_START) / (2 * ACCEL) + 1; }

void startMove(int64_t t, bool runForever) {
  if (!zeroed) { Serial.println("# not zeroed: x, turn the set screw up by hand, then z"); return; }
  forever = runForever;
  target = t;
  if (!forever && target <= pos) return;
  enable(true); releaseAt = 0;
  if (!moving) { v = V_START; lastStepUs = micros(); }
  moving = true;
}

void requestStop() {
  if (!moving) return;
  forever = false;
  target = nextAt(pos + (int64_t)stopDist(), A_PARK);
}

void status() {
  Serial.printf("# %s, zeroed %s, angle %.1f deg, speed %.2f turns/s, dir %s, presses this session %lu, total %lu\n",
                moving ? (forever ? "running" : "moving") : "stopped", zeroed ? "yes" : "NO",
                zeroed ? angleDeg() : NAN, cfg.speed, cfg.flip ? "flipped" : "normal",
                (unsigned long)session, (unsigned long)cfg.total);
}

void doStep() {
  digitalWrite(PIN_STEP, HIGH);
  delayMicroseconds(10);  // TB6600 optos want >= 2.5-5 us
  digitalWrite(PIN_STEP, LOW);
  pos++;
  if (angleSteps() == A_COUNT) {
    session++; cfg.total++;
    if (cfg.total % 1000 == 0) saveDue = true;
    if (session % 50 == 0)
      Serial.printf("press %lu total %lu speed %.2f\n", (unsigned long)session, (unsigned long)cfg.total, cfg.speed);
  }
}

void runMotion() {
  if (!moving) return;
  uint32_t now = micros();
  if ((uint32_t)(now - lastStepUs) < (uint32_t)(1e6f / v)) return;
  lastStepUs = now;
  doStep();
  if (!forever && pos >= target) {
    moving = false; v = 0;
    { long a = angleSteps();  // unpower only where the lever can't turn the cam: the dwell, or
      bool safe = (a >= DWELL_LO && a <= DWELL_HI) || a <= SPR * 40 / 360 || a >= SPR * 315 / 360;
      releaseAt = safe ? millis() + 300 : 0; }  // the tip resting on the skin (cam clear of the lever)
    save();
    Serial.printf("# stopped at %.1f deg, presses this session %lu, total %lu\n", angleDeg(),
                  (unsigned long)session, (unsigned long)cfg.total);
    return;
  }
  bool brake = !forever && (float)(target - pos) <= stopDist();
  if (brake || v > vmax) v = sqrtf(fmaxf(v * v - 2 * ACCEL, V_START * V_START));
  else if (v < vmax) v = fminf(sqrtf(v * v + 2 * ACCEL), vmax);
}

void command(char *s) {
  while (*s == ' ') s++;
  char c = s[0];
  float arg = atof(s + 1);
  bool hasArg = strlen(s) > 1;
  switch (c) {
    case '?': status(); break;
    case 'x':
      if (moving) { Serial.println("# moving: s first"); break; }
      enable(false); zeroed = false;
      Serial.println("# motor released: turn the cam by hand, set screw straight up, then z"); break;
    case 'z':
      if (moving) { Serial.println("# moving: s first"); break; }
      pos = 0; zeroed = true;
      Serial.println("# zero set (cam angle 0, tip resting on the skin). p to lift"); break;
    case 'p': if (!moving) startMove(nextAt(pos + 1, A_PARK), false); break;
    case 'r': startMove(0, true); Serial.println("# running; s to stop"); break;
    case 'n':
      if (moving) { Serial.println("# moving: s first"); break; }
      if (!hasArg || arg < 1) { Serial.println("# n <presses>"); break; }
      startMove(nextAt(pos + 1, A_COUNT) + ((int64_t)arg - 1) * SPR + (A_PARK - A_COUNT), false);
      Serial.printf("# %ld presses, then park\n", (long)arg); break;
    case 's': requestStop(); Serial.println("# stopping at park"); break;
    case 'v':
      if (!hasArg || arg < 0.05f || arg > 1.5f) { Serial.println("# v 0.05 .. 1.5"); break; }
      cfg.speed = arg; vmax = cfg.speed * SPR; save(); status(); break;
    case 'a':
      if (moving) { Serial.println("# moving: s first"); break; }
      if (!hasArg || arg < 0 || arg >= 360) { Serial.println("# a <0-359 deg>"); break; }
      startMove(nextAt(pos + 1, (long)(arg * SPR / 360)), false); break;
    case 'd':
      if (moving) { Serial.println("# moving: s first"); break; }
      cfg.flip = !cfg.flip; digitalWrite(PIN_DIR, cfg.flip ? HIGH : LOW); save(); status(); break;
    case 'c': cfg.total = 0; session = 0; save(); status(); break;
    default: if (c) Serial.println("# ? z x p r n s v a d c");
  }
}

void setup() {
  pinMode(PIN_EN, OUTPUT); enable(false);   // motor off until z
  pinMode(PIN_STEP, OUTPUT); digitalWrite(PIN_STEP, LOW);
  pinMode(PIN_DIR, OUTPUT);
  Serial.begin(115200);
  EEPROM.begin(256);
  EEPROM.get(0, cfg);
  if (cfg.magic != MAGIC || !(cfg.speed >= 0.05f && cfg.speed <= 1.5f)) cfg = {MAGIC, 0, 0, 0.5f};
  vmax = cfg.speed * SPR;
  digitalWrite(PIN_DIR, cfg.flip ? HIGH : LOW);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  Serial.println("# aging cycler. Motor OFF. x (already off), turn the cam's set screw straight up, z, then p / n / r");
  status();
}

void loop() {
  runMotion();
  if (!moving && enabled && releaseAt && (int32_t)(millis() - releaseAt) >= 0) { enable(false); releaseAt = 0; }
  if (saveDue && !moving) saveDue = false;  // a stop already saved
  if (saveDue && angleSteps() >= DWELL_LO && angleSteps() <= DWELL_HI) { saveDue = false; save(); }
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') { line[lineLen] = 0; if (lineLen) command(line); lineLen = 0; }
    else if (lineLen < (int)sizeof(line) - 1) line[lineLen++] = ch;
  }
}
