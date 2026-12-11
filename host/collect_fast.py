#Kirks epic list of locations.


#first indenter it seems...
#X=182.74 Y=126.40 Z=100 (99.35)
#seccond indenter
#X=57.20 Y=226.25 Z=100 (99.60)
#Flat top
#X182.74 Y226.25 Z90.60


"""collect_fast.py (Dec 3 2026): collect.py plus four speed options, all OFF unless asked for.
With none of the flags below it presses exactly like collect.py (same moves, same seed -> same order).
  --sweep     after the baseline, ONE smooth Z move down at FEED_SWEEP (0.5 mm/s) instead of
              0.1 mm steps, recording the whole time; the load cell is watched on every sample and
              M410 (quick stop) ends the move at FORCE_STOP_G, MAX_DEPTH past contact, or no contact
              SEARCH_BELOW under the calibrated height (same limits as the steps). Then one smooth
              move back up, stopped once the force is under UNLOAD_MIN_G or at UNLOAD_TO above
              contact. Needs the firmware's emergency parser (checked at start). The samples are cut
              into PRESS_STEP-tall pieces of Z (from the time and FEED_SWEEP) and written to
              steps.csv like stepped presses, so the training scripts read them unchanged; the exact
              sweep timing is saved per press in session.json. Any load cell gap over
              FORCE_STALL_S during a sweep: quick stop, lift, end the session.
  --group N   N presses (different random offsets) per visit to an indenter. REPS stays the
              number of presses per indenter; rounds = REPS / N.
  --route near  each round visits the indenters nearest-first (random jitter ROUTE_JITTER, so the
              order still changes every round) instead of a full shuffle: ~32 instead of ~55 mm of
              travel per visit on CORE 1.
  --low-hops  hop between indenters at the height the sheet model says that exact hop needs
              (3-3.5 mm on CORE 1) instead of always HOP_ABOVE_TIPS (5 mm); between presses on the
              SAME indenter, hop LOCAL_HOP_ABOVE_TIPS (1.5 mm) above the tips. That move stays inside
              the indenter's offset circle, which the OFFSET check already cleared with the skin
              1.5 mm INTO the tips, and the sheet model checks it again with LOCAL_HOP_MARGIN.
  python host/collect_fast.py --sheet core_1 --skin P_R --touchoff --fast --sweep --group 3 \
      --route near --low-hops --set REPS=45 --set OFFSET_MM=7.5 --set MAX_DEPTH=1.0

Data collection on the QUICK 1 sheet: press each indenter with the skin center, record the
skin (5 chips x 3 axes) and the load cell at every Z step.

Hardware: KB2040 running firmware/skin_force_stream (skin on STEMMA QT, HX711 on D3/D2),
Ender-3 V3 SE on USB, QUICK 1 sheet on the base with its arrow pointing to the back.

Before running: printer OFF, push the head all the way LEFT by hand, raise it well clear of the
sheet, then power on. (X can't be homed, so the printer's power-on X = the left end.)

Steps the program walks through:
  1. Checks both streams. Homes Y only (G28 Y). Z is never homed: G92 Z100 makes the current
     height "Z = 100" so the head can move down.
  2. Calibration by eye: you jog the pointer onto the BL spire, the FR spire and the Z pad
     (typed commands, e.g. "x 5" or "y=120"; ? shows them all). From the three points it fits the sheet's position, its small rotation
     relative to the printer, and the height (a plane, so a slightly tilted sheet is fine).
  3. Optional (--touchoff): touches the skin onto the Z pad with the load cell to check the
     eye-calibrated height.
  4. Presses. Every indenter, REPS rounds, shuffled order each round. Before the first press on
     the first press it hovers 3 mm above 3 indenters (2 far corners + the middle) and waits
     for you to look (HOVER_CHECK: --set HOVER_CHECK=all for every one, =off for none).
     One press: travel height -> above the tip -> tare the load cell -> step down until the
     load cell sees contact -> keep stepping MAX_DEPTH past contact (or until FORCE_STOP_G)
     -> step back up -> travel height. Records SETTLE_S after every step for WINDOW_S.
Safety: every Z move down is done in small chunks with a load cell check in between; any
unexpected contact lifts the head and stops. Ctrl+C sends M410 (quick stop) and lifts 3 mm.

Run:
  python host/collect.py --check-board          # streams only, nothing moves
  python host/collect.py --force-cal            # known-mass calibration of the load cell
  python host/collect.py --dry-run              # calibrate, then hover over every target, no presses
  python host/collect.py                        # full session
  python host/collect.py --touchoff --set REPS=5 --set MAX_DEPTH=1.5
  python host/collect.py --sheet variety_3 --touchoff --set OFFSET_MM=3   # off-center presses
  python host/collect.py ... --cal-passes 3   # click every spire 3 times (passes 2-3 blind,
                                              # 'gr' random starts) and fit them all; prints the
                                              # run's calibration error. 6-spire sheets (CORE /
                                              # SIZES / SHAPES) fit all 6 spires even with 1 pass
  python host/collect.py ... --fast     # ~1.5x more presses per hour: shorter settle/record
                                        # windows, unload stops under 15 g (see FAST)
Speed (Nov 2026): between two presses the skin hops at HOP_ABOVE_TIPS (5 mm) instead of the
full TRAVEL_ABOVE_TIPS (15 mm), but only after that exact hop is checked on the sheet's STL
(skin, board and pointer HOP_MARGIN above everything under them); any hop that fails, and every
other move (calibration, pad, the first hover), uses the full travel height. Hovers hop
between each other, and the first press hops from the last hover, the same checked way. Presses
start APPROACH_GAP (0.5 mm) above the calibrated contact, which needs --touchoff (the program
refuses an APPROACH_GAP under 1 mm without it). Approach steps in air record a short window.
Off-center presses (OFFSET_MM > 0): every press moves the skin center a random distance (up to
OFFSET_MM, any direction) from the indenter center. Before anything moves, the program checks
every indenter's whole offset circle against the sheet's STL (cad/check_clearance.py: skin,
board and pointer keep OFFSET_MARGIN sideways room from the spires, the pad and every other
indenter), and checks each picked offset again before the press. OFFSET_MM is capped at
OFFSET_HARD_MAX (7.5 mm), which --set can't change. Up to OFFSET_FREE_MAX (5 mm) every indenter
uses the full OFFSET_MM (as before Nov 29); past that, each indenter only goes as far as keeps its
whole tip 1 mm inside the 20 mm skin (3 mm sphere: 7.5, 8 mm sphere or flat: 5, edges: 5).
Whole-skin presses, ReSkin-style:  --set OFFSET_MM=7.5 --set ONLY=sphere
ONLY (comma list of families or labels, e.g. sphere or sphere_d3,flat_d8) presses only those
indenters; empty = all.
Output: data/collect/<date_time>/ samples.csv (every sample), steps.csv (one row per Z step,
with means and B minus the press baseline), session.json (settings, calibration, per press).
"""
import argparse
import csv
import json
import math
import random
import statistics
import sys
import threading
import time  # all timing uses time.perf_counter(): the wall clock (time.time) can step
            # back when Windows syncs it; one 2.5 s step hit a P_L sweep (press 233, Dec 4)
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- settings (all overridable
# with --set NAME=value)
S = dict(
    REPS=10,                # rounds over all indenters (default 10 since Nov 28; was 3)
    SEED=-1,                # shuffle seed for the press order and offsets; -1 = new one each run
                            # (saved in session.json, so a run can be repeated with --set SEED=n)
    TRAVEL_ABOVE_TIPS=15.0,  # skin surface above the indenter tips while moving in XY (mm)
    HOP_ABOVE_TIPS=5.0,     # skin above the tips when hopping between presses, if checked safe
    HOP_MARGIN=3.0,         # every part this far above the highest sheet surface along the hop
    APPROACH_GAP=0.5,       # start each press this far above the calibrated contact height (mm);
                            # under 1 mm needs --touchoff (2026-11-27: contact -0.1..+0.2 mm with it)
    APPROACH_SETTLE_S=0.1,  # approach steps (no contact yet): wait one load cell sample, then
    APPROACH_WINDOW_S=0.2,  # record this short window (load and unload steps use SETTLE_S/WINDOW_S)
    TOUCH_GAP=2.0,          # --touchoff starts this far above the eye-calibrated pad (mm)
    TOUCH_MAX_CORR=1.5,     # --touchoff: stop if the eye calibration is off by more than this
    APPROACH_STEP=0.1,      # Z step while looking for contact (mm)
    CONTACT_G=5.0,          # load cell change that counts as contact (g)
    SEARCH_BELOW=1.0,       # give up if no contact this far below the calibrated height (mm)
    PRESS_STEP=0.1,         # Z step after contact (mm)
    MAX_DEPTH=1.0,          # press this far past contact (mm)
    FORCE_STOP_G=300.0,     # or stop pressing at this force (g, ~3 N; default 300 since Nov 28, was 200)
    HARD_LIMIT_G=500.0,     # any reading above this: lift and end the session (g)
    UNLOAD_TO=0.3,          # step back up until this far above contact, then lift fast (mm)
    UNLOAD_MIN_G=0.0,       # also stop unloading once a step's mean force is under this (g); the
                            # training uses only steps >= 20 g. 0 = off (always go to UNLOAD_TO)
    SETTLE_S=0.3,           # wait after each step before recording
    WINDOW_S=0.5,           # recording window per step (~24 skin, ~5 load cell samples)
    BASELINE_S=1.0,         # recording window before each press, no contact
    HOVER_CHECK="3",        # before the presses, hover 3 mm above some indenters and wait for Enter:
                            # "3" = the two farthest-apart ones + the one nearest the middle (if
                            # those 3 line up, the calibration is right everywhere), "all" = every
                            # indenter, "off" = none. Moves between them at hop height when checked safe
    CHUNK_MM=0.5,           # fast Z moves down are split into chunks with a force check
    JOG_LIMIT_G=30.0,       # during calibration: contact this big lifts the head 0.5 mm
    TOUCH_G=5.0,            # 't' touch-down during calibration stops at this force (g)
    TOUCH_FIT_MAX_G=120.0,  # --touchoff: steps down until this force, fits from 5 g to here
    MAX_FIT_RESIDUAL=1.0,   # every spire click must agree with the fitted sheet to this (mm)
    CAL_PASSES=1,           # spire calibration passes (--cal-passes). Pass 1 is the normal one; passes
                            # 2+ revisit every spire with 'gr' (blind, random start) and the sheet is
                            # fitted to ALL clicks by least squares: random eye error shrinks ~1/sqrt(n)
    GR_MIN_MM=0.5,          # 'gr': the pointer starts this far ...
    GR_MAX_MM=1.5,          # ... to this far from the current best guess, random direction
    CLICK_OUTLIER_MM=1.0,   # a repeat click this far from your earlier clicks on that spire: offer a redo
                            # (two clicks with ~0.25 mm eye error each are this far apart ~2% of the time)
    PAD_XY_TOL=3.0,         # the pad point only has to be on the pad's 8 mm flat top (mm)
    MAX_ROTATION_DEG=5.0,   # bigger than this means the sheet is turned or points mixed up
    FEED_XY=2400,           # mm/min
    FEED_Z=1200,            # mm/min, Z moves up (the firmware's max Z speed may cap it)
    FEED_DOWN=120,          # mm/min, watched smooth moves down (2 mm/s: the load cell updates
                            # every 0.1 s, so it stops within ~0.3 mm of first contact)
    FEED_TOUCH=30,          # mm/min, 't' touch-down (0.5 mm/s: stops within ~0.08 mm)
    TOUCH_SEARCH=5.0,       # 't' / 'gg' on the pad: give up after this far down with no touch (mm)
    G_PAD_ABOVE=2.0,        # 'g' on the pad: pointer this far above where the spires say the pad is
                            # (the touched pad was 0..1.4 mm below that in the Nov 27-28 runs)
    G_SPIRE_ABOVE=3.0,      # 'g' on the second spire: pointer this far above the first spire's height
    FEED_PRESS=120,         # mm/min, press steps
    COUNTS_PER_G=430.0,     # estimate for a 5 kg, 1 mV/V cell on an HX711 at gain 128;
                            # replaced by host/force_cal.json after --force-cal
    OFFSET_MM=0.0,          # off-center presses: skin center up to this far from the indenter
                            # center, random direction (0 = always centered, as before)
    OFFSET_MARGIN=2.0,      # every part keeps this much sideways room to anything tall enough
    ONLY="",                # press only these families/labels, comma list (e.g. sphere); empty = all
    SWEEP=0,                # 1 = --sweep (smooth watched press, see the top)
    FEED_SWEEP=30,          # mm/min (0.5 mm/s) for the sweep down and up; the load cell updates
                            # every ~0.09 s, so a stop lands within ~0.05 mm of where it triggers
    STOP_LOOKAHEAD=1.0,     # sweep: stop when force + this * (rise since the last sample) passes
                            # FORCE_STOP_G, so a stiff skin doesn't overshoot by a whole sample
    FORCE_STALL_S=0.6,      # sweep: no new load cell sample for this long -> quick stop and end
    UNLOAD_QUICKSTOP=0,     # sweep: 1 = M410 the unload once force < UNLOAD_MIN_G (first P_R trial).
                            # 0 = let it finish (only ~0.1 mm left): after ANY M410 Marlin ignores
                            # moves for 1 s (planner cleaning period), which cost 1 s per stop
    GROUP=1,                # presses per visit to an indenter (--group)
    ROUTE="shuffle",        # "shuffle" (as collect.py) or "near" (--route near)
    ROUTE_JITTER=0.5,       # near: next = the unvisited indenter with the smallest distance*U(1, 1+this)
    LOW_HOPS=0,             # 1 = --low-hops
    LOCAL_HOP_ABOVE_TIPS=1.5,  # low hops between presses on the same indenter (mm above the tips)
    LOCAL_HOP_MARGIN=1.5,   # ...and every part this far above the sheet model under it
    TARE_N=5,               # load cell samples per tare before a press
    FORCE_SIGN=1,           # contact pushes the skin up: raw counts go UP (2026-11-19 run:
                            # touching the pad read -44 g with -1), so +1 makes contact positive
)

# --fast (Dec 2026): ~1.6x more presses per hour. Only timing changes: every move, depth and force
# limit is the same. The load cell reads at ~11 Hz and the skin at ~43 Hz; the Dec 1 flats run had
# 1.8 g (load cell) and 0.003 mT (skin) noise per sample, so a 0.3 s window (~3 + ~13 samples)
# adds ~1 g of noise against a ~16-22 g model error. Unload steps under 20 g are never trained on.
FAST = dict(SETTLE_S=0.15, WINDOW_S=0.3, BASELINE_S=0.5, UNLOAD_MIN_G=15.0)




OFFSET_HARD_MAX = 7.5   # mm; cad/check_clearance found 7.5 mm safe on every VARIETY sheet (Nov 2026)
OFFSET_FREE_MAX = 5.0   # mm; up to this every indenter takes the full OFFSET_MM (the old cap)
SKIN_HALF = 10.0        # 20 x 20 mm skin


def tip_radius(ind):
    """Radius around the indenter center holding its top part (same as check_clearance.tip_radius)."""
    f, p = ind["family"], ind["params"]
    if f in ("sphere", "flat"):
        return float(p["d"]) / 2
    if f == "edge":
        return (6.0 ** 2 + 6.0 ** 2) ** 0.5   # 12 x 12 mm ridge block, any rotation
    if f == "two_point":
        return (float(p["spacing"]) + float(p["d"])) / 2
    if f in ("ellipse", "ring"):    # CORE / SIZES / SHAPES sheets (Dec 2026)
        return float(p["a"] if f == "ellipse" else p["d"]) / 2
    if f == "square":
        return float(p["s"]) / 2 ** 0.5
    if f == "rod":
        return ((float(p["length"]) / 2) ** 2 + (float(p["d"]) / 2) ** 2) ** 0.5
    return 6.0


def offset_limit(ind):
    """Largest offset for this indenter: OFFSET_MM, but past OFFSET_FREE_MAX only as far as keeps
    the whole tip 1 mm inside the skin."""
    on_skin = SKIN_HALF - 1.0 - tip_radius(ind)
    return min(S["OFFSET_MM"], max(OFFSET_FREE_MAX, on_skin))


def only_filter(indenters, only):
    """ONLY: comma list of families or labels to press (empty = all)."""
    want = {w.strip() for w in str(only).split(",") if w.strip()}
    if not want:
        return indenters
    keep = [i for i in indenters if i["family"] in want or i["label"] in want]
    if not keep:
        raise SystemExit(f"ONLY={only!r} matches no indenter on this sheet "
                         f"(families: {sorted({i['family'] for i in indenters})}, "
                         f"labels: {sorted({i['label'] for i in indenters})})")
    return keep


# Skin center minus pointer tip, in PRINTER axes (+X right, +Y toward the back of the printer,
# +Z up), mm. Pointer is on the skin's X, 17 mm toward the FRONT, its tip 0.5 mm below the
# skin surface.
POINTER_TO_SKIN = (0.0, 17.0, 0.5)

# QUICK 1 sheet geometry (cad/indenter_sheets.py), sheet coords: X right, Y toward the arrow,
# heights above the sheet TOP.
SHEET = "QUICK 1"   # set by --sheet; every sheet shares QUICK 1's spires and pad
TIP_H = 25.0
CAL_POINTS = [  # name, x, y, height of the top the pointer goes on
    ("back-left spire (tall, pointy). XY only: pointer straight above the tip, about 0.5 mm "
     "above it; height doesn't matter, don't use t", -62.5, 37.5, 35.0),
    ("front-right spire (tall, pointy). XY only, as for the first spire", 62.5, -62.5, 35.0),
    ("Z pad (short cone, flat top, back right). gg (or: pointer anywhere on the flat top, "
     "within ~3 mm of center, then t), then ok: this sets the height", 63.0, 38.0, 27.0),
]
PAD = (63.0, 38.0, 27.0)
SHEETS_DIR = ROOT / "cad" / "out" / "sheets"
INDENTER_CSV = SHEETS_DIR / "quick_1.csv"

CHIPS = ["ctr", "rgt", "lft", "far", "near"]
CHANNELS = [f"{a}_{c}" for c in CHIPS for a in "XYZ"]
TEMPS = [f"T_{c}" for c in CHIPS]   # chip temperatures (firmware Dec 6+), averaged into column T_C
PRINTER_VID, KB2040_VID, BAUD = 0x1A86, 0x239A, 115200


class Abort(Exception):
    """Stop the session (after lifting the head)."""


# ---------------------------------------------------------------- hardware
def find_port(vid, what):
    import serial.tools.list_ports
    for p in serial.tools.list_ports.comports():
        if p.vid == vid:
            return p.device
    sys.exit(f"{what} not found (USB vendor id {vid:#06x}). Is it plugged in?")


class Stream:
    """skin_force_stream reader. samples: (t, [15 B in mT], F counts, Fn, sat)."""

    def __init__(self, port):
        import serial
        self.ser = serial.Serial(port, BAUD, timeout=0.5)
        self.samples = deque(maxlen=400000)
        self.info = []
        self.lock = threading.Lock()
        self.running = True
        # for the "stopped updating" message: why did the data stop?
        self.error = None          # serial read error that ended the reader
        self.last_line_t = time.perf_counter()
        self.nan_f = 0             # lines with F = NaN (HX711 not answering)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            try:
                line = self.ser.readline().decode(errors="replace").strip()
            except Exception as e:
                self.error = repr(e)
                break
            if line:
                self.last_line_t = time.perf_counter()
            if "f:nan" in line.replace(" ", "").lower():
                self.nan_f += 1
            if line.startswith("#"):
                self.info.append(line)
                continue
            vals = {}
            for part in line.split(","):
                k, _, v = part.partition(":")
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
            if all(c in vals for c in CHANNELS) and "Fn" in vals and not math.isnan(vals.get("F", math.nan)):
                temps = [vals[k] for k in TEMPS if k in vals and not math.isnan(vals[k])]
                with self.lock:   # 6th field: mean chip temperature, deg C (nan with pre-Dec-6 firmware)
                    self.samples.append((time.perf_counter(), [vals[c] for c in CHANNELS], vals["F"],
                                         int(vals["Fn"]), int(vals.get("sat", 0)),
                                         sum(temps) / len(temps) if temps else math.nan))

    def window(self, t0, t1):
        with self.lock:
            return [s for s in self.samples if t0 <= s[0] <= t1]

    def last_fn(self):
        with self.lock:
            return self.samples[-1][3] if self.samples else -1

    def latest(self):
        """(F counts, Fn) of the newest line."""
        with self.lock:
            return (self.samples[-1][2], self.samples[-1][3]) if self.samples else (None, -1)

    def fresh_force(self, k=1, timeout=2.0):
        """Mean of the next k NEW load cell samples (counts)."""
        n0, got, t0, nan0 = self.last_fn(), {}, time.perf_counter(), self.nan_f
        while len(got) < k:
            if time.perf_counter() - t0 > timeout:
                raise Abort(f"load cell stopped updating ({self.why_stopped(nan0)})")
            time.sleep(0.01)
            with self.lock:
                for s in list(self.samples)[-60:]:
                    if s[3] > n0:
                        got[s[3]] = s[2]
        vals = sorted(got.items())[:k]
        return sum(v for _, v in vals) / len(vals)

    def why_stopped(self, nan0=0):
        """Best guess at why no new load cell samples arrived (for the abort message)."""
        quiet = time.perf_counter() - self.last_line_t
        if self.error:
            return f"the USB serial read failed: {self.error}. KB2040 unplugged, reset, or a USB glitch"
        if quiet > 1.0:
            return (f"no lines at all from the KB2040 for {quiet:.1f} s: USB cable/hub, or the board "
                    "reset or froze. Check --check-board")
        if self.nan_f > nan0:
            return "lines arrive but F is NaN: the HX711 stopped answering (check its DT/SCK/VCC wires)"
        return "lines arrive but the load cell sample number Fn isn't increasing (HX711 stuck?)"

    def close(self):
        self.running = False
        time.sleep(0.6)
        self.ser.close()


class Printer:
    def __init__(self, port):
        import serial
        self.ser = serial.Serial(port, BAUD, timeout=0.2)
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.ep = False  # firmware has Marlin's emergency parser (M410 works mid-move); set by M115
        self._buf = b""

    def write_raw(self, cmd):
        """Send without waiting for 'ok' (read the replies with poll_lines)."""
        self.ser.write((cmd + "\n").encode())

    def poll_lines(self):
        """Complete reply lines received so far, without waiting."""
        n = self.ser.in_waiting
        if n:
            self._buf += self.ser.read(n)
        *lines, self._buf = self._buf.split(b"\n")
        return [ln.decode(errors="replace").strip() for ln in lines if ln.strip()]

    def send(self, cmd, timeout=15.0):
        import serial
        try:
            return self._send(cmd, timeout)
        except serial.SerialException as e:
            raise Abort(f"lost the USB connection to the printer on '{cmd}' ({e}). The printer board "
                        "reset or the cable moved: was the power switch flipped after starting?")

    def _send(self, cmd, timeout):
        self.ser.write((cmd + "\n").encode())
        t_end, lines = time.perf_counter() + timeout, []
        while time.perf_counter() < t_end:
            line = self.ser.readline().decode(errors="replace").strip()
            if not line:
                continue
            lines.append(line)
            low = line.lower()
            if "busy" in low:
                t_end = time.perf_counter() + timeout
                continue
            if line.startswith("ok"):
                return lines
            if low.startswith("error") or "halted" in low or "kill" in low or "unknown command" in low:
                raise Abort(f"printer said '{line}' to '{cmd}'")
        raise Abort(f"no 'ok' for '{cmd}' after {timeout:.0f} s (got {lines})")

    def quick_stop(self):
        self.t_m410 = time.perf_counter()  # Marlin holds (or drops) new moves for 1 s after this; see Rig.lift
        try:
            self.ser.write(b"M410\n")
            self.ser.flush()
        except Exception:
            pass

    def close(self):
        self.ser.close()


class Rig:
    """Moves in absolute printer coordinates, with the checks every move needs."""

    def __init__(self, printer, stream):
        self.p, self.s = printer, stream
        self.tare = None
        self.cpg = S["COUNTS_PER_G"]

    # -- position
    def pos(self):
        for line in self.p.send("M114"):
            if line.startswith("X:"):
                t = line.split()
                return tuple(float(t[i].split(":")[1]) for i in range(3))
        raise Abort("M114 gave no position")

    def move(self, x=None, y=None, z=None, feed=None):
        """Absolute move, waits for it to finish, checks the printer really went there
        (soft endstops clip moves silently)."""
        parts = [f"{a}{v:.3f}" for a, v in zip("XYZ", (x, y, z)) if v is not None]
        if not parts:
            return
        feed = feed or (S["FEED_XY"] if (x is not None or y is not None) else S["FEED_Z"])
        self.p.send("G90")
        self.p.send("G1 " + " ".join(parts) + f" F{feed:.0f}")
        self.p.send("M400", timeout=120)
        got = self.pos()
        for a, want, have in zip("XYZ", (x, y, z), got):
            if want is not None and abs(want - have) > 0.02:
                raise Abort(f"asked for {a}{want:.3f} but the printer is at {a}{have:.3f} "
                            "(soft endstop?)")
        return got

    # -- load cell
    def do_tare(self, k=5):
        self.tare = self.s.fresh_force(k)
        return self.tare

    def grams(self, counts):
        return S["FORCE_SIGN"] * (counts - self.tare) / self.cpg

    def force_now(self):
        return self.grams(self.s.fresh_force(1))

    def watch_down(self, z_target, limit_g, feed):
        """One smooth move down to z_target while watching every new load cell sample; on
        contact sends M410 (quick stop). Needs the emergency parser (self.p.ep).
        Returns (contact, z where it stopped, grams)."""
        z0 = self.pos()[2]
        if z_target >= z0 - 1e-6:
            return False, z0, 0.0
        self.p.send("G90")
        self.p.send(f"G1 Z{z_target:.3f} F{feed:.0f}")
        self.p.write_raw("M400")  # its 'ok' arrives when the move is done (or stopped)
        last = self.s.latest()[1]
        t_end = time.perf_counter() + 2 * (z0 - z_target) / (feed / 60) + 10
        contact, f = False, 0.0
        try:
            self._watch_loop(t_end, last, limit_g)
        except BaseException:  # anything goes wrong while it moves (incl. Ctrl+C): stop the move
            self.p.quick_stop()
            raise
        contact, f = self._watch_result
        self.p._buf = b""
        z = self.pos()[2]
        if not contact and abs(z - z_target) > 0.02:
            raise Abort(f"asked for Z{z_target:.3f} but the printer is at Z{z:.3f} (soft endstop?)")
        return contact, z, f

    def _watch_loop(self, t_end, last, limit_g):
        import serial
        contact, f = False, 0.0
        while True:
            if time.perf_counter() > t_end:
                raise Abort("Z move did not finish in time; sent M410")
            try:
                lines = self.p.poll_lines()
            except serial.SerialException as e:
                raise Abort(f"lost the USB connection to the printer during a Z move ({e})")
            if any(ln.startswith("ok") for ln in lines):
                break
            for ln in lines:
                low = ln.lower()
                if low.startswith("error") or "halted" in low or "kill" in low:
                    raise Abort(f"printer said '{ln}' during a Z move")
            F, fn = self.s.latest()
            if fn != last and not contact:
                last = fn
                f = self.grams(F)
                if abs(f) > limit_g:
                    self.p.quick_stop()
                    contact = True
            time.sleep(0.003)
        self._watch_result = (contact, f)

    def down_guarded(self, z_target, limit_g, chunk=None):
        """Move down to z_target, stopping on contact (lift 1 mm, Abort). Smooth and watched if
        the firmware has the emergency parser, else in chunks with a check after each."""
        if self.p.ep:
            contact, z, f = self.watch_down(z_target, limit_g, S["FEED_DOWN"])
            if contact:
                self.lift(1.0)
                raise Abort(f"unexpected contact ({f:.0f} g) going down at Z{z:.2f}; lifted 1 mm")
            return
        chunk = chunk or S["CHUNK_MM"]
        z = self.pos()[2]
        while z > z_target + 1e-6:
            z = max(z_target, z - chunk)
            self.move(z=z)
            f = self.force_now()
            if abs(f) > limit_g:
                self.lift(1.0)
                raise Abort(f"unexpected contact ({f:.0f} g) going down at Z{z:.2f}; lifted 1 mm")

    def lift(self, dz):
        # after an M410 Marlin ignores new moves for 1 s (planner cleaning) and a stale 'ok' from
        # the watched move's M400 can still come: wait it out and drop the stale lines, so the
        # lift is never thrown away right after a stop
        dt = time.perf_counter() - getattr(self.p, "t_m410", -1e9)
        if dt < 1.3:
            time.sleep(1.3 - dt)
            try:
                self.p.ser.reset_input_buffer()
            except Exception:
                pass
            self.p._buf = b""
        try:
            self.p.send("G91")
            self.p.send(f"G1 Z{dz:.3f} F{S['FEED_Z']}")
            self.p.send("G90")
            self.p.send("M400", timeout=60)
        except Abort as e:
            print("  lift failed:", e)

    def sweep(self, z0, z_target, feed, check):
        """One smooth Z move from z0 (where the head is now) to z_target, watched. check(f, z, t)
        runs on every new load cell sample (f in g) and in between (f None), with z the head Z
        estimated from the time; a non-empty reason from it sends M410 (quick stop). Needs the
        emergency parser. Returns the timing, the reason ('' = reached z_target) and the real end Z.
        The time-based Z can only run AHEAD of the real head (a slow or late move), so every
        depth limit stops early, never late."""
        import serial
        v, dist = feed / 60.0, abs(z_target - z0)
        sgn = 1.0 if z_target > z0 else -1.0
        self.p.send("G90")
        self.p.send(f"G1 Z{z_target:.3f} F{feed:.0f}")
        t0 = time.perf_counter()
        self.p.write_raw("M400")  # its 'ok' arrives when the move is done (or stopped)
        zt = lambda t: z0 + sgn * min(dist, v * max(0.0, t - t0))
        last_fn, t_last = self.s.latest()[1], t0
        t_end = t0 + 2 * dist / v + 10
        reason, z_stop_est, t_stop = "", None, None
        try:
            while True:
                t = time.perf_counter()
                if t > t_end:
                    raise Abort("sweep did not finish in time; sent M410")
                try:
                    lines = self.p.poll_lines()
                except serial.SerialException as e:
                    raise Abort(f"lost the USB connection to the printer during a sweep ({e})")
                if any(ln.startswith("ok") for ln in lines):
                    break
                for ln in lines:
                    low = ln.lower()
                    if low.startswith("error") or "halted" in low or "kill" in low:
                        raise Abort(f"printer said '{ln}' during a sweep")
                if not reason:
                    F, fn = self.s.latest()
                    f = None
                    if fn != last_fn:
                        last_fn, t_last, f = fn, t, self.grams(F)
                    elif t - t_last > S["FORCE_STALL_S"]:
                        raise Abort(f"load cell stopped updating during a sweep ({self.s.why_stopped()})")
                    r = check(f, zt(t), t)
                    if r:
                        self.p.quick_stop()
                        reason, z_stop_est, t_stop = r, zt(t), t
                time.sleep(0.003)
        except BaseException:  # anything goes wrong while it moves (incl. Ctrl+C): stop the move
            self.p.quick_stop()
            raise
        t1 = time.perf_counter()
        self.p._buf = b""
        z = self.pos()[2]
        if not reason and abs(z - z_target) > 0.02:
            raise Abort(f"asked for Z{z_target:.3f} but the printer is at Z{z:.3f} (soft endstop?)")
        return dict(t0=t0, t1=t1, z0=z0, z_target=z_target, v=v, sgn=sgn, reason=reason,
                    t_stop=t_stop, z_stop_est=z_stop_est, z_end=z)

    def emergency(self):
        self.p.quick_stop()
        time.sleep(0.5)
        try:
            self.p.ser.reset_input_buffer()
        except Exception:
            pass
        self.lift(3.0)


# ---------------------------------------------------------------- geometry
class SheetFrame:
    """Sheet -> printer: XY rigid fit (rotation + shift), Z plane. Built from calibration
    points (sheet x, y, feature height, printer X, Y, Z with the POINTER on the feature)."""

    def __init__(self, pts, n_xy=2):
        """XY is fitted to the first n_xy points only (the spires, which are sharp); the rest
        (the flat pad, hard to center by eye) are checked loosely and used for Z."""
        n = len(pts)
        self.n_xy = n_xy
        xy = pts[:n_xy]
        px = sum(p[0] for p in xy) / n_xy
        py = sum(p[1] for p in xy) / n_xy
        mx = sum(p[3] for p in xy) / n_xy
        my = sum(p[4] for p in xy) / n_xy
        sxx = sum((p[0] - px) * (p[3] - mx) + (p[1] - py) * (p[4] - my) for p in xy)
        sxy = sum((p[0] - px) * (p[4] - my) - (p[1] - py) * (p[3] - mx) for p in xy)
        self.theta = math.atan2(sxy, sxx)
        c, s = math.cos(self.theta), math.sin(self.theta)
        self.tx = mx - (c * px - s * py)
        self.ty = my - (s * px + c * py)
        self.residuals = [math.hypot(*(a - b for a, b in zip(self.xy_pointer(p[0], p[1]), p[3:5])))
                          for p in pts]
        # Height: from the points after the spires only (the pad, touched with 't'). The spire
        # tips aren't flat, so their heights are only by eye: reported, not used. The sheet is
        # taken as level; each press finds real contact with the load cell anyway.
        # Z_head(pointer at sheet top) = a + b x + c y (sheet coords), here b = c = 0.
        zs = [(p[0], p[1], p[5] - p[2]) for p in pts]
        z_pts = zs[n_xy:] or zs
        self.plane = (sum(z for *_, z in z_pts) / len(z_pts), 0.0, 0.0)
        self.z_residuals = [z - self._plane_z(x, y) for x, y, z in zs]
        self.z_correction = 0.0  # from the optional pad touch-off

    def xy_pointer(self, x, y):
        """Printer XY that puts the POINTER over sheet point (x, y)."""
        c, s = math.cos(self.theta), math.sin(self.theta)
        return (c * x - s * y + self.tx, s * x + c * y + self.ty)

    def _plane_z(self, x, y):
        a, b, c = self.plane
        return a + b * x + c * y

    def skin_xy(self, x, y):
        """Printer XY that puts the SKIN CENTER over sheet point (x, y)."""
        hx, hy = self.xy_pointer(x, y)
        return (hx - POINTER_TO_SKIN[0], hy - POINTER_TO_SKIN[1])

    def skin_z(self, x, y, h):
        """Printer Z that puts the SKIN SURFACE at height h above the sheet top at (x, y)."""
        return self._plane_z(x, y) + h - POINTER_TO_SKIN[2] + self.z_correction

    def pointer_z(self, x, y, h):
        return self._plane_z(x, y) + h + self.z_correction

    def describe(self):
        a, b, c = self.plane
        return (f"rotation {math.degrees(self.theta):+.3f} deg, sheet center at printer "
                f"X{self.tx:.2f} Y{self.ty:.2f}, XY residuals "
                + ", ".join(f"{r:.2f}" for r in self.residuals) + " mm; "
                f"tilt {math.degrees(math.atan(b)):+.2f} deg in X, {math.degrees(math.atan(c)):+.2f} deg in Y")


def _fit_plane(pts):
    """Least squares z = a + b x + c y."""
    n = len(pts)
    sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts); sz = sum(p[2] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts); syy = sum(p[1] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    sxz = sum(p[0] * p[2] for p in pts); syz = sum(p[1] * p[2] for p in pts)
    A = [[n, sx, sy], [sx, sxx, sxy], [sy, sxy, syy]]
    v = [sz, sxz, syz]
    return tuple(_solve3(A, v))


def _solve3(A, v):
    def det(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    d = det(A)
    if abs(d) < 1e-9:
        raise Abort("calibration points are in a line; can't fit the sheet plane")
    out = []
    for i in range(3):
        m = [row[:] for row in A]
        for r in range(3):
            m[r][i] = v[r]
        out.append(det(m) / d)
    return out


def load_cal(path):
    """Spire and pad positions and heights from cad/out/sheets/<stem>_cal.json (written by
    cad/indenter_sheets.py). Without the file, QUICK 1's built-in values stay."""
    global CAL_POINTS, PAD
    if not path.exists():
        print(f"note: no {path.name}, using QUICK 1's calibration features")
        return
    c = json.loads(path.read_text())
    assert abs(c["tip_h"] - TIP_H) < 1e-6, "sheet tip height differs from TIP_H"
    sp, p = c["spires"], c["pad"]
    pts = [(CAL_POINTS[0][0], sp[0]["x"], sp[0]["y"], sp[0]["top"]),
           (CAL_POINTS[1][0], sp[1]["x"], sp[1]["y"], sp[1]["top"])]
    for k, q in enumerate(sp[2:], start=3):  # CORE / SIZES / SHAPES sheets: 6 spires (Dec 2026)
        pts.append((f"spire {k} ({spire_where(q['x'], q['y'])}, sheet x {q['x']:g}, y {q['y']:g}; numbered "
                    "on the sheet and in the layout PNG). XY only, as for the first spire",
                    q["x"], q["y"], q["top"]))
    CAL_POINTS = pts + [(CAL_POINTS[-1][0], p["x"], p["y"], p["top"])]
    PAD = (p["x"], p["y"], p["top"])


def spire_where(x, y):
    """'left side', 'front, left of center', ... for the calibration prompts."""
    fb = "back" if y > 20 else "front" if y < -45 else "side"
    lr = "left" if x < 0 else "right"
    if fb == "side":
        return f"{lr} side"
    return f"{fb} {lr}" + (", inner" if abs(x) < 55 else " corner")


def indenter_label(row):
    """family + every parameter that changes the shape (not 'length'; r and rot only when not 0),
    e.g. sphere_d8, edge_angle90, edge_angle90_rot45, two_point_d3_spacing6."""
    parts = [row["family"]]
    for k, v in row.items():
        if k in ("sheet", "pos", "x", "y", "family", "length") or not v:
            continue
        if k in ("r", "rot") and float(v) == 0:
            continue
        parts.append(f"{k}{float(v):g}")
    return "_".join(parts)


def load_indenters():
    with open(INDENTER_CSV) as f:
        rows = list(csv.DictReader(f))
    out, labels = [], []
    for r in rows:
        params = {k: v for k, v in r.items() if k not in ("sheet", "pos", "x", "y", "family") and v}
        label = indenter_label(r)
        if label not in labels:  # a sheet can repeat an indenter (VARIETY 3): same label, same index
            labels.append(label)
        out.append(dict(pos=int(r["pos"]), x=float(r["x"]), y=float(r["y"]), family=r["family"],
                        label=label, label_idx=labels.index(label), params=params))
    return out


# ---------------------------------------------------------------- calibration jog
JOG_HELP = """  Type a command and press Enter. Distances in mm. Printer axes: +X = head right,
  +Y = head toward the BACK of the sheet (the bed slides toward you), +Z = up.
    x 5            relative: move X by +5 mm  (x -5 = 5 mm left)
    x=120          absolute: move to X 120
    x 5 y -2 z -1  several axes at once (relative and absolute can be mixed)
    g              go near this point. First spire: X/Y only, to where it was last run (asks
                   first; the height stays). Second spire: from the first one, corrected by
                   your past runs, 3 mm above. Pad: 2 mm above where the spires say it is
    t              PAD ONLY: move down slowly until the load cell feels the pointer touch the
                   top (up to 5 mm), then lift 0.3 mm. 'ok' after that uses the touched height
    gg             PAD ONLY: g, then t. Then check it is on the flat top and type ok
    gr             SPIRES: like g, but starts 0.5-1.5 mm off in a random direction, so you
                   center it fresh. The repeat passes (--cal-passes) use only gr and hide X/Y
    ok             accept this point (on the pad: use t or gg first)
    (blank)        show position and load      ?  this help      q  quit
  Moves down are made in small chunks with a load cell check; contact lifts the head."""
BIG_MOVE = 30.0  # asks to confirm any single move bigger than this (typo guard)
PRINTER_Y_MAX = 227.0  # Y soft endstop: every calibration point Nov 19-28 that went far back stopped here


def parse_move(cmd, cur):
    """'x 5 y=20 z -1' -> target (x, y, z). Raises ValueError on anything else."""
    tok = cmd.replace("=", " = ").split()
    tgt, i = list(cur), 0
    while i < len(tok):
        a = "xyz".find(tok[i].lower())
        if a < 0 or len(tok[i]) != 1 or i + 1 >= len(tok):
            raise ValueError(cmd)
        if tok[i + 1] == "=":
            tgt[a] = float(tok[i + 2])
            i += 3
        else:
            tgt[a] = cur[a] + float(tok[i + 1])
            i += 2
    return tuple(tgt)


def safe_move(rig, tgt):
    """Up first, then XY, then down in checked chunks."""
    px, py, pz = rig.pos()
    x, y, z = tgt
    if z > pz:
        rig.move(z=z)
    if (x, y) != (px, py):
        rig.move(x, y)
        f = rig.force_now()
        if abs(f) > S["JOG_LIMIT_G"]:
            rig.lift(0.5)
            raise Abort(f"contact ({f:.0f} g) during the XY move: lifted 0.5 mm")
    if z < pz:
        rig.down_guarded(z, S["JOG_LIMIT_G"], chunk=min(S["CHUNK_MM"], 0.2))


def past_calibrations(n=8):
    """Calibration points of the last n runs that got that far, as {(sheet_x, sheet_y): (X, Y, Z)}
    (keyed by the sheet position, so runs where the spires were swapped still line up). Runs with
    repeated clicks (--cal-passes) give the mean of each point's clicks."""
    out = []
    for f in sorted((ROOT / "data" / "collect").glob("*/session.json")):
        try:
            c = json.loads(f.read_text()).get("calibration_points") or []
            if len(c) >= 3:
                g = {}
                for p in c:
                    g.setdefault((p["sheet_x"], p["sheet_y"]), []).append((p["X"], p["Y"], p["Z"]))
                out.append({k: tuple(sum(v[i] for v in vs) / len(vs) for i in range(3)) for k, vs in g.items()})
        except Exception:
            pass
    return out[-n:]


def _spire_clicks(accepted):
    """The spire clicks among accepted points (everything except the pad)."""
    return [a for a in accepted if (a[0], a[1]) != (PAD[0], PAD[1])]


def g_target(k, x, y, h, accepted, hist):
    """Where 'g' sends the pointer for calibration point k (spires first, the pad last). Returns
    (X, Y, Z or None = keep the height, what) or None if there is nothing to go on."""
    is_pad = k == len(CAL_POINTS) - 1
    sp = _spire_clicks(accepted)
    if not sp:  # first spire: where it was last run (Z is reset every run, so X/Y only)
        last = next((r[(x, y)] for r in reversed(hist) if (x, y) in r), None)
        return None if last is None else (last[0], last[1], None, "where this spire was last run")
    z = sum(a[5] - a[2] for a in sp) / len(sp) + h          # spire heights are by eye
    pads = [a for a in accepted if a not in sp]
    if pads:                                                # the touched pad: use the higher of the two
        z = max(z, pads[-1][5] - pads[-1][2] + h)
    above = S["G_PAD_ABOVE"] if is_pad else S["G_SPIRE_ABOVE"]
    if len({(a[0], a[1]) for a in sp}) == 1:  # one spire so far: from it, plus past runs' shift
        a = sp[0]
        d = [(r[(x, y)][0] - r[a[:2]][0] - (x - a[0]), r[(x, y)][1] - r[a[:2]][1] - (y - a[1]))
             for r in hist if (x, y) in r and a[:2] in r]
        cx = statistics.median(v[0] for v in d) if d else 0.0
        cy = statistics.median(v[1] for v in d) if d else 0.0
        what = (f"from the first spire, corrected {cx:+.2f}, {cy:+.2f} mm by {len(d)} past runs" if d
                else "from the first spire (no past runs to correct with)")
        return a[3] + x - a[0] + cx, a[4] + y - a[1] + cy, z + above, what
    fr = SheetFrame(sp, n_xy=len(sp))                       # 2+ spires: fit them all
    gx, gy = fr.xy_pointer(x, y)
    if is_pad:
        return gx, gy, z + above, f"{above:g} mm above where the spires say the pad is"
    return gx, gy, z + above, f"where the {len(sp)} spire clicks so far put it, {above:g} mm above"


def touch_down(rig):
    """'t': slowly down until the load cell feels the touch (up to TOUCH_SEARCH), lift 0.3 mm.
    Returns (X, Y, touched Z) or None."""
    px, py, pz = rig.pos()
    if rig.p.ep:
        contact, z, f = rig.watch_down(pz - S["TOUCH_SEARCH"], S["TOUCH_G"], S["FEED_TOUCH"])
    else:
        contact, z, f = False, pz, 0.0
        while not contact:
            z = round(rig.pos()[2] - 0.05, 3)
            if z < pz - S["TOUCH_SEARCH"]:
                break
            rig.move(z=z, feed=S["FEED_PRESS"])
            f = rig.force_now()
            contact = abs(f) > S["TOUCH_G"]
    if not contact:
        print(f"  no touch within {S['TOUCH_SEARCH']:g} mm; get closer first")
        return None
    rig.move(z=z + 0.3)
    print(f"  touched at Z{z:.2f} ({f:.1f} g). If the pointer is on the flat top, 'ok' accepts that height")
    return px, py, z


def jog_point(rig, name, x, y, h, accepted, k=None, hist=(), blind=False):
    """Jog the pointer onto one calibration point; returns the accepted (X, Y, Z). blind: a
    repeat pass, X/Y are never shown and only 'gr' (random start) is offered."""
    k = len(accepted) if k is None else k
    is_pad = k == len(CAL_POINTS) - 1
    touch_z = None
    print(f"\n== {name} ==" + ("   [repeat pass: X/Y hidden, start with gr]" if blind else ""))
    if not blind:
        print(JOG_HELP)
    while True:
        px, py, pz = rig.pos()
        if blind:
            print(f"  at Z{pz:.2f}   load {rig.force_now():+.1f} g   (X/Y hidden)")
        else:
            print(f"  at X{px:.2f} Y{py:.2f} Z{pz:.2f}   load {rig.force_now():+.1f} g")
        cmd = input("  > ").strip().lower()
        try:
            if cmd == "":
                continue
            if cmd in ("?", "help"):
                print(JOG_HELP)
            elif cmd == "q":
                raise Abort("quit during calibration")
            elif cmd == "ok":
                # same spot as the touch (to 0.05 mm: after a quick stop M114 can read 0.01 off,
                # which on Nov 28 made 'ok' take the lifted height, 0.3 mm high)
                same = touch_z is not None and abs(touch_z[0] - px) < 0.05 and abs(touch_z[1] - py) < 0.05
                p = touch_z if same else (px, py, pz)
                if blind:
                    print("  accepted")
                else:
                    print(f"  accepted X{p[0]:.2f} Y{p[1]:.2f} Z{p[2]:.2f}" + ("  (touched height)" if p is touch_z else ""))
                rig.lift(5.0)
                return p
            elif cmd in ("t", "gg") and not is_pad:
                print(f"  '{cmd}' is only for the pad. The spires are X/Y by eye: g or gr, then jog, then ok")
            elif cmd == "gr" and is_pad:
                print("  'gr' is for the spires; on the pad use gg")
            elif blind and cmd in ("g", "gg"):
                print("  repeat pass: use gr (it starts you off at a random spot near the spire)")
            elif cmd in ("g", "gg", "gr"):
                tgt = g_target(k, x, y, h, accepted, hist)
                if tgt is None:
                    print("  no past run to go by for this point: jog it by hand")
                    continue
                gx, gy, gz, what = tgt
                if cmd == "gr":
                    r = _RNG.uniform(S["GR_MIN_MM"], S["GR_MAX_MM"])
                    t = _RNG.uniform(0, 2 * math.pi)
                    gx, gy = gx + r * math.cos(t), gy + r * math.sin(t)
                    what = "near " + what + ", off by a random amount"
                if gy > PRINTER_Y_MAX:  # the soft endstop would clip it and the move check would stop
                    what += f"; Y held at the printer's {PRINTER_Y_MAX:g} limit, {gy - PRINTER_Y_MAX:.1f} mm short"
                    gy = PRINTER_Y_MAX
                if gz is None:
                    if input(f"  moves X/Y only to X{gx:.2f} Y{gy:.2f} ({what}), at the CURRENT height.\n"
                             "  Is the pointer well above the spire tops? [y/N] ").strip().lower() != "y":
                        continue
                    gz = pz
                if blind:
                    print(f"  going near the spire, Z{gz:.2f} (random start; X/Y hidden)")
                else:
                    print(f"  going to X{gx:.2f} Y{gy:.2f} Z{gz:.2f} ({what})")
                safe_move(rig, (gx, gy, gz))
                if cmd == "gg":
                    touch_z = touch_down(rig)
            elif cmd == "t":
                touch_z = touch_down(rig)
            else:
                tgt = parse_move(cmd, (px, py, pz))
                dist = max(abs(a - b) for a, b in zip(tgt, (px, py, pz)))
                if dist > BIG_MOVE and input(f"  that moves {dist:.1f} mm. Sure? [y/N] ").strip().lower() != "y":
                    continue
                safe_move(rig, tgt)
        except ValueError:
            print("  didn't understand that; examples: x 5   y=120   z -0.5   t   ok   (? for help)")
        except Abort as e:
            if "quit" in str(e):
                raise
            print(f"  {e}")


_RNG = random.SystemRandom()  # 'gr' offsets and repeat-pass order: not from SEED, so not repeatable
CAL_META = []                 # (spire number, or 0 for the pad; pass) for each point calibrate() returned


def calibrate(rig):
    """Pass 1: every spire, then the pad (as always). Passes 2..CAL_PASSES: every spire again in a
    random order, blind ('gr' only, X/Y hidden). Returns all spire clicks, then the pad (the
    order SheetFrame wants: XY from all spire clicks, height from the pad)."""
    global CAL_META
    hist = past_calibrations()
    spires, pad = CAL_POINTS[:-1], CAL_POINTS[-1]
    accepted, meta = [], []
    for k, (name, x, y, h) in enumerate(spires):
        px, py, pz = jog_point(rig, name, x, y, h, accepted, k, hist)
        accepted.append((x, y, h, px, py, pz)); meta.append((k + 1, 1))
    name, x, y, h = pad
    px, py, pz = jog_point(rig, name, x, y, h, accepted, len(CAL_POINTS) - 1, hist)
    pad_pt = (x, y, h, px, py, pz)
    for n in range(2, int(S["CAL_PASSES"]) + 1):
        order = list(range(len(spires)))
        _RNG.shuffle(order)
        print(f"\n######## repeat pass {n} of {int(S['CAL_PASSES'])}: {len(order)} spires, random order, "
              "X/Y hidden. For each: gr, center the pointer by eye, ok")
        for k in order:
            name, x, y, h = spires[k]
            while True:
                px, py, pz = jog_point(rig, f"pass {n}: spire {k + 1}", x, y, h, accepted + [pad_pt], k, hist,
                                       blind=True)
                before = [a for a, m in zip(accepted, meta) if m[0] == k + 1]
                mx = sum(a[3] for a in before) / len(before)
                my = sum(a[4] for a in before) / len(before)
                d = math.hypot(px - mx, py - my)
                if d <= S["CLICK_OUTLIER_MM"] or input(
                        f"  this click is {d:.2f} mm from your earlier clicks on spire {k + 1} "
                        f"(over {S['CLICK_OUTLIER_MM']:g}). Redo it? [Y/n] ").strip().lower() == "n":
                    break
            accepted.append((x, y, h, px, py, pz)); meta.append((k + 1, n))
    CAL_META = meta + [(0, 1)]
    return accepted + [pad_pt]


def calibration_stats(frame, pts):
    """How good this run's calibration is, from the least-squares fit of all spire clicks.
    sigma_click (per axis): from the fit residuals (eye error + spire print error). From it, the
    1-sigma error of the fitted sheet position at the sheet center and at the farthest indenter:
    the error every location label of this run carries. Repeat clicks also give the pure eye
    repeatability (scatter of each spire's clicks around their own mean)."""
    n = frame.n_xy
    sp = pts[:n]
    out = dict(n_clicks=n, n_spires=len({(p[0], p[1]) for p in sp}))
    dof = 2 * n - 3
    groups = {}
    for p in sp:
        groups.setdefault((p[0], p[1]), []).append((p[3], p[4]))
    per, ss, k = [], 0.0, 0
    for (x, y), c in groups.items():
        mx = sum(v[0] for v in c) / len(c)
        my = sum(v[1] for v in c) / len(c)
        dev = [math.hypot(v[0] - mx, v[1] - my) for v in c]
        ss += sum(d * d for d in dev); k += len(c) - 1
        fx, fy = frame.xy_pointer(x, y)
        per.append(dict(sheet_x=x, sheet_y=y, clicks=len(c), spread_mm=max(dev) if len(c) > 1 else None,
                        mean_off_fit_mm=math.hypot(mx - fx, my - fy)))
    out["per_spire"] = per
    if k:
        out["sigma_eye_mm"] = math.sqrt(ss / (2 * k))  # per axis
    if dof <= 0 or len(groups) < 2:
        return out
    res2 = sum((fx - p[3]) ** 2 + (fy - p[4]) ** 2 for p in sp for fx, fy in [frame.xy_pointer(p[0], p[1])])
    sig = math.sqrt(res2 / dof)
    cx = sum(p[0] for p in sp) / n
    cy = sum(p[1] for p in sp) / n
    spread2 = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in sp)

    def at(x, y):
        return math.sqrt(sig ** 2 / n + sig ** 2 / spread2 * ((x - cx) ** 2 + (y - cy) ** 2))
    try:
        far = max((math.hypot(i["x"], i["y"]), i["x"], i["y"]) for i in load_indenters())
    except Exception:
        far = (0.0, 0.0, 0.0)
    out.update(sigma_click_mm=sig, dof=dof, label_err_center_mm=at(0, 0),
               label_err_far_mm=at(far[1], far[2]))
    return out


def print_calibration_stats(st):
    if "sigma_click_mm" not in st:
        print("  calibration error: can't be measured from 2 spires clicked once "
              "(use --cal-passes 2 or more, or a 6-spire sheet)")
        return
    print(f"  calibration from {st['n_clicks']} spire clicks on {st['n_spires']} spires: click error "
          f"{st['sigma_click_mm']:.2f} mm per axis (fit residuals)"
          + (f", eye repeatability {st['sigma_eye_mm']:.2f} mm" if "sigma_eye_mm" in st else ""))
    print(f"  -> labels this run are good to about +-{st['label_err_center_mm']:.2f} mm at the sheet center, "
          f"+-{st['label_err_far_mm']:.2f} mm at the farthest indenter (1 sigma)")
    if st["n_spires"] == 2:
        print("     (only 2 spires: a spire printed off, or a habit of looking from one side, adds to "
              "this and can't be seen)")
    for q in st["per_spire"]:
        sp = f", clicks within {q['spread_mm']:.2f} mm of their mean" if q["spread_mm"] is not None else ""
        print(f"    spire at ({q['sheet_x']:g}, {q['sheet_y']:g}): {q['clicks']} click(s){sp}; "
              f"their mean is {q['mean_off_fit_mm']:.2f} mm from the fit")


def check_frame(frame):
    n = frame.n_xy
    print("\nCalibration:", frame.describe())
    zr = frame.z_residuals[:n]
    print(f"  height from the pad. Spire heights by eye vs the pad (info only, + = left above): "
          f"{min(zr):+.2f} to {max(zr):+.2f} mm")
    if max(frame.residuals[:n]) > S["MAX_FIT_RESIDUAL"]:
        bad = max(range(n), key=lambda i: frame.residuals[i])
        raise Abort(f"spire click {bad + 1} is {frame.residuals[bad]:.2f} mm off the fitted sheet (limit "
                    f"{S['MAX_FIT_RESIDUAL']} mm): wrong spire, or the pointer wasn't on a tip")
    if max(frame.residuals[n:], default=0) > S["PAD_XY_TOL"]:
        raise Abort(f"the pad point is {max(frame.residuals[n:]):.1f} mm from where the spires say the "
                    f"pad is (allowed {S['PAD_XY_TOL']} mm): was the pointer on the pad?")
    if abs(math.degrees(frame.theta)) > S["MAX_ROTATION_DEG"]:
        raise Abort("sheet looks rotated by more than "
                    f"{S['MAX_ROTATION_DEG']} deg: check the arrow points to the back")


# ---------------------------------------------------------------- pressing
def mean_temp(samp):
    """mean chip temperature of a window ('' if the firmware sends none)."""
    t = [s[5] for s in samp if len(s) > 5 and not math.isnan(s[5])]
    return f"{sum(t) / len(t):.2f}" if t else ""


class Recorder:
    def __init__(self, rig, out):
        self.rig, self.out = rig, out
        self.t_start = time.perf_counter()
        self.samples_f = open(out / "samples.csv", "w", newline="")
        self.steps_f = open(out / "steps.csv", "w", newline="")
        self.sw, self.tw = csv.writer(self.samples_f), csv.writer(self.steps_f)
        meta = ["press", "round", "pos", "label", "label_idx", "off_x_mm", "off_y_mm", "phase", "step",
                "z_cmd", "depth_nominal_mm", "depth_mm"]
        self.sw.writerow(["t_s"] + meta + ["F_counts", "F_tared_counts", "F_g_est"]
                         + [c + "_mT" for c in CHANNELS] + ["sat", "T_C"])
        self.tw.writerow(meta + ["n_skin", "n_force", "F_g_est", "F_g_max"]
                         + [c + "_mT" for c in CHANNELS] + ["d" + c + "_mT" for c in CHANNELS] + ["sat", "T_C"])

    def record(self, window_s, settle_s=None):
        time.sleep(S["SETTLE_S"] if settle_s is None else settle_s)
        t0 = time.perf_counter()
        time.sleep(window_s)
        samp = self.rig.s.window(t0, time.perf_counter())
        if len(samp) < 3:
            raise Abort(f"only {len(samp)} skin samples in a window: is skin_force_stream running?")
        return samp

    def write_press(self, steps, meta, z_contact):
        """steps: list of (phase, step, z_cmd, depth_nominal, samples)."""
        base = None
        for phase, k, z_cmd, dnom, samp in steps:
            depth = "" if z_contact is None else f"{z_contact - z_cmd:.3f}"
            m = [meta["press"], meta["round"], meta["pos"], meta["label"], meta["label_idx"],
                 f"{meta['off_x']:.2f}", f"{meta['off_y']:.2f}", phase, k, f"{z_cmd:.3f}", f"{dnom:.3f}", depth]
            for t, b, F, fn, sat, *tc in samp:
                self.sw.writerow([f"{t - self.t_start:.3f}"] + m
                                 + [f"{F:.0f}", f"{F - self.rig.tare:.0f}", f"{self.rig.grams(F):.2f}"]
                                 + [f"{v:.4f}" for v in b] + [sat, f"{tc[0]:.2f}" if tc and not math.isnan(tc[0]) else ""])
            n = len(samp)
            bmean = [sum(s[1][i] for s in samp) / n for i in range(len(CHANNELS))]
            forces = list({s[3]: s[2] for s in samp}.values())
            fg = [self.rig.grams(F) for F in forces]
            if phase == "baseline":
                base = bmean
            db = [b - b0 for b, b0 in zip(bmean, base)] if base else [""] * len(CHANNELS)
            self.tw.writerow(m + [n, len(forces), f"{sum(fg) / len(fg):.2f}", f"{max(fg):.2f}"]
                             + [f"{v:.4f}" for v in bmean]
                             + [f"{v:.4f}" if v != "" else "" for v in db]
                             + [max(s[4] for s in samp), mean_temp(samp)])
        self.samples_f.flush()
        self.steps_f.flush()

    def close(self):
        self.samples_f.close()
        self.steps_f.close()


def max_g(rig, samp):
    return max(abs(rig.grams(s[2])) for s in samp)


def go_travel(rig, frame, x, y):
    """Lift to travel height (if lower), then move XY so the skin center is over (x, y)."""
    z_travel = frame.skin_z(x, y, TIP_H + S["TRAVEL_ABOVE_TIPS"])
    if rig.pos()[2] < z_travel - 0.01:
        rig.move(z=z_travel)
    rig.move(*frame.skin_xy(x, y))
    rig.down_guarded(z_travel, S["JOG_LIMIT_G"])  # if it was higher than travel height


def hop_height(model, frm, to, same=False):
    """Skin height above the tips for the hop frm -> to, or None (= full travel height).
    Without LOW_HOPS: HOP_ABOVE_TIPS if the sheet model clears it (as collect.py). With LOW_HOPS:
    the height that exact hop needs (HOP_MARGIN included), and between two presses on the same
    indenter LOCAL_HOP_ABOVE_TIPS, with every part LOCAL_HOP_MARGIN above the model."""
    need = model.hop_need(frm, to)[0]
    if need > S["HOP_ABOVE_TIPS"] + 1e-9:
        return None
    if not S["LOW_HOPS"]:
        return S["HOP_ABOVE_TIPS"]
    if same:
        h = max(S["LOCAL_HOP_ABOVE_TIPS"], need - S["HOP_MARGIN"] + S["LOCAL_HOP_MARGIN"])
    else:
        h = max(need, S["APPROACH_GAP"] + 2.0)
    return round(min(h, S["HOP_ABOVE_TIPS"]), 3)


def end_lift_height(model):
    """Where a press leaves the skin (above the tips): the next hop goes higher if it must."""
    if model is None:
        return S["TRAVEL_ABOVE_TIPS"]
    return S["LOCAL_HOP_ABOVE_TIPS"] if S["LOW_HOPS"] else S["HOP_ABOVE_TIPS"]


def go_hop(rig, frame, model, frm, x, y, same=False):
    """From the last press's skin center frm to (x, y): low if this exact hop is checked safe on
    the sheet (see hop_height), else lift to the full travel height. Returns the height used."""
    h = None if (model is None or frm is None) else hop_height(model, frm, (x, y), same)
    if h is None:
        go_travel(rig, frame, x, y)
        return S["TRAVEL_ABOVE_TIPS"]
    z_hop = max(frame.skin_z(*frm, TIP_H + h), frame.skin_z(x, y, TIP_H + h))
    if rig.pos()[2] < z_hop - 0.01:
        rig.move(z=z_hop)
    rig.move(*frame.skin_xy(x, y))
    return h


def press(rig, frame, rec, ind, meta, model=None, frm=None, same=False):
    x, y = ind["x"] + meta["off_x"], ind["y"] + meta["off_y"]  # skin center target (sheet mm)
    z_nom = frame.skin_z(x, y, TIP_H)  # skin surface at the tip, from the calibration
    hop = go_hop(rig, frame, model, frm, x, y, same)
    rig.do_tare(S["TARE_N"])  # well clear: nothing touches
    z_start = z_nom + S["APPROACH_GAP"]
    rig.down_guarded(z_start, S["CONTACT_G"])

    steps, z_contact, stop = [], None, ""
    samp = rec.record(S["BASELINE_S"])
    rig.do_tare()
    steps.append(("baseline", 0, z_start, z_nom - z_start, samp))

    z, k, zs = z_start, 0, []
    while True:
        k += 1
        in_contact = z_contact is not None
        z = round(z - (S["PRESS_STEP"] if in_contact else S["APPROACH_STEP"]), 4)
        if not in_contact and z < z_nom - S["SEARCH_BELOW"]:
            stop = "no contact found"
            break
        if in_contact and z_contact - z > S["MAX_DEPTH"] + 1e-6:
            stop = "max depth"
            break
        rig.move(z=z, feed=S["FEED_PRESS"])
        samp = (rec.record(S["WINDOW_S"]) if in_contact
                else rec.record(S["APPROACH_WINDOW_S"], S["APPROACH_SETTLE_S"]))
        zs.append(z)
        f = max_g(rig, samp)
        if f > S["HARD_LIMIT_G"]:
            rig.lift(3.0)
            rec.write_press(steps + [("load", k, z, z_nom - z, samp)], meta, z_contact)
            raise Abort(f"{f:.0f} g is over HARD_LIMIT_G; lifted 3 mm")
        if z_contact is None:
            sm = sum(rig.grams(s[2]) for s in samp) / len(samp)
            if abs(sm) > S["CONTACT_G"]:
                z_contact = z
        steps.append(("approach" if z_contact is None else "load", k, z, z_nom - z, samp))
        if f > S["FORCE_STOP_G"]:
            stop = "force stop"
            break

    deepest = zs[-1] if zs else z_start
    if z_contact is not None:  # unload: same Z values back up, to UNLOAD_TO above contact
        for zu in reversed(zs[:-1]):
            if zu > z_contact + S["UNLOAD_TO"] + 1e-6:
                break
            k += 1
            rig.move(z=zu, feed=S["FEED_PRESS"])
            samp = rec.record(S["WINDOW_S"])
            steps.append(("unload", k, zu, z_nom - zu, samp))
            if S["UNLOAD_MIN_G"] > 0 and sum(rig.grams(s[2]) for s in samp) / len(samp) < S["UNLOAD_MIN_G"]:
                break
    # up to hop height (the next press decides whether its hop is low or full height)
    rig.move(z=frame.skin_z(x, y, TIP_H + end_lift_height(model)))
    rec.write_press(steps, meta, z_contact)
    peak = max(max_g(rig, st[4]) for st in steps)
    info = dict(meta, z_nominal=round(z_nom, 3), z_contact=None if z_contact is None else round(z_contact, 3),
                contact_minus_nominal_mm=None if z_contact is None else round(z_contact - z_nom, 3),
                depth_reached_mm=None if z_contact is None else round(z_contact - deepest, 3),
                peak_g=round(peak, 1), stop=stop, n_steps=len(steps), hop_mm=hop)
    off = "" if not (meta["off_x"] or meta["off_y"]) else f" off ({meta['off_x']:+.1f}, {meta['off_y']:+.1f})"
    print(f"  press {meta['press']:>2} {ind['label']:<12}{off} contact "
          + ("none" if z_contact is None else f"{z_contact - z_nom:+.2f} mm from calibrated")
          + f", depth {info['depth_reached_mm']}, peak {peak:.0f} g, stop: {stop}"
          + ("" if hop == S["HOP_ABOVE_TIPS"] else f" (came in at {hop:g} mm)"))
    if z_contact is None:
        raise Abort(f"no contact within {S['SEARCH_BELOW']} mm below the calibrated height: "
                    "the Z calibration is off (pointer left above the tops?). Try --touchoff.")
    if abs(z_contact - z_nom) > 1.0:
        print("    note: contact over 1 mm from the calibrated height; consider --touchoff")
    return info


def sweep_lag(d):
    """Seconds the real head ran behind the time estimate in one sweep (Marlin waits before it
    starts a move into an empty queue; the P_R trial measured 0.21 s down, 0.16 s up, sd < 0.04).
    From the real stop Z (M114 after M410) or, for a finished move, from when its M400 ok came."""
    if d["t_stop"] is not None:
        lag = (d["t_stop"] - d["t0"]) - (d["z_end"] - d["z0"]) * d["sgn"] / d["v"]
    else:
        lag = (d["t1"] - d["t0"]) - abs(d["z_target"] - d["z0"]) / d["v"]
    return min(0.6, max(0.0, lag))


def sweep_z(d, t):
    """Best estimate of the real head Z at time t in a finished sweep (lag-corrected). Labels only:
    the live stop checks use the uncorrected estimate, which runs ahead of the head (stops early)."""
    if d["t_stop"] is not None and t >= d["t_stop"]:
        return d["z_end"]
    run = abs(d["z_end"] - d["z0"])
    return d["z0"] + d["sgn"] * min(run, d["v"] * max(0.0, t - d["t0"] - d["lag"]))


def sweep_steps(samp, d, z_ref, z_nom, step, phase, k0):
    """Cut one sweep's samples into step-tall pieces of the (lag-corrected) head Z
    (z_ref - k*step), as (phase, step number, z, nominal depth, samples) like the stepped presses.
    phase: a function of the piece's Z, or a string."""
    bins = {}
    for s in samp:
        bins.setdefault(round((z_ref - sweep_z(d, s[0])) / step), []).append(s)
    out, k = [], k0
    for b in sorted(bins, reverse=d["sgn"] > 0):
        if len(bins[b]) < 2:
            continue
        k += 1
        z = round(z_ref - b * step, 4)
        out.append((phase(z) if callable(phase) else phase, k, z, z_nom - z, bins[b]))
    return out


def press_sweep(rig, frame, rec, ind, meta, model=None, frm=None, same=False):
    """--sweep: like press(), but the approach + load and the unload are one smooth watched
    move each (Rig.sweep), recorded the whole time."""
    x, y = ind["x"] + meta["off_x"], ind["y"] + meta["off_y"]
    z_nom = frame.skin_z(x, y, TIP_H)
    hop = go_hop(rig, frame, model, frm, x, y, same)
    rig.do_tare(S["TARE_N"])
    z_start = z_nom + S["APPROACH_GAP"]
    rig.down_guarded(z_start, S["CONTACT_G"])
    base = rec.record(S["BASELINE_S"])
    fs = list({s[3]: s[2] for s in base}.values())
    f_base = rig.grams(sum(fs) / len(fs))
    if abs(f_base) > S["CONTACT_G"]:  # mean of the baseline: already touching, Z calibration is off
        rig.lift(1.0)
        raise Abort(f"{f_base:.0f} g during the baseline, {S['APPROACH_GAP']:g} mm above the tip; lifted 1 mm")
    rig.tare = sum(fs) / len(fs)  # tare from the baseline itself (collect.py waits for a new one)
    steps = [("baseline", 0, z_start, z_nom - z_start, base)]

    # contact/first: time-estimated Z (live checks); *_t: their times (lag-corrected Z afterwards)
    st = dict(contact=None, first=None, contact_t=None, first_t=None, peak=0.0, hard=False,
              f_prev=None, unloaded_t=None)

    def check_down(f, z, t):
        if f is not None:
            st["peak"] = max(st["peak"], f)
            if st["contact"] is None:  # contact = the first of two samples in a row over CONTACT_G
                if f > S["CONTACT_G"]:
                    if st["first"] is not None:
                        st["contact"], st["contact_t"] = st["first"], st["first_t"]
                    else:
                        st["first"], st["first_t"] = z, t
                else:
                    st["first"], st["first_t"] = None, None
            if abs(f) > S["HARD_LIMIT_G"]:
                st["hard"] = True
                return "hard limit"
            rise = 0.0 if st["f_prev"] is None else max(0.0, f - st["f_prev"])
            st["f_prev"] = f
            if f + S["STOP_LOOKAHEAD"] * rise > S["FORCE_STOP_G"]:  # predicted to pass it by the next sample
                if st["contact"] is None:  # a stiff skin can get here on its first sample over CONTACT_G
                    if st["first"] is not None:
                        st["contact"], st["contact_t"] = st["first"], st["first_t"]
                    else:
                        st["contact"], st["contact_t"] = z, t
                return "force stop"
        if st["contact"] is None and z < z_nom - S["SEARCH_BELOW"]:
            return "no contact found"
        if st["contact"] is not None and st["contact"] - z >= S["MAX_DEPTH"] - 1e-6:
            return "max depth"
        return ""

    z_floor = z_nom - S["SEARCH_BELOW"] - S["MAX_DEPTH"]  # the move's end; the checks stop it sooner
    dn = rig.sweep(z_start, z_floor, S["FEED_SWEEP"], check_down)
    dn["lag"] = sweep_lag(dn)
    samp = rig.s.window(dn["t0"], dn["t1"])
    z_contact = None if st["contact"] is None else sweep_z(dn, st["contact_t"])  # lag-corrected
    ph = lambda z: "approach" if z_contact is None or z > z_contact + 1e-6 else "load"
    steps += sweep_steps(samp, dn, z_start, z_nom, S["PRESS_STEP"], ph, 0)
    peak = max([st["peak"]] + [max_g(rig, samp)] if samp else [st["peak"]])
    if st["hard"] or peak > S["HARD_LIMIT_G"]:
        rig.lift(3.0)
        rec.write_press(steps, meta, z_contact)
        raise Abort(f"{peak:.0f} g is over HARD_LIMIT_G; lifted 3 mm")

    up = None
    if z_contact is not None:
        z_up = z_contact + S["UNLOAD_TO"]

        def check_up(f, z, t):
            if f is not None:
                if abs(f) > S["HARD_LIMIT_G"]:
                    st["hard"] = True
                    return "hard limit"
                if S["UNLOAD_MIN_G"] > 0 and f < S["UNLOAD_MIN_G"] and st["unloaded_t"] is None:
                    st["unloaded_t"] = t
                    if S["UNLOAD_QUICKSTOP"]:
                        return "unloaded"
            return ""
        if z_up > dn["z_end"] + 1e-3:
            up = rig.sweep(dn["z_end"], z_up, S["FEED_SWEEP"], check_up)
            up["lag"] = sweep_lag(up)
            us = rig.s.window(up["t0"], up["t1"])
            steps += sweep_steps(us, up, z_start, z_nom, S["PRESS_STEP"], "unload", steps[-1][1])
            if st["hard"]:
                rig.lift(3.0)
                rec.write_press(steps, meta, z_contact)
                raise Abort("over HARD_LIMIT_G while unloading; lifted 3 mm")
    rig.move(z=frame.skin_z(x, y, TIP_H + end_lift_height(model)))
    rec.write_press(steps, meta, z_contact)

    stop = dn["reason"] or "max depth"
    deepest = dn["z_end"]
    rel = lambda t: None if t is None else round(t - rec.t_start, 3)
    sw = lambda d: None if d is None else dict(
        t0=rel(d["t0"]), t1=rel(d["t1"]), z0=round(d["z0"], 3), z_target=round(d["z_target"], 3),
        v_mm_s=d["v"], reason=d["reason"], t_stop=rel(d["t_stop"]), z_end=round(d["z_end"], 3),
        z_stop_est=None if d["z_stop_est"] is None else round(d["z_stop_est"], 3),
        lag_s=round(d["lag"], 3))
    info = dict(meta, z_nominal=round(z_nom, 3), z_contact=None if z_contact is None else round(z_contact, 3),
                contact_minus_nominal_mm=None if z_contact is None else round(z_contact - z_nom, 3),
                depth_reached_mm=None if z_contact is None else round(z_contact - deepest, 3),
                peak_g=round(peak, 1), stop=stop, n_steps=len(steps), hop_mm=hop,
                sweep_down=sw(dn), sweep_up=sw(up), t_unloaded=rel(st["unloaded_t"]))
    print(f"  #{meta['press']:4d} {meta['label']:<10} ({meta['off_x']:+.1f},{meta['off_y']:+.1f}) "
          f"contact " + ("none" if z_contact is None else f"{z_contact - z_nom:+.2f} mm from calibrated")
          + f", {stop} at {peak:.0f} g, {len(samp) + (len(us) if up else 0)} samples, hop {hop:g} mm")
    if z_contact is None:
        rig.move(z=frame.skin_z(x, y, TIP_H + S["TRAVEL_ABOVE_TIPS"]))
        raise Abort(f"no contact within {S['SEARCH_BELOW']} mm below the calibrated height: "
                    "the Z calibration is off. Lifted to travel height")
    if abs(z_contact - z_nom) > 1.0:
        print("    note: contact over 1 mm from the calibrated height; consider --touchoff")
    return info


def route_near(indenters, start, rng):
    """Nearest-first order from start, each pick's distance scaled by U(1, 1 + ROUTE_JITTER)."""
    left, out, cur = indenters[:], [], start
    while left:
        nxt = min(left, key=lambda i: (0.0 if cur is None else math.hypot(i["x"] - cur[0], i["y"] - cur[1]))
                  * rng.uniform(1.0, 1.0 + S["ROUTE_JITTER"]))
        left.remove(nxt)
        out.append(nxt)
        cur = (nxt["x"], nxt["y"])
    return out


class SheetModel:
    """The sheet's real geometry from its STL (cad/check_clearance.py), for two checks:
    off-center press targets (the same test as check_clearance's off-center sweep: skin square,
    board circle and pointer each keep OFFSET_MARGIN sideways room to anything on the sheet tall
    enough to reach them, with the skin PRESS_DEPTH (1.5 mm) into the tips, deeper than any
    press here), and low hops between presses (hop_ok)."""
    HOP_SLACK = 1.0  # mm added around every part for the hop check (calibration, holder play)

    def __init__(self, stem):
        import importlib.util
        import numpy as np
        from scipy.ndimage import maximum_filter
        spec = importlib.util.spec_from_file_location("check_clearance", ROOT / "cad" / "check_clearance.py")
        self.cc = cc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cc)
        self.sheet = cc.Sheet(stem)
        self.z = cc.TIP_Z - cc.PRESS_DEPTH
        # Highest sheet surface under each part, for every position of the skin center: max
        # filters of the height map with each part's footprint (grown by HOP_SLACK). The pointer
        # is taken as a flat-bottomed 3.5 mm radius cylinder at its tip (the real cone is narrower).
        self.np, H, st = np, self.sheet.H, cc.STEP

        def disk(r):
            n = int(math.ceil(r / st))
            a = np.arange(-n, n + 1) * st
            X, Y = np.meshgrid(a, a, indexing="ij")
            return X ** 2 + Y ** 2 <= r ** 2
        half = int(math.ceil((cc.SKIN_HALF + self.HOP_SLACK) / st))
        self.m_skin = maximum_filter(H, size=2 * half + 1, mode="constant", cval=0)
        self.m_board = maximum_filter(H, footprint=disk(cc.BOARD_R + self.HOP_SLACK), mode="constant", cval=0)
        self.m_ptr = maximum_filter(H, footprint=disk(3.5 + self.HOP_SLACK), mode="constant", cval=0)

    def _at(self, m, x, y):
        np, xs = self.np, self.sheet.xs
        i = np.clip(np.round((x - xs[0]) / self.cc.STEP).astype(int), 0, len(xs) - 1)
        j = np.clip(np.round((y - xs[0]) / self.cc.STEP).astype(int), 0, len(xs) - 1)
        inside = (x >= xs[0]) & (x <= xs[-1]) & (y >= xs[0]) & (y <= xs[-1])
        return np.where(inside, m[i, j], 0.0)

    def hop_need(self, a, b):
        """Lowest skin height above the tips for a straight hop of the skin center from a to b
        (sheet mm), every part HOP_MARGIN above the sheet under it. Returns (height, part)."""
        np, cc = self.np, self.cc
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.25) + 2
        t = np.linspace(0, 1, n)
        x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        req = dict(skin=(self._at(self.m_skin, x, y) - cc.TIP_Z).max(),
                   board=(self._at(self.m_board, x, y) - cc.TIP_Z - cc.BOARD_ABOVE_SKIN).max(),
                   pointer=(self._at(self.m_ptr, x, y - cc.POINTER_FORWARD) - cc.TIP_Z
                            + cc.POINTER_BELOW_SKIN).max())
        part = max(req, key=req.get)
        return float(req[part]) + S["HOP_MARGIN"], part

    def hop_ok(self, a, b):
        return self.hop_need(a, b)[0] <= S["HOP_ABOVE_TIPS"] + 1e-9

    def gap(self, ind, dx, dy):
        g = self.sheet.side_gaps(ind["x"] + dx, ind["y"] + dy, self.z, exclude=(ind["x"], ind["y"], 12.0))
        g.pop("skin_any_turn")  # the skin is mounted square; the board circle covers any turn
        return min(g.values())

    def check_all(self, indenters, r_max):
        """Every indenter, 24 directions, every 0.5 mm out to r_max (a number, or a function of
        the indenter). Returns the smallest gap."""
        worst = (99.0, None)
        for ind in indenters:
            r_ind = r_max(ind) if callable(r_max) else r_max
            n = max(1, math.ceil(r_ind / 0.5))
            for k in range(24):
                a = 2 * math.pi * k / 24
                for i in range(1, n + 1):
                    r = r_ind * i / n
                    g = self.gap(ind, r * math.cos(a), r * math.sin(a))
                    if g < worst[0]:
                        worst = (g, f"#{ind['pos']} {ind['label']} at {r:.1f} mm, {math.degrees(a):.0f} deg")
        return worst

    def pick(self, rng, ind, r_max):
        for _ in range(200):
            r = r_max * math.sqrt(rng.random())  # uniform over the circle's area
            a = 2 * math.pi * rng.random()
            dx, dy = round(r * math.cos(a), 2), round(r * math.sin(a), 2)
            if self.gap(ind, dx, dy) >= S["OFFSET_MARGIN"]:
                return dx, dy
        raise Abort(f"no safe offset found for #{ind['pos']} (should not happen after check_all)")


def touchoff(rig, frame):
    """Skin center onto the pad top, step down 0.05 mm, fit force vs Z back to zero force."""
    x, y, h = PAD
    print("\nTouch-off on the Z pad")
    go_travel(rig, frame, x, y)
    rig.do_tare()
    z_nom = frame.skin_z(x, y, h)
    rig.down_guarded(z_nom + S["TOUCH_GAP"], S["CONTACT_G"])
    rig.do_tare()
    z, pts = z_nom + S["TOUCH_GAP"], []
    while z > z_nom - 1.5:
        z = round(z - 0.05, 4)
        rig.move(z=z, feed=S["FEED_PRESS"])
        time.sleep(S["SETTLE_S"])
        f = rig.grams(rig.s.fresh_force(3))
        pts.append((z, f))
        if f > S["TOUCH_FIT_MAX_G"]:
            break
    rig.move(z=frame.skin_z(x, y, TIP_H + S["TRAVEL_ABOVE_TIPS"]))
    # The rig is stiff (~400 g/mm in the 2026-11-19 run): 0.05 mm steps are ~20 g apart,
    # so fit up to TOUCH_FIT_MAX_G to get enough points. Force vs Z was linear there.
    fit = [(zz, f) for zz, f in pts if 5.0 <= f <= S["TOUCH_FIT_MAX_G"]]
    if len(fit) < 3:
        print("  not enough contact points to fit; touch-off skipped. Points (Z, g): "
              + ", ".join(f"({zz:.2f}, {f:.0f})" for zz, f in pts[-8:]))
        return dict(failed=True, points=pts)
    n = len(fit)
    mz = sum(p[0] for p in fit) / n
    mf = sum(p[1] for p in fit) / n
    slope = sum((p[0] - mz) * (p[1] - mf) for p in fit) / sum((p[0] - mz) ** 2 for p in fit)
    z0 = mz - mf / slope
    corr = z0 - z_nom
    print(f"  contact at Z{z0:.2f}: {corr:+.2f} mm from the eye calibration "
          f"(stiffness {abs(slope):.0f} g/mm)")
    if abs(corr) > S["TOUCH_MAX_CORR"]:
        raise Abort(f"touch-off disagrees with the eye calibration by more than TOUCH_MAX_CORR "
                    f"({S['TOUCH_MAX_CORR']:g} mm): redo the calibration")
    frame.z_correction = corr
    return dict(z_contact=round(z0, 3), correction_mm=round(corr, 3), points=pts)


def hover_spots(indenters, how):
    """Which indenters to hover over (HOVER_CHECK), in visiting order. "3": the two farthest
    apart, with the one nearest the middle visited between them."""
    how = str(how).strip().lower()
    if how in ("off", "0", "false", "no", "n", "none"):
        return []
    if how in ("all", "true", "yes", "y") or len(indenters) <= 3:
        return list(indenters)
    if how != "3":
        sys.exit(f"HOVER_CHECK must be 3, all or off (got {how!r})")
    a, b = max(((p, q) for i, p in enumerate(indenters) for q in indenters[i + 1:]),
               key=lambda pq: math.hypot(pq[0]["x"] - pq[1]["x"], pq[0]["y"] - pq[1]["y"]))
    cx = sum(i["x"] for i in indenters) / len(indenters)
    cy = sum(i["y"] for i in indenters) / len(indenters)
    mid = min((i for i in indenters if i is not a and i is not b),
              key=lambda i: math.hypot(i["x"] - cx, i["y"] - cy))
    return [a, mid, b]


def hover_check(rig, frame, model, indenters, spots):
    """Hover 3 mm above each spot and ask. Moves between spots like presses do (low hop if
    model checks it safe, else full travel height). Returns (indenters to press, skin center
    now) -- the skipped ones are left out."""
    skip, here = set(), None
    for k, ind in enumerate(spots, 1):
        x, y = ind["x"], ind["y"]
        go_hop(rig, frame, model, here, x, y)  # here None = first one: full travel height
        here = (x, y)
        rig.down_guarded(frame.skin_z(x, y, TIP_H) + 3.0, S["CONTACT_G"])
        ans = input(f"  ({k}/{len(spots)}) skin center 3 mm above #{ind['pos']} {ind['label']}. "
                    "Centered? Enter = yes, s = skip it, q = quit: ").strip().lower()
        if ans == "q":
            rig.move(z=frame.skin_z(x, y, TIP_H + S["TRAVEL_ABOVE_TIPS"]))
            raise Abort("quit at the hover check")
        if ans == "s":
            skip.add(id(ind))
    if here:  # up to hop height; the first press decides whether it can stay this low
        rig.move(z=frame.skin_z(*here, TIP_H + (S["HOP_ABOVE_TIPS"] if model else S["TRAVEL_ABOVE_TIPS"])))
    return [i for i in indenters if id(i) not in skip], here


# ---------------------------------------------------------------- session
def setup_printer(rig):
    x, y, z = rig.pos()
    print(f"printer believes X{x:.2f} Y{y:.2f} Z{z:.2f}")
    rig.p.ep = any("EMERGENCY_PARSER:1" in ln for ln in rig.p.send("M115"))
    print("Z moves down: " + ("smooth, watched by the load cell (firmware has the emergency parser)"
                              if rig.p.ep else "in checked steps (firmware has no emergency parser, "
                              "so M410 can't stop a move midway)"))
    if x > 0.5:
        if input("X is not at its power-on value, so the head may not be at the left end.\n"
                 "Power cycle with the head pushed left is safer. Continue anyway? [y/N] ").strip().lower() != "y":
            raise Abort("cancelled")
    print("\nBefore anything moves:")
    print("  - the printer's power switch was ON before this program started (don't flip it now)")
    print(f"  - {SHEET} is on the base, arrow to the BACK, center screw in")
    print("  - the skin and pointer are higher than the spire tips (the bed moves to home Y)")
    print("  - your hand is near the power switch; Ctrl+C here also stops")
    if input("Go? [y/N] ").strip().lower() != "y":
        raise Abort("cancelled, nothing moved")
    rig.p.send("M84 S0")       # never switch the motors off on idle: X can't be re-homed
    rig.p.send("G92 Z100")     # Z is never homed; this lets it go down
    while True:
        raise_mm = input("Raise Z before homing Y? mm, 0 or more [0]: ").strip() or "0"
        try:
            if float(raise_mm) >= 0:
                break
        except ValueError:
            pass
        print("  a number of mm, 0 or more (this only raises; lower later during calibration)")
    if float(raise_mm) > 0:
        rig.move(z=100 + float(raise_mm))
    print("homing Y")
    rig.p.send("G28 Y", timeout=90)
    rig.p.send("M400", timeout=60)
    rig.do_tare()


RESET_BZ_MT = 25.0  # resting |Bz| above this on any chip: chips at the wrong gain (see check_board)
SKINS_FILE = ROOT / "notes" / "skins.json"


def skin_info(name):
    """The skin's entry in notes/skins.json (what it is made of), or None."""
    try:
        return json.loads(SKINS_FILE.read_text(encoding="utf-8")).get(name)
    except Exception:
        return None


def check_board(stream, seconds=3.0, ask=False):
    time.sleep(seconds)
    samp = stream.window(time.perf_counter() - seconds, time.perf_counter())
    for line in stream.info:
        print(" ", line)
    if not samp:
        sys.exit("no data lines: is skin_force_stream on the KB2040?")
    dt = samp[-1][0] - samp[0][0]
    fn = samp[-1][3] - samp[0][3]
    F = [s[2] for s in {s[3]: s for s in samp}.values()]
    mF = sum(F) / len(F)
    sd = (sum((f - mF) ** 2 for f in F) / len(F)) ** 0.5
    print(f"skin {len(samp) / dt:.1f} lines/s, load cell {fn / dt:.1f} samples/s, "
          f"load cell noise {sd:.0f} counts (~{sd / S['COUNTS_PER_G']:.2f} g)")
    bz = {c: sum(s[1][CHANNELS.index('Z_' + c)] for s in samp) / len(samp) for c in CHIPS}
    print("Bz (mT): " + "  ".join(f"{c} {v:+.2f}" for c, v in bz.items()))
    if max(abs(v) for v in bz.values()) > RESET_BZ_MT:
        # Nov 28: skin C read -53..-64 mT (skin B ~-6). The chips had lost power (cable unplugged
        # while the KB2040 stayed on) and came back at their default gain, but the firmware only
        # sets gain/resolution/filter at boot and still converts with GAIN_5X / RES_17: every
        # reading 10x too big and ~3x noisier. Unplugging and replugging the KB2040's USB fixes it.
        print(f"\n*** Bz above {RESET_BZ_MT:g} mT at rest: the skin chips were probably reset (cable "
              "unplugged while the KB2040 was on) and run at the wrong gain: readings ~10x too big. ***\n"
              "*** Unplug and replug the KB2040's USB cable (re-applies the settings), then start again. ***")
        if ask and input("Continue anyway? [y/N] ").strip().lower() != "y":
            sys.exit("stopped: reset the KB2040 first")
    return samp


def force_cal(stream):
    cal_file = ROOT / "host" / "force_cal.json"
    input("Nothing touching the skin or holder. Enter to zero...")
    zero = stream.fresh_force(20, timeout=5)
    grams = float(input("Now apply a known mass/force to the skin (e.g. press it onto a kitchen scale\n"
                        "and read the scale, or hang a weight). Hold it, type the grams, Enter: "))
    loaded = stream.fresh_force(20, timeout=5)
    cpg = abs(loaded - zero) / grams
    print(f"{cpg:.1f} counts per gram (the built-in estimate is {S['COUNTS_PER_G']:.0f})")
    cal_file.write_text(json.dumps({"counts_per_g": cpg, "date": datetime.now().isoformat()}, indent=1))
    print("saved", cal_file)


def apply_overrides(pairs):
    for p in pairs:
        k, _, v = p.partition("=")
        if k not in S:
            sys.exit(f"unknown setting {k}; settings are: {', '.join(S)}")
        S[k] = type(S[k])(v) if not isinstance(S[k], bool) else v.lower() in ("1", "true", "yes", "y")


def safe_lift(rig, dz=3.0):
    """Lift after a stop, whatever went wrong; Z up is always the safe direction."""
    try:
        print(f"  lifting {dz:g} mm so nothing stays pressed")
        rig.lift(dz)
    except Exception as e:
        print(f"  could not lift ({e!r}): the skin may still be touching; lift it by hand or power off")


def run(rig, args, jog=calibrate):
    indenters = only_filter(load_indenters(), S["ONLY"])
    if S["ONLY"]:
        print(f"ONLY={S['ONLY']}: pressing {len(indenters)} indenters "
              f"({', '.join(sorted({i['label'] for i in indenters}))})")
    assert TIP_H + S["TRAVEL_ABOVE_TIPS"] - POINTER_TO_SKIN[2] >= max(p[3] for p in CAL_POINTS) + 3.0, \
        "travel height: the pointer would pass within 3 mm of the spire tips"
    cal_file = ROOT / "host" / "force_cal.json"
    if cal_file.exists():
        rig.cpg = json.loads(cal_file.read_text())["counts_per_g"]
    print(f"load cell scale {rig.cpg:.1f} counts/g ({'measured' if cal_file.exists() else 'estimate'})")

    if S["APPROACH_GAP"] < 1.0 and not (args.touchoff or args.dry_run):
        raise SystemExit(f"APPROACH_GAP {S['APPROACH_GAP']:g} mm needs --touchoff (the eye calibration "
                         "alone was 0.4 mm off on 2026-11-27). Add --touchoff, or --set APPROACH_GAP=2")
    if not 0.3 <= S["APPROACH_GAP"] <= 3.0:
        raise SystemExit("APPROACH_GAP must be between 0.3 and 3 mm")
    if not S["APPROACH_GAP"] + 2.0 <= S["HOP_ABOVE_TIPS"] <= S["TRAVEL_ABOVE_TIPS"]:
        raise SystemExit("HOP_ABOVE_TIPS must be at least APPROACH_GAP + 2 mm and at most TRAVEL_ABOVE_TIPS")
    if S["SWEEP"] and not 6 <= S["FEED_SWEEP"] <= 60:
        raise SystemExit("FEED_SWEEP must be 6 to 60 mm/min (0.1 to 1 mm/s)")
    if not 1 <= int(S["GROUP"]) <= 10:
        raise SystemExit("--group must be 1 to 10")
    if S["ROUTE"] not in ("shuffle", "near"):
        raise SystemExit("--route must be shuffle or near")
    if S["LOW_HOPS"] and not (S["APPROACH_GAP"] + 1.0 <= S["LOCAL_HOP_ABOVE_TIPS"] <= S["HOP_ABOVE_TIPS"]
                              and S["LOCAL_HOP_MARGIN"] >= 1.0):
        raise SystemExit("LOCAL_HOP_ABOVE_TIPS must be APPROACH_GAP + 1 mm .. HOP_ABOVE_TIPS, LOCAL_HOP_MARGIN >= 1")
    spots = hover_spots(indenters, S["HOVER_CHECK"])  # checks the setting before anything moves
    if S["SEED"] < 0:
        S["SEED"] = int(time.time()) % 1000000
    print(f"seed {S['SEED']} (press order and offsets; --set SEED={S['SEED']} repeats them)")
    guard = None
    if S["HOP_ABOVE_TIPS"] < S["TRAVEL_ABOVE_TIPS"] or S["OFFSET_MM"] != 0:
        try:
            guard = SheetModel(args.sheet)
        except Exception as e:  # no STL, or no scipy: hops at full height, offsets refused
            print(f"note: no sheet model ({e}); hopping at the full travel height")
            if S["OFFSET_MM"] != 0:
                raise SystemExit("OFFSET_MM needs the sheet model")
    if guard and S["HOP_ABOVE_TIPS"] < S["TRAVEL_ABOVE_TIPS"]:
        # show what the hops will look like (centered; offsets move the ends by up to OFFSET_MM)
        need = [guard.hop_need((a["x"], a["y"]), (b["x"], b["y"]))[0]
                for a in indenters for b in indenters if a is not b]
        if need:
            ok = sum(h <= S["HOP_ABOVE_TIPS"] for h in need)
            print(f"hops between presses at {S['HOP_ABOVE_TIPS']:g} mm: {ok} of {len(need)} indenter-to-indenter "
                  f"hops pass the check (highest needed {max(need):.1f} mm); the rest use {S['TRAVEL_ABOVE_TIPS']:g} mm")
    if S["OFFSET_MM"] != 0:
        if not 0 < S["OFFSET_MM"] <= OFFSET_HARD_MAX:
            raise SystemExit(f"OFFSET_MM must be between 0 and {OFFSET_HARD_MAX} mm")
        print(f"checking off-center presses up to {S['OFFSET_MM']:g} mm on {args.sheet}.stl "
              "(every indenter, 24 directions; ~10-30 s, nothing moves)...")
        if S["OFFSET_MM"] > OFFSET_FREE_MAX:
            lims = sorted({(i["label"], offset_limit(i)) for i in indenters})
            print("  offset per indenter (tip stays 1 mm inside the skin past "
                  f"{OFFSET_FREE_MAX:g} mm): " + ", ".join(f"{l} {r:g}" for l, r in lims))
        g, where = guard.check_all(indenters, offset_limit)
        print(f"  smallest sideways room: {g:.1f} mm ({where})")
        if g < S["OFFSET_MARGIN"]:
            raise SystemExit(f"OFFSET_MM {S['OFFSET_MM']:g} is not safe on this sheet: {g:.1f} mm room at "
                             f"{where}, needs {S['OFFSET_MARGIN']:g}. Use a smaller OFFSET_MM.")

    out = ROOT / "data" / "collect" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    session = dict(sheet=SHEET, skin=args.skin, skin_info=skin_info(args.skin), settings=dict(S),
                   pointer_to_skin=POINTER_TO_SKIN,
                   counts_per_g=rig.cpg, firmware=rig.s.info[:16], indenters=indenters,
                   board=next((ln.split("board:")[1].strip() for ln in rig.s.info if "board:" in ln), "clone (pre-Dec-6 firmware)"),
                   started=datetime.now().isoformat(), presses=[])

    def save():
        (out / "session.json").write_text(json.dumps(session, indent=1, default=str))

    rec, moved = None, False
    try:
        setup_printer(rig)
        moved = True
        if S["SWEEP"] and not rig.p.ep:
            raise Abort("--sweep needs the firmware's emergency parser (M410 mid-move); run without --sweep")
        pts = jog(rig)
        n_xy = len(pts) - 1  # every spire click (all passes), then the pad
        frame = SheetFrame(pts, n_xy)
        spot = sorted({(p[0], p[1]) for p in pts[:n_xy]})
        if len(spot) == 2:
            # The two spires look the same: if they fit better the other way round, swap them.
            sw = {spot[0]: spot[1], spot[1]: spot[0]}
            alt = [sw[(p[0], p[1])] + (p[2],) + tuple(p[3:]) for p in pts[:n_xy]] + pts[n_xy:]
            frame_alt = SheetFrame(alt, n_xy)
            if sum(frame_alt.residuals) < sum(frame.residuals):  # the pad decides
                print("note: the two spires fit better the other way round; swapped them")
                pts, frame = alt, frame_alt
        meta = CAL_META if len(CAL_META) == len(pts) else [(None, None)] * len(pts)
        session["calibration_points"] = [dict(zip(("sheet_x", "sheet_y", "h", "X", "Y", "Z"), p), spire=m[0], cal_pass=m[1])
                                         for p, m in zip(pts, meta)]
        session["frame"] = dict(theta_deg=math.degrees(frame.theta), tx=frame.tx, ty=frame.ty,
                                plane=frame.plane, xy_residuals=frame.residuals, z_residuals=frame.z_residuals)
        session["calibration_stats"] = calibration_stats(frame, pts)
        save()
        check_frame(frame)
        print_calibration_stats(session["calibration_stats"])
        if args.touchoff:
            session["touchoff"] = touchoff(rig, frame)
            save()

        if args.dry_run:
            for ind in [dict(x=PAD[0], y=PAD[1], label="Z pad")] + indenters:
                go_travel(rig, frame, ind["x"], ind["y"])
                rig.down_guarded(frame.skin_z(ind["x"], ind["y"], TIP_H) + 3.0, S["CONTACT_G"])
                input(f"  skin center 3 mm above {ind['label']}. Look from the front and side, Enter: ")
                rig.move(z=frame.skin_z(ind["x"], ind["y"], TIP_H + S["TRAVEL_ABOVE_TIPS"]))
            print("dry run done, no presses")
            return out

        hop_model = guard if S["HOP_ABOVE_TIPS"] < S["TRAVEL_ABOVE_TIPS"] else None
        last_xy = None  # last skin center over the sheet (sheet mm); None = come in at full height
        if spots:
            print(f"\nhover check: {len(spots)} of {len(indenters)} indenters (HOVER_CHECK={S['HOVER_CHECK']})")
            indenters, last_xy = hover_check(rig, frame, hop_model, indenters, spots)
            if not indenters:
                raise Abort("every indenter was skipped at the hover check")
        rec = Recorder(rig, out)
        rng = random.Random(S["SEED"])
        rng_off = random.Random(S["SEED"] + 1)  # separate, so the press order matches OFFSET_MM=0 runs
        n = 0
        group = int(S["GROUP"])
        rounds = math.ceil(S["REPS"] / group)
        do_press = press_sweep if S["SWEEP"] else press
        t_run = time.perf_counter()
        for r in range(rounds):
            if S["ROUTE"] == "near":
                order = route_near(indenters, last_xy, rng)
            else:
                order = indenters[:]
                rng.shuffle(order)
            k_round = min(group, S["REPS"] - r * group)
            print(f"\nround {r + 1}/{rounds}" + (f" ({k_round} presses per indenter)" if group > 1 else ""))
            for ind in order:
                for j in range(k_round):
                    n += 1
                    dx, dy = guard.pick(rng_off, ind, offset_limit(ind)) if S["OFFSET_MM"] else (0.0, 0.0)
                    meta = dict(press=n, round=r, pos=ind["pos"], label=ind["label"], label_idx=ind["label_idx"],
                                off_x=dx, off_y=dy)
                    info = do_press(rig, frame, rec, ind, meta, hop_model, last_xy, same=j > 0)
                    last_xy = (ind["x"] + dx, ind["y"] + dy)
                    session["presses"].append(info)
                    save()
            dt = time.perf_counter() - t_run
            print(f"  {n} presses in {dt / 60:.1f} min: {3600 * n / dt:.0f} per hour")
        if last_xy:  # straight up to the full travel height before handing back
            rig.move(z=frame.skin_z(*last_xy, TIP_H + S["TRAVEL_ABOVE_TIPS"]))
        print("\ndone")
    except KeyboardInterrupt:
        if moved:
            print("\nCtrl+C: quick stop, lifting 3 mm")
            rig.emergency()
        else:
            print("\nCtrl+C")
    except Abort as e:
        print(f"\nSTOPPED: {e}")
        session["stopped"] = str(e)
        if moved:  # never leave the skin pressed (e.g. the load cell USB dropped mid-press)
            safe_lift(rig)
    except Exception as e:  # an unexpected error: lift if the printer still answers, then show it
        session["stopped"] = f"error: {e!r}"
        if moved:
            print(f"\nERROR: {e!r}")
            safe_lift(rig)
        raise
    finally:
        session["ended"] = datetime.now().isoformat()
        save()
        if rec:
            rec.close()
        print("saved to", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-board", action="store_true", help="read the skin + load cell stream only")
    ap.add_argument("--force-cal", action="store_true", help="known-mass load cell calibration")
    ap.add_argument("--dry-run", action="store_true", help="calibrate and hover, no presses")
    ap.add_argument("--touchoff", action="store_true", help="check Z with the load cell on the pad")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--cal-passes", type=int, default=None, metavar="N",
                    help="click every spire N times (passes 2+ blind, with gr) and fit them all: "
                         "smaller and measured calibration error. Default 1 (as before)")
    ap.add_argument("--fast", action="store_true",
                    help="shorter step timing (FAST below; same moves, same depths). --set still wins")
    ap.add_argument("--sweep", action="store_true", help="smooth watched press instead of Z steps (see top)")
    ap.add_argument("--group", type=int, default=None, metavar="N", help="N presses per indenter visit")
    ap.add_argument("--route", choices=["shuffle", "near"], default=None, help="indenter order per round")
    ap.add_argument("--low-hops", action="store_true", help="hop only as high as each hop needs")
    ap.add_argument("--sheet", default="quick_1",
                    help="sheet file stem in cad/out/sheets: quick_1, variety_1, variety_2, variety_3")
    ap.add_argument("--skin", help="which skin is on the board, e.g. A (Nov 2026 skin, flipped lft "
                    "magnet) or B. Saved with the run; the training script won't mix skins")
    args = ap.parse_args()
    if not (args.check_board or args.force_cal or args.skin):
        sys.exit("say which skin is on the board: --skin A (the old one, flipped lft magnet), --skin B, ...")
    if args.skin:
        info = skin_info(args.skin)
        if info is None:
            print(f"note: skin {args.skin} is not in notes/skins.json; add it there (what it is made of) "
                  "so its data can be compared and pooled later")
        else:
            print(f"skin {args.skin}: {info.get('tpu')} TPU, infill {info.get('infill_pct')} %, "
                  f"{info.get('polarity')}" + (f", copy of {info['copy_of']}" if info.get("copy_of") else ""))
    if args.fast:
        S.update(FAST)
    if args.cal_passes is not None:
        S["CAL_PASSES"] = args.cal_passes
    if args.sweep:
        S["SWEEP"] = 1
    if args.group is not None:
        S["GROUP"] = args.group
    if args.route is not None:
        S["ROUTE"] = args.route
    if args.low_hops:
        S["LOW_HOPS"] = 1
    apply_overrides(args.set)
    if not 1 <= int(S["CAL_PASSES"]) <= 10:
        sys.exit("--cal-passes must be 1 to 10")
    global SHEET, INDENTER_CSV
    INDENTER_CSV = SHEETS_DIR / f"{args.sheet}.csv"
    if not INDENTER_CSV.exists():
        sys.exit(f"no sheet file {INDENTER_CSV}")
    with open(INDENTER_CSV) as f:
        SHEET = next(csv.DictReader(f))["sheet"]
    load_cal(SHEETS_DIR / f"{args.sheet}_cal.json")
    print(f"sheet {SHEET}: {len(load_indenters())} indenters, pad top {PAD[2]:.1f} mm "
          f"({PAD[2] - TIP_H:+.1f} vs the tips)")

    stream = Stream(find_port(KB2040_VID, "KB2040"))
    try:
        if args.check_board:
            check_board(stream)
            return
        if args.force_cal:
            time.sleep(1.0)
            force_cal(stream)
            return
        check_board(stream, 2.0, ask=True)
        printer = Printer(find_port(PRINTER_VID, "Printer"))
        try:
            run(Rig(printer, stream), args)
        finally:
            printer.close()
    finally:
        stream.close()


if __name__ == "__main__":
    main()
