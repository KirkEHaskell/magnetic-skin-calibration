"""Does the X stepper motor disturb the skin's magnetometer readings?

Setup: KB2040 running firmware/reskin5x_stream (skin on STEMMA QT), printer on USB.
Push the print head all the way LEFT (next to the X motor) with the printer on but idle.
The printer must not have moved X since power-on (it then believes X = -13, its minimum).

What it does (no Z moves, no X homing):
  1. Records the skin at the start position (motors as they are).
  2. G28 Y (homes Y; the bed moves, the head doesn't).
  3. Records at the start position with motors powered.
  4. Steps the head RIGHT, away from the motor, to each offset in OFFSETS, recording at each.
  5. Returns to the start and records again (drift / repeatability check).
  6. Turns the motors off (M18) and records again (powered vs unpowered motor).
At each stop it waits SETTLE_S, then averages WINDOW_S of skin samples.
Differences are reported against the farthest position (least motor influence).

Ctrl+C at any point sends M410 (quick stop) to the printer.

Run:  python host/stepper_field_test.py          (asks for confirmation)
      python host/stepper_field_test.py --yes    (skips the confirmation)
Output: data/stepper_test/<date_time>/samples.csv, summary.csv, delta_vs_x.png
"""
import argparse
import csv
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import serial
import serial.tools.list_ports

PRINTER_VID = 0x1A86  # CH340 on the Creality board
KB2040_VID = 0x239A   # Adafruit
BAUD = 115200

OFFSETS = [0, 2, 5, 10, 15, 20, 30, 40, 60, 80, 120, 160]  # mm right of the start (left end)
MAX_OFFSET = 180.0     # hard cap; the printer's soft limit allows 233 mm from the left end
FEED = 1500            # mm/min (25 mm/s)
SETTLE_S = 1.5         # wait after each move before recording
WINDOW_S = 3.0         # recording window per stop (~8 skin samples/s)
CHIPS = ["ctr", "rgt", "lft", "far", "near"]
CHANNELS = [f"{a}_{c}" for c in CHIPS for a in "XYZ"]


def find_port(vid, what):
    for p in serial.tools.list_ports.comports():
        if p.vid == vid:
            return p.device
    sys.exit(f"{what} not found (USB vendor id {vid:#06x}). Is it plugged in?")


class SkinReader:
    """Reads reskin5x_stream lines in the background, keeps (time, values) pairs."""

    def __init__(self, port):
        self.ser = serial.Serial(port, BAUD, timeout=0.5)
        self.samples = deque(maxlen=20000)
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            try:
                line = self.ser.readline().decode(errors="replace").strip()
            except serial.SerialException:
                break
            if not line or line.startswith("#"):
                continue
            vals = {}
            for part in line.split(","):
                k, _, v = part.partition(":")
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
            if all(c in vals for c in CHANNELS):
                with self.lock:
                    self.samples.append((time.time(), vals))

    def window(self, t0, t1):
        with self.lock:
            return [v for t, v in self.samples if t0 <= t <= t1]

    def close(self):
        self.running = False
        time.sleep(0.6)
        self.ser.close()


class Printer:
    def __init__(self, port):
        self.ser = serial.Serial(port, BAUD, timeout=0.2)
        time.sleep(2.0)  # in case opening the port rebooted the board
        self.ser.reset_input_buffer()

    def send(self, cmd, timeout=10.0):
        """Send one G-code line and wait for its 'ok'. Raises on errors or timeout."""
        self.ser.write((cmd + "\n").encode())
        t0, lines = time.time(), []
        while time.time() - t0 < timeout:
            line = self.ser.readline().decode(errors="replace").strip()
            if not line:
                continue
            lines.append(line)
            if line.startswith("ok"):
                return lines
            low = line.lower()
            if low.startswith("error") or "halted" in low or "kill" in low:
                raise RuntimeError(f"printer error on '{cmd}': {line}")
        raise TimeoutError(f"no 'ok' for '{cmd}' after {timeout:.0f} s (got {lines})")

    def x(self):
        for line in self.send("M114"):
            if line.startswith("X:"):
                return float(line.split()[0][2:])
        raise RuntimeError("M114 gave no position")

    def quick_stop(self):
        try:
            self.ser.write(b"M410\n")  # emergency parser: stops motion immediately
            self.ser.flush()
        except serial.SerialException:
            pass


def record(skin, label, offset, rows, summary):
    time.sleep(SETTLE_S)
    t0 = time.time()
    time.sleep(WINDOW_S)
    samp = skin.window(t0, time.time())
    if len(samp) < 5:
        raise RuntimeError(f"only {len(samp)} skin samples at '{label}': is reskin5x_stream running?")
    for v in samp:
        rows.append([label, offset] + [v[c] for c in CHANNELS] + [v.get("sat", "")])
    n = len(samp)
    mean = {c: sum(v[c] for v in samp) / n for c in CHANNELS}
    std = {c: (sum((v[c] - mean[c]) ** 2 for v in samp) / n) ** 0.5 for c in CHANNELS}
    summary.append({"label": label, "offset": offset, "n": n, "mean": mean, "std": std})
    print(f"  {label:<12} X+{offset:>5.0f} mm  n={n:>3}  "
          + "  ".join(f"Bz_{c} {mean['Z_' + c]:+7.3f}" for c in CHIPS))


def report(summary, out):
    ref = next(s for s in summary if s["label"] == "out" and s["offset"] == max(OFFSETS))
    noise = sorted(s["std"][c] for s in summary for c in CHANNELS)[len(summary) * len(CHANNELS) // 2]
    print(f"\nDifferences from the farthest position (X+{max(OFFSETS)} mm), mT. "
          f"Typical noise (1 std): {noise:.4f} mT")
    print(f"  {'stop':<12} {'X+mm':>6}  " + "  ".join(f"{c:>6}" for c in CHIPS) + "   (|dB| per chip, all 3 axes)")
    rows = []
    for s in summary:
        mags = []
        for c in CHIPS:
            d = [s["mean"][f"{a}_{c}"] - ref["mean"][f"{a}_{c}"] for a in "XYZ"]
            mags.append((d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** 0.5)
        rows.append([s["label"], s["offset"], s["n"]] + [f"{m:.4f}" for m in mags])
        print(f"  {s['label']:<12} {s['offset']:>6.0f}  " + "  ".join(f"{m:6.3f}" for m in mags))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "x_offset_mm", "n"] + [f"dB_{c}_mT" for c in CHIPS])
        w.writerows(rows)

    def diff(a, b):
        sa = next((s for s in summary if s["label"] == a), None)
        sb = next((s for s in summary if s["label"] == b), None)
        if sa and sb:
            return max(abs(sa["mean"][c] - sb["mean"][c]) for c in CHANNELS)

    for a, b, what in (("powered", "back", "drift + repeatability (start, before vs after the sweep)"),
                       ("back", "motors_off", "motor current (powered vs off, at the start)"),
                       ("start", "motors_off", "start vs end, both unpowered")):
        d = diff(a, b)
        if d is not None:
            print(f"  {what}: largest channel change {d:.4f} mT")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sweep = [s for s in summary if s["label"] in ("powered", "out")]
        xs = [s["offset"] for s in sweep]
        fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharey=True)
        for ax, c in zip(axes, CHIPS):
            for a in "XYZ":
                ax.plot(xs, [s["mean"][f"{a}_{c}"] - ref["mean"][f"{a}_{c}"] for s in sweep], "o-", ms=3, label=f"B{a.lower()}")
            ax.set_title(c)
            ax.set_xlabel("head X from left end (mm)")
            ax.axhline(0, color="0.7", lw=0.8)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel(f"B - B(X+{max(OFFSETS)}) (mT)")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(out / "delta_vs_x.png", dpi=110)
        print(f"  plot: {out / 'delta_vs_x.png'}")
    except Exception as e:
        print("  plot skipped:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args()
    assert max(OFFSETS) <= MAX_OFFSET and min(OFFSETS) == 0

    printer_port = find_port(PRINTER_VID, "Printer")
    skin_port = find_port(KB2040_VID, "KB2040")
    print(f"printer {printer_port}, skin {skin_port}")

    skin = SkinReader(skin_port)
    time.sleep(2.0)
    if not skin.window(time.time() - 2.0, time.time()):
        skin.close()
        sys.exit("No skin data. Is reskin5x_stream on the KB2040?")

    pr = Printer(printer_port)
    x0 = pr.x()
    if x0 > 0.5:
        skin.close()
        sys.exit(f"Printer believes X = {x0:.2f}, expected about -13 (its power-on minimum). "
                 "Power cycle the printer with the head pushed all the way left, then rerun.")

    print("\nBefore it moves, check:")
    print("  - the head is pushed all the way LEFT, next to the X motor")
    print("  - nothing on the bed can hit the skin while the bed moves to home Y")
    print(f"  - the path {max(OFFSETS)} mm to the RIGHT of the head is clear")
    print("  - your hand is near the power switch (Ctrl+C here also stops the motion)")
    if not args.yes and input("Go? [y/N] ").strip().lower() != "y":
        skin.close()
        sys.exit("Cancelled, nothing moved.")

    out = Path(__file__).resolve().parent.parent / "data" / "stepper_test" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    try:
        print("\nrecording at the start, motors as they are")
        record(skin, "start", 0, rows, summary)
        print("homing Y")
        pr.send("G28 Y", timeout=90)
        pr.send("M400", timeout=30)
        record(skin, "powered", 0, rows, summary)

        pr.send("G91")
        pos = 0
        for off in OFFSETS[1:]:
            pr.send(f"G1 X{off - pos:.3f} F{FEED}")
            pr.send("M400", timeout=30)
            pos = off
            record(skin, "out", off, rows, summary)
        pr.send(f"G1 X{-pos:.3f} F{FEED}")
        pr.send("M400", timeout=30)
        pos = 0
        pr.send("G90")
        record(skin, "back", 0, rows, summary)
        pr.send("M18")
        record(skin, "motors_off", 0, rows, summary)
    except KeyboardInterrupt:
        pr.quick_stop()
        print("\nStopped (M410 sent). Data so far is saved.")
    except Exception as e:
        pr.quick_stop()
        print(f"\nStopped on error (M410 sent): {e}")
    finally:
        with open(out / "samples.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "x_offset_mm"] + [f"{c}_mT" for c in CHANNELS] + ["sat"])
            w.writerows(rows)
        print(f"\nsaved {len(rows)} samples to {out}")
        skin.close()
        pr.ser.close()

    if any(s["label"] == "out" and s["offset"] == max(OFFSETS) for s in summary):
        report(summary, out)


if __name__ == "__main__":
    main()
