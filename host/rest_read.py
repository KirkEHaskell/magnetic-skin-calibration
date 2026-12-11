"""Read a skin's RESTING field (no pressing, the printer is never touched) and fit where its magnet sits.

Opens ONLY the KB2040 skin stream (never the printer port), averages all 15 channels for a few
seconds and appends one row to notes/rest_reads.csv. Close collect_fast first: a running session
holds the KB2040 port and this program will just say the port is busy.

Head position matters (the steel bed and the steppers add a background that changes with where the
head is), so do every read with the head parked in the SAME spot, and start each sitting with a
bare-board read (no skin): it is subtracted from the skin reads of that sitting.

  python host/rest_read.py --bare                 # board with NO skin on it, first, every sitting
  python host/rest_read.py P_C3 --site C          # a single-magnet probe: also fits its pose
  python host/rest_read.py I75b                   # any skin: just saves the 15 readings

--site (C R L F N) = where the probe's magnet should be; the fit prints its position, height,
tilt and strength next to the nominal. Repeat a skin after remounting it to see the mount's share.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_fast import Stream, find_port, KB2040_VID, CHANNELS  # noqa: E402  (defines only)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notes" / "rest_reads.csv"
POS = np.array([[0, 0, 0], [7, 0, 0], [-7, 0, 0], [0, 7, 0], [0, -7, 0]], float)  # chips: ctr rgt lft far near
SITE_XY = {"C": (0, 0), "R": (7, 0), "L": (-7, 0), "F": (0, 7), "N": (0, -7)}


def dipole(p, m):
    r = POS - p
    d = np.linalg.norm(r, axis=1)[:, None]
    rh = r / d
    return ((3 * (rh @ m)[:, None] * rh - m) / d ** 3).ravel()   # mT for m in mT*mm^3


def fit_pose(B, site, sign):
    """B: 15 readings (bare-board subtracted). One magnet near site. Returns x, y, z, tilt, |m|, rms."""
    from scipy.optimize import least_squares
    x0, y0 = SITE_XY[site]
    f = lambda q: dipole(q[:3], q[3:6]) - B
    r = least_squares(f, [x0, y0, 4.2, 0, 0, 300.0 * sign])
    q = r.x
    mag = np.linalg.norm(q[3:6])
    tilt = np.degrees(np.arccos(min(1.0, abs(q[5]) / mag)))
    return q[0], q[1], q[2], tilt, mag, np.sqrt(np.mean(r.fun ** 2)) * 1000


def last_bare():
    if not OUT.exists():
        return None, None
    rows = [r for r in csv.DictReader(open(OUT)) if r["skin"] == "BARE"]
    if not rows:
        return None, None
    r = rows[-1]
    return np.array([float(r[c]) for c in CHANNELS]), r["time"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("skin", nargs="?", help="skin name (as in notes/skins.json)")
    ap.add_argument("--bare", action="store_true", help="board with no skin: background for this sitting")
    ap.add_argument("--site", choices=list(SITE_XY), help="single-magnet probe: where its magnet is")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if not a.bare and not a.skin:
        sys.exit("give a skin name, or --bare")
    name = "BARE" if a.bare else a.skin

    try:
        stream = Stream(find_port(KB2040_VID, "KB2040"))
    except Exception as e:
        sys.exit(f"could not open the KB2040 ({e}). Is collect_fast still running? Close it first.")
    time.sleep(1.0 + a.seconds)
    now = time.perf_counter()
    samp = stream.window(now - a.seconds, now)
    stream.running = False
    if len(samp) < 20:
        sys.exit(f"only {len(samp)} lines in {a.seconds:.0f} s: is skin_force_stream on the KB2040?")
    V = np.array([s[1] for s in samp])
    mean, sd = V.mean(0), V.std(0)
    if np.abs(mean[2::3]).max() > 25:
        sys.exit("resting |Bz| above 25 mT: chips at the wrong gain. Unplug/replug the KB2040 USB and retry.")

    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "skin", "site", "seconds", "n"] + CHANNELS + [f"sd_{c}" for c in CHANNELS] + ["note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), name, a.site or "", a.seconds, len(samp)]
                   + [f"{v:.4f}" for v in mean] + [f"{v:.4f}" for v in sd] + [a.note])
    print(f"{name}: {len(samp)} lines, noise (sd) median {np.median(sd)*1000:.0f} uT; saved to {OUT.name}")
    print("Bz (mT): " + "  ".join(f"{c.split('_')[1]} {v:+.2f}" for c, v in zip(CHANNELS[2::3], mean[2::3])))
    if a.bare:
        return

    bare, t_bare = last_bare()
    if bare is None:
        print("no bare-board read yet: run  python host/rest_read.py --bare  (no skin) and read again")
        return
    B = mean - bare
    print(f"minus the bare-board read of {t_bare}")
    if a.site:
        own = B[3 * "C R L F N".split().index(a.site) + 2]
        x, y, z, tilt, mag, rms = fit_pose(B, a.site, np.sign(own) or -1)
        x0, y0 = SITE_XY[a.site]
        print(f"magnet: x {x:+.2f}  y {y:+.2f} mm  (nominal {x0:+.0f}, {y0:+.0f}; off by {np.hypot(x-x0, y-y0):.2f} mm)")
        print(f"        height {z:.2f} mm above the chips, tilt {tilt:.1f} deg, strength {mag:.0f} mT*mm^3,"
              f" pole {'same as I' if own < 0 else 'FLIPPED vs I'}; fit rms {rms:.0f} uT")


if __name__ == "__main__":
    main()
