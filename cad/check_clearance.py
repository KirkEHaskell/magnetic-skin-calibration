"""Clearance check on the real sheet geometry (the STL), for every press and calibration move.

Builds a height map of each sheet from its STL (highest surface at every 0.25 mm point), then
puts the parts that hang below the head at each position host/collect.py moves them to and
measures how much room is left:

  skin    20 x 20 mm TPU square (tpu_skin.py), its surface at the skin height. Checked as a
          square in its mounted orientation AND as the 14.1 mm circle around it (any rotation).
  board   eSkin board 6 mm above the skin surface; with its connector tail it reaches ~20.2 mm
          from the skin center (reskin_board.py), so a 20.2 mm circle (any rotation).
  pointer on the holder, POINTER_FORWARD toward the front of the skin center, tip 0.5 mm below
          the skin surface; modeled as the 23 deg point of the point test (1 mm flat tip,
          widening to 7 mm over 7 mm).
The skin holder body itself is not modeled (checked by eye, Nov 2026).

Moves checked (sheet coordinates; heights above the sheet BOTTOM):
  press     skin center on each indenter, pressed PRESS_DEPTH into it (deeper than any setting
            used so far: MAX_DEPTH 1.0 mm, ~0.5 mm at the 200 g force stop)
  touchoff  skin center on the Z pad, 0.5 mm into it
  spire     pointer tip on each spire tip / on the pad (calibration)
  travel    skin TRAVEL_ABOVE_TIPS above the indenter tips, anywhere over the sheet
For every part it reports the vertical room (how far the part is above the highest sheet
surface under it), excluding the indenter or pad being pressed on purpose. Negative = collision.

Run:  python check_clearance.py              -> every sheet with an STL in out/sheets
      python check_clearance.py variety_3
"""
import csv
import struct
import sys
from math import radians, tan
from pathlib import Path

import numpy as np

SHEETS_DIR = Path(__file__).parent / "out" / "sheets"
PLATE_T, TIP_H = 6.0, 25.0
TIP_Z = PLATE_T + TIP_H                     # indenter tips, above the sheet bottom
SPIRES = [(-62.5, 37.5), (62.5, -62.5)]     # QUICK 1 positions, shared by every sheet
SPIRE_Z = PLATE_T + 35.0
PAD = (63.0, 38.0)
PAD_Z = PLATE_T + 27.0
PAD_R = 4.0
POINTER_FORWARD = 17.0
POINTER_BELOW_SKIN = 0.5
SKIN_HALF = 10.0                            # 20 x 20 mm
SKIN_DIAG = SKIN_HALF * 2 ** 0.5
BOARD_ABOVE_SKIN = 6.0
BOARD_R = 20.2
PRESS_DEPTH = 1.5
TRAVEL_ABOVE_TIPS = 15.0
STEP = 0.25
WARN_V = 1.0                                # flag vertical room below this (mm)


def read_stl(path):
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:300]:
        v = [list(map(float, ln.split()[1:4])) for ln in data.decode().splitlines()
             if ln.strip().startswith("vertex")]
        return np.array(v).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    a = np.frombuffer(data[84:84 + n * 50],
                      dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def height_map(tris, lo=-72.0, hi=72.0):
    """Highest surface z at each grid point (0 where there is nothing)."""
    xs = np.arange(lo, hi + STEP / 2, STEP)
    H = np.zeros((len(xs), len(xs)))
    for t in tris:
        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = t
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-12:
            continue
        i0, i1 = np.searchsorted(xs, [min(x0, x1, x2) - 1e-9, max(x0, x1, x2) + 1e-9])
        j0, j1 = np.searchsorted(xs, [min(y0, y1, y2) - 1e-9, max(y0, y1, y2) + 1e-9])
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(xs[i0:i1], xs[j0:j1], indexing="ij")
        a = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / d
        b = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / d
        c = 1 - a - b
        inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        if inside.any():
            z = a * z0 + b * z1 + c * z2
            sub = H[i0:i1, j0:j1]
            np.maximum(sub, np.where(inside, z, 0), out=sub)
    return xs, H


class Sheet:
    def __init__(self, stem):
        self.stem = stem
        self.xs, self.H = height_map(read_stl(SHEETS_DIR / f"{stem}.stl"))
        self.X, self.Y = np.meshgrid(self.xs, self.xs, indexing="ij")
        with open(SHEETS_DIR / f"{stem}.csv") as f:
            self.ind = [(int(r["pos"]), float(r["x"]), float(r["y"]), r["family"]) for r in csv.DictReader(f)]
        import json
        cal = SHEETS_DIR / f"{stem}_cal.json"
        if cal.exists():  # spire and pad positions / heights as built for this sheet
            c = json.loads(cal.read_text())
            self.spires = [(s["x"], s["y"]) for s in c["spires"]]
            self.spire_z = PLATE_T + c["spires"][0]["top"]
            self.pad = (c["pad"]["x"], c["pad"]["y"])
            self.pad_z = PLATE_T + c["pad"]["top"]
        else:
            self.spires, self.spire_z, self.pad, self.pad_z = SPIRES, SPIRE_Z, PAD, PAD_Z

    def highest(self, mask, exclude=None):
        """Highest sheet surface inside mask, leaving out a circle (x, y, r)."""
        if exclude is not None:
            ex, ey, er = exclude
            mask = mask & ((self.X - ex) ** 2 + (self.Y - ey) ** 2 > er ** 2)
        return self.H[mask].max() if mask.any() else 0.0

    def room(self, cx, cy, skin_z, exclude=None):
        """Vertical room for skin (square and any-rotation circle), board and pointer."""
        dx, dy = self.X - cx, self.Y - cy
        r2 = dx ** 2 + dy ** 2
        square = (np.abs(dx) <= SKIN_HALF) & (np.abs(dy) <= SKIN_HALF)
        out = dict(
            skin=skin_z - self.highest(square, exclude),
            skin_any_turn=skin_z - self.highest(r2 <= SKIN_DIAG ** 2, exclude),
            board=skin_z + BOARD_ABOVE_SKIN - self.highest(r2 <= BOARD_R ** 2, exclude),
        )
        # pointer: point with a 1 mm flat tip widening at 23 deg to 7 mm across over 7 mm
        px, py, tip = cx, cy - POINTER_FORWARD, skin_z - POINTER_BELOW_SKIN
        pr = np.sqrt((self.X - px) ** 2 + (self.Y - py) ** 2)
        near = pr <= 3.5
        surf = tip + np.clip(pr - 0.5, 0, None) / tan(radians(23.0))
        if exclude is not None:
            ex, ey, er = exclude
            near &= (self.X - ex) ** 2 + (self.Y - ey) ** 2 > er ** 2
        out["pointer"] = float((surf - self.H)[near].min()) if near.any() else 99.0
        return out

    def side_gaps(self, cx, cy, skin_z, exclude=None):
        """Sideways room: from each part's outline to the nearest sheet point tall enough to hit
        it (higher than that part's bottom)."""
        keep = np.ones_like(self.H, bool)
        if exclude is not None:
            ex, ey, er = exclude
            keep = (self.X - ex) ** 2 + (self.Y - ey) ** 2 > er ** 2
        dx, dy = np.abs(self.X - cx), np.abs(self.Y - cy)

        def gap(dist, bottom, size):
            hit = keep & (self.H > bottom)
            return float(dist[hit].min() - size) if hit.any() else 99.0
        tip = skin_z - POINTER_BELOW_SKIN
        pdist = np.sqrt((self.X - cx) ** 2 + (self.Y - (cy - POINTER_FORWARD)) ** 2)
        return dict(
            skin=gap(np.maximum(dx, dy), skin_z, SKIN_HALF),                    # square as mounted
            skin_any_turn=gap(np.sqrt(dx ** 2 + dy ** 2), skin_z, SKIN_DIAG),
            board=gap(np.sqrt(dx ** 2 + dy ** 2), skin_z + BOARD_ABOVE_SKIN, BOARD_R),
            pointer=gap(pdist, tip, 0.5),                                        # 1 mm flat tip
        )


OFFSET_MARGIN = 2.0      # an off-center press is safe if every part keeps this much sideways room
OFFSET_MAX = 12.0
OFFSET_STEP = 0.5
OFFSET_ANGLES = 24       # directions, every 15 deg


def tip_radius(row):
    """Radius around the indenter center holding its top part (same as indenter_sheets.tip_r)."""
    f = row["family"]
    if f in ("sphere", "flat"):
        return float(row["d"]) / 2
    if f == "edge":
        return (6.0 ** 2 + 6.0 ** 2) ** 0.5   # 12 x 12 mm ridge block, any rotation
    if f == "two_point":
        return (float(row["spacing"]) + float(row["d"])) / 2
    if f in ("ellipse", "ring"):    # CORE / SIZES / SHAPES sheets (Dec 2026)
        return float(row["a"] if f == "ellipse" else row["d"]) / 2
    if f == "square":
        return float(row["s"]) / 2 ** 0.5
    if f == "rod":
        return ((float(row["length"]) / 2) ** 2 + (float(row["d"]) / 2) ** 2) ** 0.5
    return 6.0


def offset_report(sheet):
    """Largest off-center press in every direction for each indenter: the skin center moved by
    up to OFFSET_MAX from the indenter, every part keeping OFFSET_MARGIN sideways room."""
    with open(SHEETS_DIR / f"{sheet.stem}.csv") as f:
        rows = {int(r["pos"]): r for r in csv.DictReader(f)}
    print(f"\n=== {sheet.stem.upper()}: off-center presses (skin center moved from the indenter center)")
    print(f"  {'press':<22}{'safe in every direction':>24}{'limited toward':>17}{'by':>9}"
          f"{'stays on skin':>16}")
    worst = (99.0, "")
    for pos, x, y, fam in sheet.ind:
        best, limit_dir, limit_part = OFFSET_MAX, "", ""
        for k in range(OFFSET_ANGLES):
            a = 2 * np.pi * k / OFFSET_ANGLES
            r = 0.0
            while r + OFFSET_STEP <= OFFSET_MAX + 1e-9:
                rr = r + OFFSET_STEP
                g = sheet.side_gaps(x + rr * np.cos(a), y + rr * np.sin(a), TIP_Z - PRESS_DEPTH,
                                    exclude=(x, y, 12.0))
                g = {p: v for p, v in g.items() if p != "skin_any_turn"}
                if min(g.values()) < OFFSET_MARGIN:
                    if rr - OFFSET_STEP < best:
                        best = rr - OFFSET_STEP
                        deg = round(np.degrees(a)) % 360
                        limit_dir = {0: "right", 90: "back", 180: "left", 270: "front"}.get(deg, f"{deg} deg")
                        limit_part = min(g, key=g.get)
                    break
                r = rr
        on_skin = SKIN_HALF - 1.0 - tip_radius(rows[pos])   # whole tip stays 1 mm inside the skin
        print(f"  #{pos:<3}{fam:<18}{best:>18.1f} mm{limit_dir:>17}{limit_part:>9}{on_skin:>13.1f} mm")
        if best < worst[0]:
            worst = (best, f"#{pos} {fam}")
    print(f"  smallest safe offset on this sheet: {worst[0]:.1f} mm ({worst[1]})")
    return worst[0]


def report(sheet):
    print(f"\n=== {sheet.stem.upper()}  (mm; negative = collision)")
    print(f"  {'':<26}{'---- vertical room ----':>30}   {'--- sideways gap to anything tall enough ---':>45}")
    print(f"  {'move':<26}{'skin':>7}{'skin*':>7}{'board':>7}{'pointer':>8}   "
          f"{'skin':>9}{'skin*':>9}{'board':>9}{'pointer':>9}")
    worst = {}

    def row(name, r, g=None):
        g = g or {}
        bad = min(r.values()) < WARN_V and min(g.values(), default=99) < 2.0
        flag = "  <-- CHECK" if bad else ""
        side = "".join(f"{(g[k] if g[k] < 99 else float('nan')):9.1f}" for k in r) if g else ""
        print(f"  {name:<26}{r['skin']:7.1f}{r['skin_any_turn']:7.1f}{r['board']:7.1f}{r['pointer']:8.1f}   {side}{flag}")
        for k, v in r.items():
            if v < worst.get(k, (99, ""))[0]:
                worst[k] = (v, name)
        for k, v in g.items():
            if v < worst.get("side " + k, (99, ""))[0]:
                worst["side " + k] = (v, name)

    def move(name, cx, cy, skin_z, exclude):
        row(name, sheet.room(cx, cy, skin_z, exclude), sheet.side_gaps(cx, cy, skin_z, exclude))

    skin_press = TIP_Z - PRESS_DEPTH
    for pos, x, y, fam in sheet.ind:
        # the pressed indenter itself is supposed to touch: leave out a 12 mm circle around it
        # (its tip and pedestal top; the 22 mm two-point pedestals reach 11 mm, all below the skin)
        move(f"press #{pos} {fam}", x, y, skin_press, (x, y, 12.0))
    pad, pad_z = sheet.pad, sheet.pad_z
    move("touchoff on Z pad", *pad, pad_z - 0.5, (*pad, 6.5))
    for i, (sx, sy) in enumerate(sheet.spires):
        # pointer tip on the spire tip: skin center POINTER_FORWARD behind, 0.5 mm higher
        move(f"pointer on spire {i + 1}", sx, sy + POINTER_FORWARD, sheet.spire_z + POINTER_BELOW_SKIN, (sx, sy, 6.5))
    move("pointer on Z pad", pad[0], pad[1] + POINTER_FORWARD, pad_z + POINTER_BELOW_SKIN, (*pad, 6.5))
    # travel: skin TRAVEL_ABOVE_TIPS above the tips, worst point anywhere over the sheet
    tz = TIP_Z + TRAVEL_ABOVE_TIPS
    top = sheet.H.max()
    row("travel (anywhere)", dict(skin=tz - top, skin_any_turn=tz - top, board=tz + BOARD_ABOVE_SKIN - top,
                                  pointer=tz - POINTER_BELOW_SKIN - top))
    vert = {k: w for k, w in worst.items() if not k.startswith("side")}
    side = {k[5:]: w for k, w in worst.items() if k.startswith("side")}
    print("  smallest vertical: " + ", ".join(f"{k} {v:.1f} ({n})" for k, (v, n) in vert.items()))
    print("  smallest sideways: " + ", ".join(f"{k} {v:.1f} ({n})" for k, (v, n) in side.items()))
    return min(v for v, _ in vert.values()), min(v for v, _ in side.values())


if __name__ == "__main__":
    stems = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(p.stem for p in SHEETS_DIR.glob("*.stl"))
    print(f"skin pressed {PRESS_DEPTH} mm into each indenter; 'skin*' = skin square turned any way")
    results = {s: report(Sheet(s)) for s in stems}
    print("\nSummary: smallest room on each sheet. A part only hits something where BOTH the vertical")
    print("room and the sideways gap are 0 or less; either one positive means it passes.")
    for s, (v, h) in results.items():
        print(f"  {s:<12} vertical {v:5.1f} mm   sideways {h:5.1f} mm")

    if True:  # off-center sweep
        offs = {s: offset_report(Sheet(s)) for s in stems}
        print(f"\nOff-center presses: largest skin-center offset that is safe in EVERY direction for EVERY")
        print(f"indenter on the sheet, keeping {OFFSET_MARGIN:.0f} mm sideways room ('stays on skin' = how far")
        print("the press can move before the indenter's top reaches 1 mm from the skin's edge):")
        for s, v in offs.items():
            print(f"  {s:<12} {v:4.1f} mm")
