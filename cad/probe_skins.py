"""Single-magnet PROBE skins: skin I's structure (tiles top, 3.2 mm woodpile, 1-line magnet cups)
with NINE cup sites instead of five. Every probe skin is the SAME print; only the one cup that gets
a magnet at the pause differs. 9 copies -> one magnet in each site = a "basis" for any layout.

Why: with one magnet over 5 chips each press gives 15 numbers and the magnet has only ~5 unknowns
(x, y, z, two tilts), so the magnet's motion can be solved per press. Fields from several magnets
add exactly, so the 9 single-site skins can be summed to predict any multi-magnet layout on this
structure (test: print a 5-magnet "I9" copy too and check the sum).

Sites (skin frame, origin = center of the 20 x 20 square, +y = far, +x = rgt, as the board):
  C  center (over U1)       R/L  x = +-7 (over U3/U5)       F/N  y = +7.1 / -6.9 (over U2/U4)
  FR/FL/NR/NL  diagonals at (+-3.5, 0.1 +-3.5): as far out as the corner flange walls allow
               (wall inner corner at (5.1, 5.1), cup radius 1.75, 0.45 mm gap)
UPDATE Dec 3: one STL per site (probe5_C/R/L/F/N): only the magnet's cup has a pocket, the other
4 cups print solid TPU (no dummies needed). Solid TPU is not as rigid as a magnet, but the puck is
much stiffer than the lattice around it either way; the hollow-pocket problem below is what matters.
Empty cups: an empty pocket is a hollow puck, softer than one with a rigid magnet in it, so the
probe would not squish like I. Fill every non-magnet pocket with a NON-magnetic dummy of the same
size (e.g. 1 mm slices of 12 AWG solid copper wire, 2.05 mm), glued like a magnet. probe5 is
exactly skin I's geometry (same tiles, same volume) plus the corner chamfer.

Orientation mark: 1 mm chamfer on the outer corner at +x +y (the FR corner). Mount every probe
skin with the chamfer at the same board corner (rgt/far) unless a run is a deliberate rotation.

PRINT UPSIDE DOWN (STL pre-flipped) with I's settings. Pause after the 2.0 mm layer (put the
pause on the 2.2 mm layer in PrusaSlicer), glue + ONE magnet in the assigned cup, same pole up
as I, resume. Mark each skin with its site name.

Run:  python cad/probe_skins.py  -> cad/out/probe_skins/probe5 and probe9 .stl/.step/_sites.png (print probe5 first)
"""
import math
from pathlib import Path

import cadquery as cq

import reskin_board as rb
import soft_skins as ss
import tpu_skin as ts

PITCH = 3.2            # skin I (= G's lattice)
TOP_T = 0.2            # one layer
CUP_WALL = 0.45        # one line
TILE = 1.15
GRID = PITCH / 2
CUP_GAP = 0.45
DIAG = 3.5             # diagonal site offset from the center chip
CHAMFER = 1.0          # orientation mark at the +x +y outer corner

ss.SKIN_T = TOP_T
H = ss.H
Y_C = rb.CHIPS["U1"][1]

SITES9 = {
    "C": rb.CHIPS["U1"], "R": rb.CHIPS["U3"], "L": rb.CHIPS["U5"],
    "F": rb.CHIPS["U2"], "N": rb.CHIPS["U4"],
    "FR": (DIAG, Y_C + DIAG), "FL": (-DIAG, Y_C + DIAG),
    "NR": (DIAG, Y_C - DIAG), "NL": (-DIAG, Y_C - DIAG),
}
SITES5 = {k: SITES9[k] for k in ("C", "R", "L", "F", "N")}   # exactly skin I's cups
SITES = SITES5
CUP_R = ss.POCKET_D / 2 + CUP_WALL


def check_sites():
    """Closest cup-to-cup gap and closest cup-to-corner-wall gap (mm)."""
    half, fs, w = rb.SQ / 2, ts.FLANGE_SIZE, ss.WALL_T
    a = half - fs
    rects = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for x0, x1, y0, y1 in [(a - w, a, a - w, half), (a - w, half, a - w, a)]:
                rects.append((*sorted((sx * x0, sx * x1)), *sorted((sy * y0, sy * y1))))

    def dist(p, r):
        return math.hypot(max(r[0] - p[0], 0, p[0] - r[1]), max(r[2] - p[1], 0, p[1] - r[3]))

    names = list(SITES)
    worst_cup = min(math.dist(SITES[i], SITES[j]) - 2 * CUP_R
                    for k, i in enumerate(names) for j in names[k + 1:])
    worst_wall = min(dist(p, r) for p in SITES.values() for r in rects) - CUP_R
    return worst_cup, worst_wall


def tiles():
    half = rb.SQ / 2
    n = int(half / GRID) + 2
    pts = {0: [], 1: [], 2: []}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * GRID, Y_C + j * GRID
            if abs(x) > half + TILE / 2 or abs(y) > half + TILE / 2:
                continue
            near_cup = any(((max(abs(x - cx) - TILE / 2, 0)) ** 2 + (max(abs(y - cy) - TILE / 2, 0)) ** 2)
                           < (CUP_R + CUP_GAP) ** 2 for cx, cy in SITES.values())
            if near_cup:
                continue
            k = 0 if j % 2 == 0 else (1 if i % 2 == 0 else 2)
            pts[k].append((x, y))
    z_top = H - TOP_T
    body = (cq.Workplane("XY").workplane(offset=z_top).pushPoints(sum(pts.values(), []))
            .rect(TILE, TILE).extrude(TOP_T))
    post = 0.9
    for k in (1, 2):
        depth = k * ss.ROD_H + ss.ROD_H / 2
        body = body.union(cq.Workplane("XY").workplane(offset=z_top - depth).pushPoints(pts[k])
                          .rect(post, post).extrude(depth))
    return body, {k: len(v) for k, v in pts.items()}


def make_probe(pocket_sites=None):
    """pocket_sites: which cups get a magnet pocket (None = all). The others print SOLID."""
    half, fs = rb.SQ / 2, ts.FLANGE_SIZE
    lattice, n_layers = ss.woodpile(PITCH)
    t, info = tiles()
    skin = t.union(lattice)
    cup_z0 = H - ss.MAG_DEPTH - ss.POCKET_H - ss.CUP_ROOF
    for x, y in SITES.values():
        skin = skin.union(cq.Workplane("XY").circle(CUP_R).extrude(H - cup_z0).translate((x, y, cup_z0)))
    for sx in (-1, 1):  # corner walls + flanges, as thin_top_skins.py
        for sy in (-1, 1):
            a, b = sorted((sx * (half - fs), sx * half))
            c, d = sorted((sy * (half - fs), sy * half))
            wx = (a - ss.WALL_T, a) if sx > 0 else (b, b + ss.WALL_T)
            wy = (c - ss.WALL_T, c) if sy > 0 else (d, d + ss.WALL_T)
            skin = skin.union(ss.box(*wx, min(c, wy[0]), max(d, wy[1]), 0, H))
            skin = skin.union(ss.box(min(a, wx[0]), max(b, wx[1]), *wy, 0, H))
            skin = skin.union(ss.box(a, b, c, d, 0, ts.FLANGE_T))
            skin = skin.cut(ss.box(a, b, c, d, ts.FLANGE_T, H + 1))
    skin = skin.intersect(ss.box(-half, half, -half, half, 0, H))
    for x, y in rb.HOLES:
        skin = skin.cut(cq.Workplane("XY").circle(rb.HOLE_D / 2).extrude(H).translate((x, y, 0)))
    for xy in rb.CHIPS.values():
        skin = skin.cut(ts.recess(rb.CHIP_SIZE, xy))
    for x, y, along_y in rb.PASSIVES.values():
        if abs(x) < half + 1 and abs(y) < half + 1:
            skin = skin.cut(ts.recess(rb.PASSIVE_SIZE, (x, y), along_y, depth=0.7))
    z1 = H - ss.MAG_DEPTH
    for x, y in [SITES[k] for k in (pocket_sites or SITES)]:
        skin = skin.cut(cq.Workplane("XY").circle(ss.POCKET_D / 2).extrude(ss.POCKET_H)
                        .translate((x, y, z1 - ss.POCKET_H)))
    # orientation mark: chamfer the outer vertical corner at +x +y
    tri = (cq.Workplane("XY").polyline([(half + 0.1, half - CHAMFER), (half + 0.1, half + 0.1),
                                        (half - CHAMFER, half + 0.1)]).close().extrude(H + 1))
    skin = skin.cut(tri)
    parts = sorted(skin.clean().solids().vals(), key=lambda s: s.Volume())
    dropped = [round(s.Volume(), 2) for s in parts[:-1]]
    if dropped:
        print(f"  dropped {len(dropped)} loose piece(s), mm^3: {dropped}")
    return cq.Workplane("XY").add(parts[-1]), n_layers, info


def sites_png(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    half, fs = rb.SQ / 2, ts.FLANGE_SIZE
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.add_patch(Rectangle((-half, -half), rb.SQ, rb.SQ, fc="none", ec="k"))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Rectangle((min(sx * half, sx * (half - fs)), min(sy * half, sy * (half - fs))),
                                   fs, fs, fc="#ddd", ec="#999"))
    for x, y in rb.HOLES:
        ax.add_patch(Circle((x, y), rb.HOLE_D / 2, fc="w", ec="k"))
    for name, (x, y) in rb.CHIPS.items():
        ax.add_patch(Rectangle((x - 1.5, y - 1.5), 3, 3, fc="#cfe3c0", ec="#5a8a3a"))
    for name, (x, y) in SITES.items():
        ax.add_patch(Circle((x, y), CUP_R, fc="none", ec="#3b78b5", lw=1.5))
        ax.add_patch(Circle((x, y), 1.0, fc="#b33", ec="none", alpha=0.35))
        ax.text(x, y, name, ha="center", va="center", fontsize=9, weight="bold")
    ax.plot([half - CHAMFER, half], [half, half - CHAMFER], "r-", lw=3)
    ax.text(half - 0.2, half + 0.6, "chamfer = FR corner", ha="right", fontsize=8, color="r")
    ax.text(0, -half - 1.2, "near (-y)", ha="center", fontsize=8)
    ax.text(0, half + 0.6, "far (+y)", ha="center", fontsize=8)
    ax.set_xlim(-half - 1.5, half + 1.5)
    ax.set_ylim(-half - 2, half + 1.8)
    ax.set_aspect("equal")
    ax.set_title(f"{path.stem.replace('_sites', '')}: cup sites (blue), chips (green), top view")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build(tag, sites, out, pocket_sites=None):
    global SITES
    SITES = sites
    print(f"=== {tag}")
    cup, wall = check_sites()
    print(f"clearance: closest cup-to-cup gap {cup:.2f} mm, closest cup-to-corner-wall gap {wall:.2f} mm")
    for name, (x, y) in SITES.items():
        dists = sorted(math.dist((x, y), c) for c in rb.CHIPS.values())
        print(f"  site {name:2s} at ({x:+5.2f}, {y:+5.2f})  nearest chips {', '.join(f'{d:.1f}' for d in dists[:3])} mm")
    skin, n, info = make_probe(pocket_sites)
    v = skin.val()
    cq.exporters.export(skin, str(out / f"{tag}.step"))
    flipped = skin.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, 0, H))
    cq.exporters.export(flipped, str(out / f"{tag}.stl"), tolerance=0.01, angularTolerance=0.1)
    bb = flipped.val().BoundingBox()
    print(f"{tag}: {n} rod layers, valid {v.isValid()}, {len(skin.solids().vals())} solid(s), "
          f"volume {v.Volume():.0f} mm^3, box {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.2f}, tiles {info}")
    sites_png(out / f"{tag}_sites.png")
    try:
        ss.layer_png(skin, tag, out / f"{tag}_layers.png", heights=(0.1, 0.4, 0.8))
    except Exception as ex:
        print("  (no layer picture:", ex, ")")
    print(f"pause after the {ss.MAG_DEPTH + ss.POCKET_H:.1f} mm layer, same as I")


if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "probe_skins"
    out.mkdir(parents=True, exist_ok=True)
    # print these first: I's structure, ONE pocket each (the magnet's), the other 4 cups solid
    for site in SITES5:
        build(f"probe5_{site}", SITES5, out, pocket_sites=[site])
    build("probe9", SITES9, out)   # later: adds 4 diagonal sites
