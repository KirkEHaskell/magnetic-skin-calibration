"""Softer TPU 95A skins for the ReSkin 5X board: same outside as tpu_skin.py, soft inside.

Why: skin B gets its softness from the slicer's 10% infill (and is mostly stiff solid shells and
perimeters). These skins put the softness in the model instead, so it doesn't depend on slicer
infill settings and every print is the same:
  - a solid 0.6 mm contact layer (printed first, on the bed: the flat side the indenters touch),
  - a solid "cup" around each magnet,
  - everything else is an offset WOODPILE: layers of thin rods, alternately along X and Y, and
    every second X (and Y) layer shifted half a pitch. Each rod rests on the rods two layers
    down only every pitch, and the rods above push on it halfway between, so the rods BEND
    instead of being squashed end-on. That is much softer than solid TPU, and the pitch sets how
    soft (stiffness ~ 1 / ((pitch - rod width)^3 pitch^2)).
Three designs, only the pitch differs (one experiment: does softer help?):
  soft_p25  pitch 2.5 mm   roughly 3x softer than skin B (estimate)
  soft_p28  pitch 2.8 mm   roughly 6x softer
  soft_p32  pitch 3.2 mm   roughly 13x softer
(pitch 2.2 would be about skin B's stiffness)
The estimates are rough (simple beam model, solid 95A taken as 26 MPa, skin B's ~460 g/mm from
the Nov 27 VARIETY 3 presses); the rig measures the real stiffness (force vs depth) on every press.

Same as skin B, so collect.py and the clearance checks don't change: 20 x 20 mm, 6 mm tall
(5 mm above the chips), corner flanges and M2 holes, chip and cap recesses, magnets in the same
places. Magnet 0.8 mm below the contact surface: that is where skin B's magnets really are when
printed upside down (they drop onto the bed-side face of the 1.2 mm pocket).

PRINT UPSIDE DOWN (the STLs here are already flipped: contact surface on the bed). The pocket
is open from 0.8 to 2.0 mm print height, same as skin B: pause after the 2.0 mm layer (in
PrusaSlicer put the pause on the 2.2 mm layer), glue + magnets in, same pole up as skin B, resume.

Run:  python cad/soft_skins.py  -> cad/out/soft_skins/<name>.stl (print), .step (board
orientation, Z = 0 is the board top), <name>_layers.png
"""
from pathlib import Path

import cadquery as cq

import reskin_board as rb
import tpu_skin as ts

H = ts.H                        # 6.0: board top to contact surface (same as skin B)
SKIN_T = 0.6                    # solid contact layer (3 layers of 0.2)
MAG_DEPTH = 0.8                 # magnet top below the contact surface (skin B as printed)
POCKET_D = ts.MAG_D + ts.POCKET_D_CLEAR   # 2.6 mm (fit from the pocket coupon)
POCKET_H = 1.2                  # 1 mm magnet + 0.2 headroom: open 0.8 .. 2.0 mm print height
CUP_WALL = 0.9                  # solid ring around each pocket (2 lines)
CUP_ROOF = 0.6                  # solid above the pocket (bridged, 3 layers)
ROD_W = 0.9                     # rod width (2 lines of 0.45)
ROD_H = 0.4                     # rod height (2 layers of 0.2)
WALL_T = 0.9                    # solid walls the corner flanges hang from
DESIGNS = {"soft_p25": 2.5, "soft_p28": 2.8, "soft_p32": 3.2}  # name -> rod pitch (mm)

E_TPU = 26.0                    # MPa, solid 95A (datasheet-ish; only for the estimate)
B_G_PER_MM = 460.0              # skin B, flat 8 mm indenter: ~300 g at 0.65 mm (rig included)


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def woodpile(pitch):
    """Rod layers from the bottom of the contact layer down to the board (board coords:
    layer 0 touches the contact layer). Order X, Y, X shifted, Y shifted, ... Centered so the
    pattern is mirror-symmetric about the center chip (x = 0, y = chip row)."""
    half, y_c = rb.SQ / 2, rb.CHIPS["U1"][1]
    z_top, k, out = H - SKIN_T, 0, None
    n = int(half / pitch) + 2
    while z_top > 1e-6:
        z_bot = max(0.0, z_top - ROD_H)
        shift = pitch / 2 if (k // 2) % 2 else 0.0
        along_x = k % 2 == 0
        c0 = y_c if along_x else 0.0
        centers = [c0 + shift + i * pitch for i in range(-n, n + 1)]
        centers = [c for c in centers if abs(c - c0) < half + ROD_W]
        for c in centers:
            if along_x:
                r = box(-half, half, c - ROD_W / 2, c + ROD_W / 2, z_bot, z_top)
            else:
                r = box(c - ROD_W / 2, c + ROD_W / 2, -half, half, z_bot, z_top)
            out = r if out is None else out.union(r, clean=False)
        z_top, k = z_bot, k + 1
    return out, k


def make_skin(pitch):
    half, fs = rb.SQ / 2, ts.FLANGE_SIZE
    lattice, n_layers = woodpile(pitch)
    skin = box(-half, half, -half, half, H - SKIN_T, H).union(lattice)
    cup_z0 = H - MAG_DEPTH - POCKET_H - CUP_ROOF
    for x, y in rb.CHIPS.values():
        skin = skin.union(cq.Workplane("XY").circle(POCKET_D / 2 + CUP_WALL).extrude(H - cup_z0)
                          .translate((x, y, cup_z0)))
    # corners: a solid L wall along each corner square's inner edges, full height, and the flange
    for sx in (-1, 1):
        for sy in (-1, 1):
            a, b = sorted((sx * (half - fs), sx * half))
            c, d = sorted((sy * (half - fs), sy * half))
            wx = (a - WALL_T, a) if sx > 0 else (b, b + WALL_T)   # wall on the inner x edge
            wy = (c - WALL_T, c) if sy > 0 else (d, d + WALL_T)
            skin = skin.union(box(*wx, min(c, wy[0]), max(d, wy[1]), 0, H))
            skin = skin.union(box(min(a, wx[0]), max(b, wx[1]), *wy, 0, H))
            skin = skin.union(box(a, b, c, d, 0, ts.FLANGE_T))
            skin = skin.cut(box(a, b, c, d, ts.FLANGE_T, H + 1))  # room for the screw head
    # clip to the 20 x 20 outline, then the same cuts as tpu_skin.py
    skin = skin.intersect(box(-half, half, -half, half, 0, H))
    for x, y in rb.HOLES:
        skin = skin.cut(cq.Workplane("XY").circle(rb.HOLE_D / 2).extrude(H).translate((x, y, 0)))
    for xy in rb.CHIPS.values():
        skin = skin.cut(ts.recess(rb.CHIP_SIZE, xy))
    for x, y, along_y in rb.PASSIVES.values():
        if abs(x) < half + 1 and abs(y) < half + 1:
            skin = skin.cut(ts.recess(rb.PASSIVE_SIZE, (x, y), along_y, depth=0.7))
    z1 = H - MAG_DEPTH
    for x, y in rb.CHIPS.values():
        skin = skin.cut(cq.Workplane("XY").circle(POCKET_D / 2).extrude(POCKET_H)
                        .translate((x, y, z1 - POCKET_H)))
    # The recesses cut a few rod stubs loose on the board-side layers; they would print in
    # the air (last layers, nothing under them). Keep the one main body.
    parts = sorted(skin.clean().solids().vals(), key=lambda s: s.Volume())
    dropped = [round(s.Volume(), 2) for s in parts[:-1]]
    if dropped:
        print(f"  dropped {len(dropped)} loose rod stub(s), mm^3: {dropped}")
    return cq.Workplane("XY").add(parts[-1]), n_layers


def estimate(pitch):
    """Woodpile modulus: each rod span (pitch - width) is a beam loaded in the middle,
    48 E I / L^3, one per pitch^2 of area, one rod height per layer. Relative to skin B through
    a flat 8 mm press on 5.4 mm of lattice (layer-on-board factor ~1.9)."""
    L = pitch - ROD_W
    e_eff = 48 * E_TPU * (ROD_W * ROD_H ** 3 / 12) / L ** 3 / pitch ** 2 * ROD_H
    k = e_eff * 3.1416 * 16 / (H - SKIN_T) * 1.9 * 1000 / 9.81  # g/mm
    return e_eff, k


def layer_png(skin, name, path, heights=(0.7, 1.1, 2.9)):
    """Top views of the first rod layers (print order) and a side cut through the center row."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    def wire_pts(w, n=80):
        return [(p.x, p.y) for p in (w.positionAt(i / n) for i in range(n + 1))]

    def draw(ax, wp, title):
        for f in wp.faces().vals():
            ax.add_patch(Polygon(wire_pts(f.outerWire()), closed=True, fc="#3b78b5", ec="#3b78b5", lw=0.6))
            for w in f.innerWires():
                ax.add_patch(Polygon(wire_pts(w), closed=True, fc="white", ec="#3b78b5", lw=0.6))
        ax.set_title(title, fontsize=8)
        ax.set_aspect("equal")
        ax.autoscale()

    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, zp in zip(axs[:3], heights):
        sec = skin.section(H - zp)  # print height zp
        draw(ax, sec, f"print height {zp} mm")
        for x, y in rb.CHIPS.values():
            ax.plot(x, y, "+", c="r")
    # side cut: plane y = chip row, seen from the front; print height = H - board z
    cut = skin.intersect(box(-11, 11, rb.CHIPS["U1"][1] - 0.01, rb.CHIPS["U1"][1] + 0.01, -1, H + 1))
    for f in cut.faces("<Y").vals():
        w = f.outerWire()
        pts = [(p.x, H - p.z) for p in (w.positionAt(i / 200) for i in range(201))]
        axs[3].add_patch(Polygon(pts, closed=True, fc="#3b78b5", ec="#3b78b5", lw=0.4))
        for iw in f.innerWires():
            pts = [(p.x, H - p.z) for p in (iw.positionAt(i / 80) for i in range(81))]
            axs[3].add_patch(Polygon(pts, closed=True, fc="white", ec="#3b78b5", lw=0.4))
    axs[3].set_title("side cut through the chip row (print height up, bed at 0)", fontsize=8)
    axs[3].set_aspect("equal")
    axs[3].autoscale()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "soft_skins"
    out.mkdir(parents=True, exist_ok=True)
    solid_b = ts.make_skin().val().Volume()
    print(f"skin B shape (solid) {solid_b:.0f} mm^3; skin B real stiffness ~{B_G_PER_MM:.0f} g/mm (flat 8 mm)")
    for name, p in DESIGNS.items():
        skin, n = make_skin(p)
        v = skin.val()
        nsol = len(skin.solids().vals())
        cq.exporters.export(skin, str(out / f"{name}.step"))
        flipped = skin.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, 0, H))  # contact surface down
        cq.exporters.export(flipped, str(out / f"{name}.stl"), tolerance=0.01, angularTolerance=0.1)
        bb = flipped.val().BoundingBox()
        e, k = estimate(p)
        print(f"{name}: pitch {p} mm, {n} rod layers, valid {v.isValid()}, {nsol} solid(s), "
              f"volume {v.Volume():.0f} mm^3 ({v.Volume() / solid_b:.0%} of solid), "
              f"box {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.2f}, z {bb.zmin:.2f}..{bb.zmax:.2f}; "
              f"estimate {e:.2f} MPa, ~{k:.0f} g/mm = {B_G_PER_MM / k:.1f}x softer than B")
        try:
            layer_png(skin, name, out / f"{name}_layers.png")
        except Exception as ex:
            print("  (no picture:", ex, ")")
    print(f"magnet pockets open from print height {MAG_DEPTH:.1f} to {MAG_DEPTH + POCKET_H:.1f} mm: "
          f"pause after the {MAG_DEPTH + POCKET_H:.1f} mm layer")
