"""v1 printed TPU skin for the ReSkin 5X board: one 2 x 1 mm disc magnet over each chip.

Layout (Z = 0 is the board top, matching reskin_board.py):
  - 20 x 20 mm, same footprint as the board's sensing square.
  - Bottom has recesses for the chips and caps, so the skin sits flat on the PCB.
  - 5 mm of TPU above the chip tops, magnet top 1 mm below the surface. Checked with the
    stronger magnet estimate (1.25 T, sensing depth 0.38 mm): a hard press peaks near 39 mT,
    under the MLX90393's ~50 mT limit, with ~0.8 mT per 0.1 mm of press. With the magnet
    1.5 mm deep it would reach ~51 mT. See the plan's "Bench check" and sim/magnet_measured.py.
  - Closed magnet pockets: print, pause at the printed height, put a dot of super glue on
    each pocket floor, drop magnets in (same pole up), resume.
  - Corners step down to a thin flange so M2 x 6 screws clamp through the board holes.
  - POCKET_D_CLEAR comes from the pocket test coupon (pocket_coupon.py); update it after
    printing that.

Run:  python tpu_skin.py   -> writes out/tpu_skin.step, out/tpu_skin.stl, out/skin_on_board.step
"""
from math import ceil
from pathlib import Path

import cadquery as cq

import reskin_board as rb

# ---- Design parameters (change these and rerun) -------------------------------
SKIN_ABOVE_CHIP = 5.0          # TPU thickness above the chip tops
MAG_D, MAG_T = 2.0, 1.0        # magnet diameter and thickness
MAG_DEPTH = 1.0                # magnet top below the skin surface
POCKET_D_CLEAR = 0.6           # 2.6 mm pocket: best fit on the MK4 coupon (Oct 2026)
POCKET_T_CLEAR = 0.2           # headroom above the magnet (keeps hot TPU off it)
FLANGE_T = 1.5                 # corner flange thickness under the screw heads
FLANGE_SIZE = 4.0              # corner flange square (from the edge inward)
RECESS_CLEAR = 0.4             # per-side clearance around chips and caps
LAYER_H = 0.2                  # slicer layer height, used for the pause height

CHIP_H = rb.CHIP_SIZE[2]
H = CHIP_H + SKIN_ABOVE_CHIP   # total skin height


def recess(size, xy, along_y=False, depth=None) -> cq.Workplane:
    sx, sy, sz = size
    if along_y:
        sx, sy = sy, sx
    depth = sz + 0.1 if depth is None else depth
    return (
        cq.Workplane("XY")
        .box(sx + 2 * RECESS_CLEAR, sy + 2 * RECESS_CLEAR, depth, centered=(True, True, False))
        .translate((xy[0], xy[1], 0))
    )


def pocket_z():
    """Bottom and top Z of each magnet pocket. The top is rounded up to a layer boundary
    so the slicer gives a clean pause point."""
    bottom = H - MAG_DEPTH - MAG_T
    top = ceil((bottom + MAG_T + POCKET_T_CLEAR) / LAYER_H - 1e-9) * LAYER_H
    return bottom, top


def make_skin() -> cq.Workplane:
    skin = cq.Workplane("XY").box(rb.SQ, rb.SQ, H, centered=(True, True, False))

    # Corner flanges: cut each corner down to FLANGE_T, then drill the screw hole.
    half = rb.SQ / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (sx * (half - FLANGE_SIZE / 2), sy * (half - FLANGE_SIZE / 2))
            skin = skin.cut(
                cq.Workplane("XY")
                .box(FLANGE_SIZE, FLANGE_SIZE, H, centered=(True, True, False))
                .translate((c[0], c[1], FLANGE_T))
            )
    for x, y in rb.HOLES:
        skin = skin.cut(
            cq.Workplane("XY").circle(rb.HOLE_D / 2).extrude(H).translate((x, y, 0))
        )

    # Bottom recesses for every part that falls under the skin.
    for xy in rb.CHIPS.values():
        skin = skin.cut(recess(rb.CHIP_SIZE, xy))
    for x, y, along_y in rb.PASSIVES.values():
        if abs(x) < half + 1 and abs(y) < half + 1:
            skin = skin.cut(recess(rb.PASSIVE_SIZE, (x, y), along_y, depth=0.7))

    # Closed magnet pockets, one centered over each chip.
    z0, z1 = pocket_z()
    for x, y in rb.CHIPS.values():
        skin = skin.cut(
            cq.Workplane("XY")
            .circle((MAG_D + POCKET_D_CLEAR) / 2)
            .extrude(z1 - z0)
            .translate((x, y, z0))
        )
    return skin


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    skin = make_skin()
    cq.exporters.export(skin, str(out / "tpu_skin.step"))
    cq.exporters.export(skin, str(out / "tpu_skin.stl"))

    asm = rb.make_assembly()
    asm.add(skin, name="tpu_skin", color=cq.Color(0.3, 0.6, 0.9, 0.6))
    asm.export(str(out / "skin_on_board.step"))

    z0, z1 = pocket_z()
    print(f"skin height {H:.2f} mm, magnet pockets Z {z0:.2f} to {z1:.2f} mm")
    print(f"pockets stay open through the layer ending at Z = {z1:.2f} mm; pause before the "
          f"layer ending at Z = {z1 + LAYER_H:.2f} mm ({LAYER_H} mm layers), insert magnets, resume")
    print(f"valid solid: {skin.val().isValid()}, volume {skin.val().Volume():.1f} mm^3")

    # Send the model to the OCP CAD Viewer in VS Code, if it is installed and open.
    try:
        from ocp_vscode import show
        show(asm)
    except Exception as e:
        print("viewer skipped:", e)
