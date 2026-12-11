"""Single-magnet test patch for the Adafruit MLX90393 breakout.

A small TPU block with the v1 skin's magnet geometry: a 2 x 1 mm magnet sealed 1.0 mm below
the top of 5 mm of TPU. Set it flat on the breakout's chip and slide it to find the peak,
exactly like the aluminum-sheet test. The crosshair on top marks the magnet's center.

At rest the magnet's bottom is 3.0 mm above the chip top. From the bench (6.3 mT at 3.12 mm
with these magnets) expect roughly 6.5-7 mT at rest, rising as you press. A very different
reading means the magnet sits at the wrong height or is flipped (sign).

Run:  python test_patch.py   -> writes out/test_patch.step and out/test_patch.stl
"""
from math import ceil
from pathlib import Path

import cadquery as cq

import tpu_skin as ts

SIZE = 12.0                      # patch footprint (square)
SKIN = ts.SKIN_ABOVE_CHIP        # 5 mm, same as the v1 skin above the chips
MARK_W, MARK_D = 0.6, 0.3        # crosshair groove width and depth

top_z = SKIN
pocket_bottom = SKIN - ts.MAG_DEPTH - ts.MAG_T
pocket_top = ceil((pocket_bottom + ts.MAG_T + ts.POCKET_T_CLEAR) / ts.LAYER_H - 1e-9) * ts.LAYER_H


def make_patch() -> cq.Workplane:
    patch = cq.Workplane("XY").box(SIZE, SIZE, SKIN, centered=(True, True, False))
    patch = patch.cut(
        cq.Workplane("XY").circle((ts.MAG_D + ts.POCKET_D_CLEAR) / 2)
        .extrude(pocket_top - pocket_bottom).translate((0, 0, pocket_bottom))
    )
    for w, l in [(SIZE, MARK_W), (MARK_W, SIZE)]:
        patch = patch.cut(
            cq.Workplane("XY").box(w, l, MARK_D, centered=(True, True, False))
            .translate((0, 0, top_z - MARK_D))
        )
    return patch


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    patch = make_patch()
    cq.exporters.export(patch, str(out / "test_patch.step"))
    cq.exporters.export(patch, str(out / "test_patch.stl"))
    print(f"patch {SIZE:.0f} x {SIZE:.0f} x {SKIN:.1f} mm, pocket {ts.MAG_D + ts.POCKET_D_CLEAR:.1f} mm "
          f"Z {pocket_bottom:.1f} to {pocket_top:.1f}; pause before the layer ending at "
          f"Z = {pocket_top + ts.LAYER_H:.1f} mm")
    print(f"valid solid: {patch.val().isValid()}")

    try:
        from ocp_vscode import show
        show(patch)
    except Exception as e:
        print("viewer skipped:", e)
