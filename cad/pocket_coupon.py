"""Pocket test coupon: find the pocket size that holds a 2 x 1 mm magnet snugly in printed TPU.

Two rows of four pockets, diameters 2.2 / 2.4 / 2.6 / 2.8 mm from left to right
(the corner chamfer marks the 2.2 end):
  - Open row (back): pockets open at the top. After printing, push a magnet into each and
    feel which one holds it without rattling and without crushing.
  - Closed row (front): same sizes, sealed like the real skin. Pause, add magnets, resume.
    Tests the pause workflow and whether the 0.8 mm cover bridges cleanly over each size.
Pick the snug size, then set POCKET_D_CLEAR in tpu_skin.py to (that diameter - 2.0).

Run:  python pocket_coupon.py   -> writes out/pocket_coupon.step and out/pocket_coupon.stl
"""
from math import ceil
from pathlib import Path

import cadquery as cq

MAG_D, MAG_T = 2.0, 1.0
CLEARANCES = [0.2, 0.4, 0.6, 0.8]     # added to MAG_D (first print: 2.0-2.3 mm all came out too small)
POCKET_T_CLEAR = 0.1                  # same headroom as the skin
FLOOR = 1.0                           # TPU under the closed pockets
COVER = 0.8                           # TPU over the closed pockets (same as the skin)
PITCH = 6.0
LAYER_H = 0.2
CHAMFER = 2.0

# Closed pocket top snaps up to a layer boundary for a clean pause point.
CLOSED_TOP = ceil((FLOOR + MAG_T + POCKET_T_CLEAR) / LAYER_H - 1e-9) * LAYER_H
H = CLOSED_TOP + COVER
L = PITCH * (len(CLEARANCES) + 1)
W = 2 * PITCH + 4.0
X = [(i - (len(CLEARANCES) - 1) / 2) * PITCH for i in range(len(CLEARANCES))]
ROW_OPEN, ROW_CLOSED = PITCH / 2, -PITCH / 2


def make_coupon() -> cq.Workplane:
    body = cq.Workplane("XY").box(L, W, H, centered=(True, True, False))
    # Orientation mark: chamfer the vertical edge at the 2.0 mm end of the open row.
    body = body.edges("|Z").edges("<X and >Y").chamfer(CHAMFER)

    for x, c in zip(X, CLEARANCES):
        d = MAG_D + c
        # Open pocket, from the top surface down.
        open_depth = MAG_T + POCKET_T_CLEAR
        body = body.cut(
            cq.Workplane("XY").circle(d / 2).extrude(open_depth)
            .translate((x, ROW_OPEN, H - open_depth))
        )
        # Closed pocket, sealed under the cover.
        body = body.cut(
            cq.Workplane("XY").circle(d / 2).extrude(CLOSED_TOP - FLOOR)
            .translate((x, ROW_CLOSED, FLOOR))
        )
    return body


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    coupon = make_coupon()
    cq.exporters.export(coupon, str(out / "pocket_coupon.step"))
    cq.exporters.export(coupon, str(out / "pocket_coupon.stl"))
    print(f"coupon {L:.0f} x {W:.0f} x {H:.1f} mm; pocket diameters "
          + ", ".join(f"{MAG_D + c:.1f}" for c in CLEARANCES)
          + f" mm (chamfered end = {MAG_D + CLEARANCES[0]:.1f})")
    print(f"closed pockets Z {FLOOR:.1f} to {CLOSED_TOP:.1f} mm; pause before the layer ending at "
          f"Z = {CLOSED_TOP + LAYER_H:.1f} mm ({LAYER_H} mm layers)")
    print(f"valid solid: {coupon.val().isValid()}")

    try:
        from ocp_vscode import show
        show(coupon)
    except Exception as e:
        print("viewer skipped:", e)
