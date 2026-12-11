"""Indenter base: the printed plate that sits on the Ender-3 V3 SE bed and holds the
swappable indenter sheets.

Stack: SE bed (print sheet removed) -> this base -> indenter sheet -> skin presses down.
  - Base to bed: notches in the back edge fit the SE's two rear alignment pins, the same way
    the stock print sheet locates. Binder clips on the left and right edges hold it down.
    The base is as wide as the bed so the clips grab both.
  - Sheet to base: one countersunk M3 brass screw at the center threads into a brass
    heat-set insert in the base. Its cone head centers the sheet and clamps it down.
    Four edge pins (tapered tips) drop into four chamfered radial slots in the sheet's
    underside, which stops it turning; any 90-degree rotation fits.
  - Height reference: a flat-topped post at the front left. Touch it at the start of a
    session to check the base hasn't moved in Z. XY comes from the notches.

Coordinates: X right, Y toward the back of the printer, Z up; origin at the base's center,
bottom face at Z = 0. The sheet center is the base center.

PIN_SPACING, PIN_D and PIN_INSET are measured on the SE (Nov 2026).

Print: PLA, bottom face down, 3+ perimeters (6 near the insert is automatic: the insert
hole is small), 20% infill. Fits the MK4 (250 x 210) and CORE One (250 x 220).
Insert: M3 heat-set insert, standard length (~5.7 mm); press in with a soldering iron
until flush with the top. Screw: M3 countersunk (flat head) brass or nylon, length =
sheet thickness at the center + ~5 mm.

Run:  python indenter_base.py   -> writes out/indenter_base.step and out/indenter_base.stl
"""
from pathlib import Path

import cadquery as cq

# Base plate
BASE_W = 235.0       # X, = SE bed width, so binder clips grab base and bed together
BASE_D = 200.0       # Y, under the Prusas' 210 mm bed depth
BASE_T = 6.0         # must exceed the insert length
BOTTOM_CHAMFER = 0.6 # hides elephant foot so the base sits flat

# SE rear alignment pins, calipers on the user's SE (Nov 2026): bolts 0.212-0.215 in,
# 4.394-4.395 in across the outsides of both, so centers = outside - one diameter.
PIN_D = 0.215 * 25.4                    # 5.46 mm, the largest reading
PIN_SPACING = (4.3945 - 0.2135) * 25.4  # 106.2 mm center to center, X
PIN_INSET = PIN_D / 2  # pin center from the bed's back edge; the bolts sit flush with it
NOTCH_CLEAR = 0.3    # per side; the back of the notch is what locates in Y

# Sheet interface (shared with the indenter sheet CAD)
SHEET_SIZE = 140.0   # 4 x 4 indenters at 30 mm pitch plus margins
INSERT_HOLE_D = 4.0  # check the insert maker's spec (CNC Kitchen / Ruthex M3: 4.0)
EDGE_PIN_R = 55.0    # edge pin distance from the center
EDGE_PIN_XY = [(0, EDGE_PIN_R), (EDGE_PIN_R, 0), (0, -EDGE_PIN_R), (-EDGE_PIN_R, 0)]
EDGE_PIN_D = 6.0
EDGE_PIN_H = 4.0
EDGE_PIN_TIP = 1.2   # 45-degree chamfer on the pin top
OUTLINE_W, OUTLINE_DEPTH = 0.8, 0.4  # engraved sheet outline, visual guide only

# Height reference post
REF_POST_XY = (-BASE_W / 2 + 20.0, -BASE_D / 2 + 20.0)
REF_POST_D = 12.0
REF_POST_H = 8.0


def make_base() -> cq.Workplane:
    base = cq.Workplane("XY").box(BASE_W, BASE_D, BASE_T, centered=(True, True, False))
    base = base.faces("<Z").edges().chamfer(BOTTOM_CHAMFER)

    # Rear notches: U shape open to the back edge. Pushing the base back seats each pin in
    # the U's round end; the clearance is all at the sides and the open end.
    notch_w = PIN_D + 2 * NOTCH_CLEAR
    u_center = BASE_D / 2 - PIN_INSET - NOTCH_CLEAR  # Y of the round end's center
    straight = BASE_D / 2 - u_center + 1.0           # past the back edge so it cuts clean
    for x in (-PIN_SPACING / 2, PIN_SPACING / 2):
        slot = (
            cq.Workplane("XY").center(x, u_center + straight / 2).rect(notch_w, straight).extrude(BASE_T)
            .union(cq.Workplane("XY").center(x, u_center).circle(notch_w / 2).extrude(BASE_T))
        )
        base = base.cut(slot)

    # Heat-set insert hole, through (melt has somewhere to go).
    base = base.cut(cq.Workplane("XY").circle(INSERT_HOLE_D / 2).extrude(BASE_T))

    # Four edge pins with chamfered tips, one per slot. The slots run radially, so a sheet
    # printed slightly larger or smaller than the base still seats on all four.
    for x, y in EDGE_PIN_XY:
        pin = (
            cq.Workplane("XY", origin=(x, y, BASE_T))
            .circle(EDGE_PIN_D / 2)
            .extrude(EDGE_PIN_H)
            .faces(">Z").edges().chamfer(EDGE_PIN_TIP)
        )
        base = base.union(pin)

    # Height reference post.
    post = (
        cq.Workplane("XY", origin=(*REF_POST_XY, BASE_T))
        .circle(REF_POST_D / 2)
        .extrude(REF_POST_H)
    )
    base = base.union(post)

    # Engraved sheet outline and labels.
    outer = cq.Workplane("XY", origin=(0, 0, BASE_T - OUTLINE_DEPTH)).rect(SHEET_SIZE, SHEET_SIZE)
    inner = cq.Workplane("XY", origin=(0, 0, BASE_T - OUTLINE_DEPTH)).rect(
        SHEET_SIZE - 2 * OUTLINE_W, SHEET_SIZE - 2 * OUTLINE_W)
    base = base.cut(outer.extrude(OUTLINE_DEPTH).cut(inner.extrude(OUTLINE_DEPTH)))
    label_y = SHEET_SIZE / 2 + (BASE_D / 2 - SHEET_SIZE / 2) / 2
    for text, y in (("BACK", label_y), ("INDENTER BASE v1", -label_y)):
        base = base.cut(
            cq.Workplane("XY", origin=(0, y, BASE_T - OUTLINE_DEPTH))
            .text(text, 6.0, OUTLINE_DEPTH, halign="center", valign="center")
        )
    return base


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    base = make_base()
    cq.exporters.export(base, str(out / "indenter_base.step"))
    cq.exporters.export(base, str(out / "indenter_base.stl"))
    bb = base.val().BoundingBox()
    print(f"base {bb.xlen:.0f} x {bb.ylen:.0f} x {bb.zlen:.1f} mm "
          f"(plate {BASE_T:.0f} mm, pin and post on top)")
    print(f"rear notches at X = +-{PIN_SPACING / 2:.2f} mm, {PIN_D + 2 * NOTCH_CLEAR:.2f} mm wide")
    print(f"4 edge pins at {EDGE_PIN_R:.0f} mm from the center; insert hole {INSERT_HOLE_D} mm at the center")
    print(f"valid solid: {base.val().isValid()}")

    try:
        from ocp_vscode import show
        show(base)
    except Exception as e:
        print("viewer skipped:", e)
