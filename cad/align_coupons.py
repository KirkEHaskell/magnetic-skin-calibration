"""XY alignment test sheets: which pointer (on the skin holder) and which target (on the
indenter sheet) are easiest to line up by eye, and which print cleanly. Kept small and
thin so each prints in well under an hour.

Pointer sheet (head side), every item ends at the same height so the tips share layers:
  - Back row: printed cones, included angle 30 / 45 / 60 / 75 / 90 degrees.
    Look at the tips under a phone macro or magnifier: pick the sharpest one that isn't
    stringy or broken.
  - Front row: posts with a blind hole for an inserted point, hole 0.6 to 1.6 mm.
    0.5 mm pencil lead: glue into the smallest hole it enters. Brass escutcheon pins
    (#20 = 0.9 mm, #18 = 1.2 mm, #16 = 1.6 mm shank): pick the hole that grips the pin
    firmly when pushed in. Never steel: it disturbs the skin's magnetometers.
Target sheet (sheet side), labels below each item:
  - Back row: plain through holes 0.8 / 1.0 / 1.5 / 2.0 mm, small chamfer at the top.
  - Middle row: conical recesses, included angle 60 / 90 / 120 with a 0.8 mm hole at the
    bottom, and 90 with no hole ("90N"). A cone drops into these when centered; with the
    pointer on the load cell side they also allow automatic centering.
  - Front row: crosshair "X", crosshair with a 1 mm center hole "XH", bullseye "O"
    (rings and a center hole), raised 60 degree point "PT" (point to point, for comparison).
Test: hold or jog a pointer over each target and judge which looks centered most clearly
from the front and from the side.

Run:  python align_coupons.py   -> out/pointer_coupon.{step,stl}, out/target_coupon.{step,stl}
"""
from math import radians, tan
from pathlib import Path

import cadquery as cq

LABEL_SIZE = 3.0
LABEL_DEPTH = 0.4

# Pointer sheet
P_PLATE_T = 1.6
CONE_ANGLES = [30, 45, 60, 75, 90]
CONE_H = 5.0             # cones stand straight on the plate
CONE_PITCH = 11.0
INSERT_HOLES = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
INSERT_POST_D = 4.5
INSERT_POST_H = CONE_H   # same top height as the cones
INSERT_DEPTH = 4.5
INSERT_PITCH = 8.0
CONE_ROW_Y, INSERT_ROW_Y = 7.0, -9.0
CONE_LABEL_Y, INSERT_LABEL_Y = 0.0, -4.0
P_W = 60.0
P_Y_LO, P_Y_HI = -13.0, 14.0

# Target sheet
T_PLATE_T = 3.2
T_PITCH_X, T_PITCH_Y = 12.0, 12.0
T_COLS = [(c - 1.5) * T_PITCH_X for c in range(4)]
T_ROWS = [T_PITCH_Y, 0.0, -T_PITCH_Y]
LABEL_DY = -6.0          # label center below each item (clears the bullseye's outer ring)
HOLES = [0.8, 1.0, 1.5, 2.0]
HOLE_CHAMFER = 0.3
RECESS_D = 3.2
RECESSES = [(60, True), (90, True), (120, True), (90, False)]
RECESS_HOLE = 0.8
LINE_W, LINE_DEPTH, CROSS_L = 0.5, 0.4, 6.0
RINGS_R = [1.2, 2.4, 3.6]
CENTER_HOLE = 1.0
POINT_ANGLE, POINT_H = 60, 3.0


def _label(text, x, y, top):
    return (
        cq.Workplane("XY", origin=(x, y, top - LABEL_DEPTH))
        .text(text, LABEL_SIZE, LABEL_DEPTH, halign="center", valign="center")
    )


def _cone(r_bottom, r_top, h, x, y, z):
    return cq.Workplane("XY").add(
        cq.Solid.makeCone(r_bottom, r_top, h, cq.Vector(x, y, z)))


def make_pointer_coupon() -> cq.Workplane:
    body = (cq.Workplane("XY").center(0, (P_Y_LO + P_Y_HI) / 2)
            .box(P_W, P_Y_HI - P_Y_LO, P_PLATE_T, centered=(True, True, False)))
    top = P_PLATE_T

    # Back row: cones.
    for i, a in enumerate(CONE_ANGLES):
        x = (i - (len(CONE_ANGLES) - 1) / 2) * CONE_PITCH
        r = CONE_H * tan(radians(a / 2))
        body = body.union(_cone(r, 0.0, CONE_H, x, CONE_ROW_Y, top))
        body = body.cut(_label(str(a), x, CONE_LABEL_Y, top))

    # Front row: posts with a blind hole from the top.
    for i, d in enumerate(INSERT_HOLES):
        x = (i - (len(INSERT_HOLES) - 1) / 2) * INSERT_PITCH
        post = cq.Workplane("XY", origin=(x, INSERT_ROW_Y, top)).circle(INSERT_POST_D / 2).extrude(INSERT_POST_H)
        hole = (cq.Workplane("XY", origin=(x, INSERT_ROW_Y, top + INSERT_POST_H - INSERT_DEPTH))
                .circle(d / 2).extrude(INSERT_DEPTH))
        body = body.union(post).cut(hole)
        body = body.cut(_label(f"{d:.1f}", x, INSERT_LABEL_Y, top))
    return body


def make_target_coupon() -> cq.Workplane:
    y_lo = T_ROWS[-1] + LABEL_DY - LABEL_SIZE / 2 - 2.0
    y_hi = T_ROWS[0] + max(RINGS_R) + 2.5
    w = 3 * T_PITCH_X + 2 * 6.0
    body = (cq.Workplane("XY").center(0, (y_lo + y_hi) / 2)
            .box(w, y_hi - y_lo, T_PLATE_T, centered=(True, True, False)))
    top = T_PLATE_T
    through = lambda d, x, y: cq.Workplane("XY", origin=(x, y, 0)).circle(d / 2).extrude(top)

    # Back row: plain holes with a small top chamfer.
    y = T_ROWS[0]
    for x, d in zip(T_COLS, HOLES):
        r = d / 2
        body = body.cut(through(d, x, y)).cut(_cone(r, r + HOLE_CHAMFER, HOLE_CHAMFER, x, y, top - HOLE_CHAMFER))
        body = body.cut(_label(f"{d:.1f}", x, y + LABEL_DY, top))

    # Middle row: conical recesses.
    y = T_ROWS[1]
    for x, (a, has_hole) in zip(T_COLS, RECESSES):
        depth = (RECESS_D / 2) / tan(radians(a / 2))
        body = body.cut(_cone(0.0, RECESS_D / 2, depth, x, y, top - depth))
        if has_hole:
            body = body.cut(through(RECESS_HOLE, x, y))
        body = body.cut(_label(f"{a}" if has_hole else f"{a}N", x, y + LABEL_DY, top))

    # Front row: crosshair, crosshair + hole, bullseye, raised point.
    y = T_ROWS[2]
    xs = T_COLS
    for x, with_hole in ((xs[0], False), (xs[1], True)):
        cross = (cq.Workplane("XY", origin=(x, y, top - LINE_DEPTH)).rect(CROSS_L, LINE_W).extrude(LINE_DEPTH)
                 .union(cq.Workplane("XY", origin=(x, y, top - LINE_DEPTH)).rect(LINE_W, CROSS_L).extrude(LINE_DEPTH)))
        body = body.cut(cross)
        if with_hole:
            body = body.cut(through(CENTER_HOLE, x, y))
        body = body.cut(_label("XH" if with_hole else "X", x, y + LABEL_DY, top))
    for r in RINGS_R:
        ring = (cq.Workplane("XY", origin=(xs[2], y, top - LINE_DEPTH))
                .circle(r + LINE_W / 2).circle(r - LINE_W / 2).extrude(LINE_DEPTH))
        body = body.cut(ring)
    body = body.cut(through(CENTER_HOLE, xs[2], y)).cut(_label("O", xs[2], y + LABEL_DY, top))
    r = POINT_H * tan(radians(POINT_ANGLE / 2))
    body = body.union(_cone(r, 0.0, POINT_H, xs[3], y, top)).cut(_label("PT", xs[3], y + LABEL_DY, top))
    return body


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    built = {"pointer_coupon": make_pointer_coupon(), "target_coupon": make_target_coupon()}
    for name, part in built.items():
        cq.exporters.export(part, str(out / f"{name}.step"))
        cq.exporters.export(part, str(out / f"{name}.stl"))
        bb = part.val().BoundingBox()
        print(f"{name}: {bb.xlen:.0f} x {bb.ylen:.0f} x {bb.zlen:.1f} mm, valid solid: {part.val().isValid()}")
    print(f"pointer tips: Z {P_PLATE_T:.1f} to {P_PLATE_T + CONE_H:.1f} mm")

    try:
        from ocp_vscode import show
        show(built["pointer_coupon"], built["target_coupon"].translate((0, -50, 0)))
    except Exception as e:
        print("viewer skipped:", e)
