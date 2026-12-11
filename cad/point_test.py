"""Point test: eight 7 mm tall points with different geometries on one small plate.
Engraved numbers, back row left to right then front row:
  1 cone 30 deg   2 cone 45 deg   3 cone 60 deg   4 cone 75 deg
  5 square pyramid 60 deg   6 cone 60 deg with 0.5 mm round tip
  7 pencil (2 mm rod, 60 deg tip)   8 needle on post (4 mm post, 30 deg tip)

Run:  python point_test.py   -> out/point_test.step, out/point_test.stl
"""
from math import radians, sin, tan
from pathlib import Path

import cadquery as cq

H = 7.0          # every point, measured from the plate top
PLATE_T = 1.2
PITCH = 13.0
ROWS_Y = (7.0, -9.0)
LABEL_SIZE, LABEL_DEPTH = 3.0, 0.4
LABEL_DY = -6.0


def cone(angle, h=H, z=0.0):
    r = h * tan(radians(angle / 2))
    return cq.Workplane("XY").add(cq.Solid.makeCone(r, 0.0, h, cq.Vector(0, 0, z)))


def pyramid(angle):
    a = 2 * H * tan(radians(angle / 2))
    return cq.Workplane("XY").rect(a, a).workplane(offset=H).rect(0.02, 0.02).loft()


def round_tip(angle, rho):
    half = radians(angle / 2)
    apex = H - rho + rho / sin(half)            # virtual apex so the ball top lands at H
    center = apex - rho / sin(half)
    cut_z = center + rho * sin(half)             # where the cone meets the ball
    body = cone(angle, h=apex).cut(cq.Workplane("XY", origin=(0, 0, cut_z)).rect(50, 50).extrude(50))
    return body.union(cq.Workplane("XY").sphere(rho).translate((0, 0, center)))


def pencil(d=2.0, angle=60):
    tip_h = (d / 2) / tan(radians(angle / 2))
    rod = cq.Workplane("XY").circle(d / 2).extrude(H - tip_h)
    return rod.union(cone(angle, h=tip_h, z=H - tip_h))


def needle(post_d=4.0, post_h=3.0, angle=30):
    post = cq.Workplane("XY").circle(post_d / 2).extrude(post_h)
    return post.union(cone(angle, h=H - post_h, z=post_h))


POINTS = [cone(30), cone(45), cone(60), cone(75),
          pyramid(60), round_tip(60, 0.5), pencil(), needle()]


def make_plate() -> cq.Workplane:
    w = 3 * PITCH + 16.0
    y_lo, y_hi = ROWS_Y[1] + LABEL_DY - 3.5, ROWS_Y[0] + 7.0
    body = (cq.Workplane("XY").center(0, (y_lo + y_hi) / 2)
            .box(w, y_hi - y_lo, PLATE_T, centered=(True, True, False)))
    for i, p in enumerate(POINTS):
        x = (i % 4 - 1.5) * PITCH
        y = ROWS_Y[i // 4]
        body = body.union(p.translate((x, y, PLATE_T)))
        body = body.cut(cq.Workplane("XY", origin=(x, y + LABEL_DY, PLATE_T - LABEL_DEPTH))
                        .text(str(i + 1), LABEL_SIZE, LABEL_DEPTH, halign="center", valign="center"))
    return body


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    plate = make_plate()
    cq.exporters.export(plate, str(out / "point_test.step"))
    cq.exporters.export(plate, str(out / "point_test.stl"))
    bb = plate.val().BoundingBox()
    print(f"point_test: {bb.xlen:.0f} x {bb.ylen:.0f} x {bb.zlen:.1f} mm, valid solid: {plate.val().isValid()}")

    try:
        from ocp_vscode import show
        show(plate)
    except Exception as e:
        print("viewer skipped:", e)
