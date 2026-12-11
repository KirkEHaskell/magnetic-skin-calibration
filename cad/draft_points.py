"""Draft angle points: 7 mm diameter circles extruded 7 mm up with different draft angles
(per side, from vertical), each ending in a flat top. Engraved label = draft angle.
Top diameter = 7 - 2 * 7 * tan(angle); the angle must stay under 26.57 deg or the top
closes to a point before 7 mm.

Run:  python draft_points.py   -> out/draft_points.step, out/draft_points.stl
"""
from math import radians, tan
from pathlib import Path

import cadquery as cq

BASE_D = 7.0
H = 7.0
ANGLES = [22, 22.5, 23, 23.5, 24, 24.5, 25]   # degrees per side, one row left to right
PLATE_T = 1.2
PITCH = 11.0
ROWS_Y = (0.0,)
LABEL_SIZE, LABEL_DEPTH = 3.0, 0.4
LABEL_DY = -6.0


def top_d(angle):
    return BASE_D - 2 * H * tan(radians(angle))


def make_plate() -> cq.Workplane:
    w = (len(ANGLES) - 1) * PITCH + BASE_D + 6.0
    y_lo, y_hi = ROWS_Y[-1] + LABEL_DY - 3.5, ROWS_Y[0] + BASE_D / 2 + 3.0
    body = (cq.Workplane("XY").center(0, (y_lo + y_hi) / 2)
            .box(w, y_hi - y_lo, PLATE_T, centered=(True, True, False)))
    for i, a in enumerate(ANGLES):
        assert top_d(a) > 0, f"{a} deg closes before {H} mm"
        x = (i - (len(ANGLES) - 1) / 2) * PITCH
        y = ROWS_Y[0]
        point = cq.Workplane("XY", origin=(x, y, PLATE_T)).circle(BASE_D / 2).extrude(H, taper=a)
        body = body.union(point)
        body = body.cut(cq.Workplane("XY", origin=(x, y + LABEL_DY, PLATE_T - LABEL_DEPTH))
                        .text(f"{a:g}", LABEL_SIZE, LABEL_DEPTH, halign="center", valign="center"))
    return body


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    plate = make_plate()
    cq.exporters.export(plate, str(out / "draft_points.step"))
    cq.exporters.export(plate, str(out / "draft_points.stl"))
    zmax = max(v.Z for v in plate.val().Vertices())
    bb = plate.val().BoundingBox()
    print(f"draft_points: {bb.xlen:.0f} x {bb.ylen:.0f} x {zmax:.1f} mm, valid solid: {plate.val().isValid()}")
    for a in ANGLES:
        print(f"  {a:>2} deg -> flat top {top_d(a):.2f} mm across")

    try:
        from ocp_vscode import show
        show(plate)
    except Exception as e:
        print("viewer skipped:", e)
