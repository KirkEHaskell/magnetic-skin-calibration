"""Overnight skin aging rig: one NEMA 17 turns a cam that lifts a weighted lever off the skin and
lowers it back on, once per turn (one press per turn).

    weight in the cup
           v
  pivot o==================[cup]       lever (side view, pivot left, tip right)
             ^cam           |tip
                         [ skin ]       on a dummy board (carrier) on the base

Why a weighted lever and not a lead screw: while the tip rests on the skin the cam is not touching
the lever, so the force is exactly the weight (cup contents + a fixed share of the lever). It can't
over-press, and it stays the same as the skin softens or takes a set. A lead screw pushes a fixed
distance, so its force would drift as the skin ages, and too far crushes it.

The cam lowers the tip slowly near the contact height (the slow zone, R_C +- S on the cam, about
+-1.2 mm at the tip), so the tip doesn't slam down. Adjust the skin height with the shims so that,
with the tip resting on the skin, there is a small gap (about 1 mm) between the cam's lowest point
and the lever.

Parts (cad/out/aging_rig/):
  base.stl       plate, motor face plate (NEMA 17, M3 x 8-10 screws), pivot posts (M3 x 25-30 bolt
                 as the hinge), a rim that holds the carrier
  lever.stl      lever with the weight cup over the tip; print cup up (lever bottom on the bed,
                 it is the surface the cam slides on: a smear of grease helps)
  cam.stl        on the 5 mm D shaft; M3 set screw hole (self-tapping) toward the flat
  tip_d10.stl    10 mm flat tip: ages the middle of the skin (a local worn spot)
  tip_d17.stl    17 mm flat tip: ages the whole skin (covers all 5 magnets)
  carrier.stl    dummy board: the same chip and part bumps as the eSkin board, so the skin sits
                 as on the real board; M2 x 6 screws through the skin's corner holes; the notch
                 marks the connector side
  shim_0.5.stl, shim_1.0.stl   under the carrier, to set the height (nominal: one 1.0 mm shim)
  assembly.stl / assembly.png  everything in place, for looking at only

Run: python aging_rig.py
"""
import math
from pathlib import Path

import cadquery as cq
import numpy as np

import reskin_board as rb
import tpu_skin as ts

# ---- layout (mm). Base top is z = 0; the lever runs along +X; the motor sits behind (-Y) -------
X_PIV, X_CAM, X_TIP = 0.0, 40.0, 96.0  # pivot, cam, tip (the tip is 2.4x farther out than the cam)
Y_L = 10.0                  # lever center line
Z_SH = 22.5                 # motor shaft height (motor body 1.35 mm above the base)
LEVER_W, LEVER_H = 10.0, 10.0

# ---- cam (radii are the lever's height above the shaft, i.e. the cam's support function) -------
R_C = 10.0                  # where the lever sits on the cam with the tip resting on the skin
S = 0.5                     # slow zone R_C +- S
R_LO = R_C - 1.0            # cam's lowest: 1 mm under the lever at rest (2.4 mm of room at the tip)
LIFT = 1.25                 # cam lift above R_C: the tip lifts 1.25 * 2.4 = 3 mm off the skin
CAM_T = 8.0
CAM_Y0 = 6.0                # cam from y = 6 to 14 (a NEMA 17 shaft reaches y ~ 19)
BORE_D, BORE_FLAT = 5.2, 2.05  # 5 mm D shaft, flat 2.0 mm from the axis
# One turn, in degrees: (end angle, radius at the end); cosine easing between points.
CAM_SEQ = [(0, R_LO), (110, R_C + LIFT), (140, R_C + LIFT), (200, R_C + S),
           (310, R_C - S), (350, R_LO), (360, R_LO)]

# ---- heights -------------------------------------------------------------------------------------
Z_LB = Z_SH + R_C           # lever bottom at rest
Z_PIV = Z_LB + LEVER_H / 2  # hinge axis
TIP_L = 8.0                 # tip length below the lever
SKIN_SQUISH = 0.4           # how far the skin compresses under the weight (rig: ~0.4 mm at 300 g)
SHIM_NOM = 1.0
Z_BT = Z_LB - TIP_L - (ts.H - SKIN_SQUISH)  # dummy board top
CARRIER = 24.0
CARRIER_H = Z_BT - SHIM_NOM
RIM_CLR, RIM_W, RIM_H = 0.3, 3.0, 3.0

# ---- base, motor plate, cup ---------------------------------------------------------------------
BASE_T = 5.0
BASE_X, BASE_Y = (-14.0, 130.0), (-56.0, 40.0)
PLATE_X, PLATE_T, PLATE_TOP = (14.0, 66.0), 5.0, 42.0
NEMA = 42.3
NEMA_HOLES, NEMA_BOSS, M3 = 31.0, 22.6, 3.4
RIB = 4.4
POST_T = 6.0
HINGE_D = 3.3
CUP_ID, CUP_WALL, CUP_DEPTH, CUP_FLOOR = 52.0, 2.0, 45.0, 3.0
PEG_D, PEG_HOLE = 6.0, 6.2


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl_y(x, z, d, y0, y1):
    """Cylinder along Y."""
    return cq.Workplane("XZ").center(x, z).circle(d / 2).extrude(-(y1 - y0)).translate((0, y0, 0))


def make_base():
    b = box(*BASE_X, *BASE_Y, -BASE_T, 0)
    # motor face plate, motor behind it (-Y)
    plate = box(*PLATE_X, -PLATE_T, 0, 0, PLATE_TOP)
    plate = plate.cut(cyl_y(X_CAM, Z_SH, NEMA_BOSS, -PLATE_T - 1, 1))
    for dx in (-1, 1):
        for dz in (-1, 1):
            plate = plate.cut(cyl_y(X_CAM + dx * NEMA_HOLES / 2, Z_SH + dz * NEMA_HOLES / 2, M3,
                                    -PLATE_T - 1, 1))
    b = b.union(plate)
    for x0 in (PLATE_X[0], PLATE_X[1] - RIB):  # ribs behind the plate, outside the motor body
        rib = (cq.Workplane("YZ").polyline([(-PLATE_T, 0), (-PLATE_T, PLATE_TOP - 4), (-34, 0)])
               .close().extrude(RIB).translate((x0, 0, 0)))
        b = b.union(rib)
    # hinge posts
    gap = LEVER_W / 2 + 0.4
    for y0, y1 in ((Y_L - gap - POST_T, Y_L - gap), (Y_L + gap, Y_L + gap + POST_T)):
        b = b.union(box(X_PIV - 6, X_PIV + 6, y0, y1, 0, Z_PIV + 6))
    b = b.cut(cyl_y(X_PIV, Z_PIV, HINGE_D, Y_L - 20, Y_L + 20))
    # rim around the carrier
    inner = CARRIER + 2 * RIM_CLR
    outer = inner + 2 * RIM_W
    rim = (cq.Workplane("XY").rect(outer, outer).rect(inner, inner).extrude(RIM_H)
           .translate((X_TIP, Y_L, 0)))
    return b.union(rim)


def make_lever():
    lv = box(X_PIV, X_TIP + 8, Y_L - LEVER_W / 2, Y_L + LEVER_W / 2, Z_LB, Z_LB + LEVER_H)
    lv = lv.union(cyl_y(X_PIV, Z_PIV, LEVER_H, Y_L - LEVER_W / 2, Y_L + LEVER_W / 2))
    lv = lv.cut(cyl_y(X_PIV, Z_PIV, M3, Y_L - 10, Y_L + 10))
    top = Z_LB + LEVER_H
    od = CUP_ID + 2 * CUP_WALL
    cup = (cq.Workplane("XY").circle(od / 2).extrude(CUP_FLOOR + CUP_DEPTH)
           .cut(cq.Workplane("XY").circle(CUP_ID / 2).extrude(CUP_DEPTH).translate((0, 0, CUP_FLOOR)))
           .translate((X_TIP, Y_L, top)))
    lv = lv.union(cup)
    return lv.cut(cq.Workplane("XY").circle(PEG_HOLE / 2).extrude(LEVER_H + 2)
                  .translate((X_TIP, Y_L, Z_LB - 1)))


def cam_sequence(s_deg):
    """Lever height above the shaft after the cam has turned s_deg (cosine easing)."""
    s = s_deg % 360
    for (a0, r0), (a1, r1) in zip(CAM_SEQ, CAM_SEQ[1:]):
        if a0 <= s <= a1:
            u = 0 if a1 == a0 else (s - a0) / (a1 - a0)
            return r0 + (r1 - r0) * (1 - math.cos(math.pi * u)) / 2
    raise ValueError(s)


def cam_points(n=720):
    """Cam outline for a flat follower (the lever's underside) from its support function h.
    Turning counterclockwise (seen from the arrow face), the follower straight above the shaft
    sees h(90 - s) = cam_sequence(s)."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    h = np.array([cam_sequence(90 - math.degrees(p)) for p in phi])
    dh = (np.roll(h, -1) - np.roll(h, 1)) / (2 * (phi[1] - phi[0]))
    d2h = (np.roll(h, -1) - 2 * h + np.roll(h, 1)) / (phi[1] - phi[0]) ** 2
    assert (h + d2h).min() > 0, "cam is not convex"
    x = h * np.cos(phi) - dh * np.sin(phi)
    y = h * np.sin(phi) + dh * np.cos(phi)
    return list(zip(x, y)), (h + d2h).min()


def make_cam():
    pts, _ = cam_points()
    cam = cq.Workplane("XY").polyline(pts).close().extrude(CAM_T)
    bore = (cq.Workplane("XY").circle(BORE_D / 2).extrude(CAM_T + 2).translate((0, 0, -1))
            .cut(box(-5, 5, BORE_FLAT, 5, -2, CAM_T + 2)))
    cam = cam.cut(bore)
    # set screw (M3, self-tapping): from the rim straight to the flat
    cam = cam.cut(cq.Workplane("XZ").circle(1.25).extrude(-(R_LO + 3)).translate((0, 0, CAM_T / 2)))
    # arrow on the top face: the way to turn (counterclockwise seen from this face)
    r = 6.0
    arrow = (cq.Workplane("XY").polyline([(-1.6, r), (1.2, r + 1.4), (1.2, r - 1.4)]).close()
             .extrude(0.4).translate((0, 0, CAM_T)))
    return cam.union(arrow)  # arrow at the top, pointing -x: counterclockwise


def make_tip(d):
    t = cq.Workplane("XY").circle(d / 2).extrude(TIP_L).edges("<Z").fillet(0.8)
    return t.union(cq.Workplane("XY").circle(PEG_D / 2).extrude(LEVER_H - 0.5).translate((0, 0, TIP_L)))


def under_skin(x, y):
    return abs(x) < rb.SQ / 2 - 0.3 and abs(y) < rb.SQ / 2 - 0.3


def make_carrier():
    c = box(-CARRIER / 2, CARRIER / 2, -CARRIER / 2, CARRIER / 2, 0, CARRIER_H)
    for name, (x, y) in rb.CHIPS.items():
        c = c.union(rb.part_box(rb.CHIP_SIZE, (x, y)).translate((0, 0, CARRIER_H)))
    for name, (x, y, ay) in rb.PASSIVES.items():
        if under_skin(x, y):
            c = c.union(rb.part_box(rb.PASSIVE_SIZE, (x, y), ay).translate((0, 0, CARRIER_H)))
    for x, y in rb.HOLES:  # M2 pilot holes
        c = c.cut(cq.Workplane("XY").circle(0.85).extrude(8).translate((x, y, CARRIER_H - 8)))
    # notch on the connector side (-Y)
    notch = (cq.Workplane("XZ").polyline([(-2, CARRIER_H + 1), (2, CARRIER_H + 1), (0, CARRIER_H - 2)])
             .close().extrude(-3).translate((0, -CARRIER / 2 - 1, 0)))
    return c.cut(notch)


def make_shim(t):
    return box(-CARRIER / 2, CARRIER / 2, -CARRIER / 2, CARRIER / 2, 0, t)


if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "aging_rig"
    out.mkdir(parents=True, exist_ok=True)
    parts = {
        "base": make_base(),
        "lever": make_lever(),
        "cam": make_cam(),
        "tip_d10": make_tip(10.0),
        "tip_d17": make_tip(17.0),
        "carrier": make_carrier(),
        "shim_0.5": make_shim(0.5),
        "shim_1.0": make_shim(1.0),
    }
    for name, p in parts.items():
        cq.exporters.export(p, str(out / f"{name}.stl"))
        cq.exporters.export(p, str(out / f"{name}.step"))
        bb = p.val().BoundingBox()
        print(f"{name:<9} {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:5.1f} mm  valid {p.val().isValid()}")

    # everything in place (tip resting on the skin), for looking at
    cam_w = parts["cam"].rotate((0, 0, 0), (1, 0, 0), 90).translate((X_CAM, CAM_Y0 + CAM_T, Z_SH))
    motor = box(X_CAM - NEMA / 2, X_CAM + NEMA / 2, -PLATE_T - 40, -PLATE_T, Z_SH - NEMA / 2, Z_SH + NEMA / 2)
    shaft = cyl_y(X_CAM, Z_SH, 5.0, -PLATE_T, 19)
    asm = [parts["base"], parts["lever"], cam_w, motor, shaft,
           parts["shim_1.0"].translate((X_TIP, Y_L, 0)),
           parts["carrier"].translate((X_TIP, Y_L, SHIM_NOM)),
           ts.make_skin().translate((X_TIP, Y_L, Z_BT)),
           parts["tip_d10"].translate((X_TIP, Y_L, Z_LB - TIP_L))]
    cq.exporters.export(cq.Workplane("XY").newObject([cq.Compound.makeCompound(
        [o for w in asm for o in w.vals()])]), str(out / "assembly.stl"))

    # numbers for setting the force
    lever = parts["lever"].val()
    cg = cq.Shape.centerOfMass(lever)
    vol = lever.Volume() / 1000
    share = (cg.x - X_PIV) / (X_TIP - X_PIV)
    _, convex = cam_points()
    print(f"\nlever + cup: {vol:.1f} cm^3 of plastic (~{vol * 1.24:.0f} g if solid PLA); its center of mass is "
          f"{share:.2f} of the way to the tip")
    print(f"force on the skin = cup contents + {share:.2f} x (weight of lever + cup + tip)")
    print(f"tip lifts {LIFT * (X_TIP - X_PIV) / (X_CAM - X_PIV):.1f} mm; slow zone +-"
          f"{S * (X_TIP - X_PIV) / (X_CAM - X_PIV):.1f} mm at the tip; cam min radius of curvature check "
          f"{convex:.1f} (> 0 ok)")
    print(f"dummy board top at z {Z_BT:.2f} (carrier {CARRIER_H:.2f} mm + {SHIM_NOM} mm shim)")
