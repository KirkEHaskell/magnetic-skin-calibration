"""Belt-synced dual Z for the Ender-3: the stock Z motor drives both lead screws.

How it works:
  - The stock left lead screw keeps its motor and coupler at the bottom.
  - A second lead screw is added behind the right upright, with its nut on a printed
    bracket bolted to the right end of the X gantry.
  - Both screws get a top bearing block on the back of the top bar, and a GT2 pulley just
    under it. A closed GT2 belt loop links the two pulleys, so the right screw turns exactly
    with the left one. The gantry can't tilt, because both ends are driven, and the two
    sides can't drift apart, because there is only one motor.

Before fitting:
  - The stock power supply sits exactly where the right screw goes (behind the right
    upright). Move it off the frame. The rig gets its own controller box anyway.
  - Remove the extruder motor (the rig doesn't extrude). It would hit the belt near the top.

Fitting order: bolt on the blocks, fit the right screw and the bracket, level the gantry
by turning the right screw by hand, then put the belt on and slide the right top block
outward to tension it. The slots let the right nut follow, so the screw stays vertical.

All coordinates are the Ender STEP's (see ender3.py): +Y up, +Z toward the front,
uprights at Z 0-20, the top bar's back face at Z = 0.

Print the blocks and bracket in PETG (PLA creeps under constant belt tension), 4 walls,
40% infill. The STLs in out/ are already in print orientation.

Run:  python dual_z.py            -> writes the STLs and out/dual_z_parts.step
      python dual_z.py --ender    -> also loads the Ender, checks for collisions and
                                     Z travel, writes out/dual_z_on_ender.step (~1 min)
"""
import sys
from math import cos, radians, sin
from pathlib import Path

import cadquery as cq

# ---- Ender-3 geometry (from the STEP, see ender3.py) --------------------------
LEFT_ROD_X, ROD_Z = -145.0, -21.0     # stock lead screw axis
ROD_Y = (94.0, 464.0)                 # stock lead screw ends (370 mm)
BAR_Y = (440.0, 460.0)                # top 2020 bar; its back slot is at Y 450
SLOT_Y = 450.0
RIGHT_WHEEL_BOLTS = [(175.0, 154.0), (175.0, 225.0)]   # right fixed rollers, M5
NUT_TOP_Y = 235.0                     # top of the stock left nut; the right one matches

# ---- Purchased parts -----------------------------------------------------------
BELT_LOOP = 610.0      # closed GT2 6 mm loop length. Change it to a loop you can buy
PULLEY_TEETH = 20      # GT2 20T, 8 mm bore
GT2_PITCH = 2.0
BRG_D, BRG_d, BRG_B = 22.0, 8.0, 7.0          # 608ZZ
COLLAR_D, COLLAR_T = 18.0, 9.0                # 8 mm shaft collar
NUT_FLANGE_D, NUT_FLANGE_T = 22.0, 3.5        # standard T8 brass flange nut
NUT_BODY_D, NUT_LEN = 10.2, 15.0
NUT_HOLE_PCD = 16.0

# ---- Design parameters ---------------------------------------------------------
# Equal pulleys: loop = 2 x center distance + one pitch circumference.
CENTER_DIST = (BELT_LOOP - PULLEY_TEETH * GT2_PITCH) / 2
RIGHT_ROD_X = LEFT_ROD_X + CENTER_DIST
TENSION_SLOT = 4.0     # total slide in X on the right block and the right nut (+-2 mm)

SHELF_Y, SHELF_T = 425.0, 8.0         # bearing shelf under the top bar
LIP_T, LIP_HOLE_D = 1.0, 16.0         # lip under the bearing touches the outer race only
BEARING_CLEAR = 0.2                   # printed press-fit allowance on the 22 mm pocket
FLANGE_T = 6.0
SHELF_R = 17.0                        # shelf half-width / rounded-end radius
RIB_T = 3.0
M5_CLEAR, M3_CLEAR = 5.3, 3.4

PLATE_Z = (-10.0, -4.0)               # right gantry back plate, behind the upright
PLATE_X = (122.0, 190.0)              # starts past the right eccentric's nut (X <= 120)
PLATE_Y0 = 145.0
TAB_T = 6.0
SPACER_L = 5.0 - PLATE_Z[1]           # back plate to the wheel's inner race (wheel at Z 5-15)
SHIM_T = 2.0

PULLEY_PD = PULLEY_TEETH * GT2_PITCH / 3.141592653589793
PULLEY_TOP = SHELF_Y + LIP_T - SHIM_T               # hub top, under the shim
BELT_Y = (PULLEY_TOP - 15.0, PULLEY_TOP - 9.0)      # 6 mm belt on the toothed section

assert 120.0 <= RIGHT_ROD_X <= 160.0, "right screw must stay behind the right upright"


# ---- Small helpers (world coordinates) -----------------------------------------
def box(x0, x1, y0, y1, z0, z1) -> cq.Workplane:
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl_y(x, z, d, y0, y1) -> cq.Workplane:
    """Vertical cylinder (along Y)."""
    return cq.Workplane(obj=cq.Solid.makeCylinder(d / 2, y1 - y0, cq.Vector(x, y0, z), cq.Vector(0, 1, 0)))


def slot_y(x, z, d, length, y0, y1) -> cq.Workplane:
    """Vertical slot through a horizontal plate, long in X. length = extra travel."""
    return cq.Workplane("XZ", origin=(0, y1, 0)).center(x, z).slot2D(d + length, d).extrude(y1 - y0)


def slot_z(x, y, d, length, z0, z1) -> cq.Workplane:
    """Front-to-back slot through a vertical plate, long in X."""
    return cq.Workplane("XY", origin=(0, 0, z0)).center(x, y).slot2D(d + length, d).extrude(z1 - z0)


def rib(x0, pts) -> cq.Workplane:
    """Triangular gusset in the Y-Z plane, RIB_T thick, starting at x0."""
    return cq.Workplane("YZ", origin=(x0, 0, 0)).polyline(pts).close().extrude(RIB_T)


# ---- Printed parts -------------------------------------------------------------
def make_top_block(rod_x, slot_len) -> cq.Workplane:
    """Bearing block on the back of the top bar. The bolts sit inboard of the screw."""
    s = 1 if rod_x > 0 else -1                    # +1 right side, -1 left side
    holes = [rod_x - s * 20.0, rod_x - s * 38.0]
    x_in, x_out = rod_x - s * 46.0, rod_x + s * SHELF_R
    shelf_top = SHELF_Y + SHELF_T

    b = box(min(x_in, x_out), max(x_in, x_out), SHELF_Y, BAR_Y[1], -FLANGE_T, 0)
    b = b.union(box(rod_x - SHELF_R, rod_x + SHELF_R, SHELF_Y, shelf_top, ROD_Z, -FLANGE_T))
    b = b.union(cyl_y(rod_x, ROD_Z, 2 * SHELF_R, SHELF_Y, shelf_top))
    for dx in (-SHELF_R + 1.0, SHELF_R - 1.0 - RIB_T):        # gussets above the shelf
        b = b.union(rib(rod_x + dx, [(shelf_top, -FLANGE_T), (BAR_Y[1] - 4, -FLANGE_T),
                                     (shelf_top, ROD_Z - SHELF_R + 4)]))
    # Bearing pocket from the top, lip underneath, rod clearance through the lip.
    b = b.cut(cyl_y(rod_x, ROD_Z, BRG_D + BEARING_CLEAR, SHELF_Y + LIP_T, shelf_top + 1))
    b = b.cut(cyl_y(rod_x, ROD_Z, LIP_HOLE_D, SHELF_Y - 1, SHELF_Y + LIP_T + 0.01))
    # Room for the collar above the bearing (the gussets stop short of it).
    b = b.cut(cyl_y(rod_x, ROD_Z, COLLAR_D + 2.0, shelf_top, BAR_Y[1] + 1))
    for hx in holes:
        b = b.cut(slot_z(hx, SLOT_Y, M5_CLEAR, slot_len, -FLANGE_T - 1, 1))
    return b


def make_nut_bracket() -> cq.Workplane:
    """Back plate on the right end of the gantry, carrying the second lead-screw nut.
    It bolts through the two fixed right rollers (longer M5 bolts) like the stock
    left side does, and holds the nut under a horizontal tab at the stock nut height."""
    x, z = RIGHT_ROD_X, ROD_Z
    tab_y = (NUT_TOP_Y, NUT_TOP_Y + TAB_T)
    b = box(PLATE_X[0], PLATE_X[1], PLATE_Y0, tab_y[1], *PLATE_Z)
    b = b.union(box(x - SHELF_R, x + SHELF_R, *tab_y, z, PLATE_Z[0]))
    b = b.union(cyl_y(x, z, 2 * SHELF_R, *tab_y))
    for dx in (-SHELF_R, SHELF_R - RIB_T):                    # gussets under the tab
        b = b.union(rib(x + dx, [(tab_y[0], PLATE_Z[0]), (tab_y[0], z - SHELF_R + 4),
                                 (tab_y[0] - 30, PLATE_Z[0])]))
    b = b.cut(slot_y(x, z, NUT_BODY_D + 0.4, TENSION_SLOT, tab_y[0] - 1, tab_y[1] + 1))
    for a in (45, 135, 225, 315):
        hx = x + NUT_HOLE_PCD / 2 * cos(radians(a))
        hz = z + NUT_HOLE_PCD / 2 * sin(radians(a))
        b = b.cut(slot_y(hx, hz, M3_CLEAR, TENSION_SLOT, tab_y[0] - 1, tab_y[1] + 1))
    for bx, by in RIGHT_WHEEL_BOLTS:
        b = b.cut(cq.Workplane(obj=cq.Solid.makeCylinder(
            M5_CLEAR / 2, 20, cq.Vector(bx, by, PLATE_Z[0] - 5), cq.Vector(0, 0, 1))))
    return b


def make_spacer() -> cq.Workplane:
    """Between the back plate and the roller's inner race (2 needed)."""
    return cq.Workplane("XY").circle(4.0).circle(M5_CLEAR / 2).extrude(SPACER_L)


def make_shim() -> cq.Workplane:
    """Touches only the bearing's inner race: one above (under the collar), one below
    (above the pulley) on each screw (4 needed)."""
    return cq.Workplane("XY").circle(5.75).circle(4.15).extrude(SHIM_T)


# ---- Purchased parts, for the fit check ------------------------------------------
def make_hardware():
    hw = {}
    shelf_top = SHELF_Y + SHELF_T
    for side, x in (("left", LEFT_ROD_X), ("right", RIGHT_ROD_X)):
        hw[f"608 bearing {side}"] = cyl_y(x, ROD_Z, BRG_D, SHELF_Y + LIP_T, SHELF_Y + LIP_T + BRG_B).cut(
            cyl_y(x, ROD_Z, BRG_d, 0, 1000))
        hw[f"shim top {side}"] = cyl_y(x, ROD_Z, 11.5, shelf_top, shelf_top + SHIM_T).cut(cyl_y(x, ROD_Z, 8.3, 0, 1000))
        hw[f"collar {side}"] = cyl_y(x, ROD_Z, COLLAR_D, shelf_top + SHIM_T, shelf_top + SHIM_T + COLLAR_T).cut(
            cyl_y(x, ROD_Z, BRG_d, 0, 1000))
        hw[f"shim bottom {side}"] = cyl_y(x, ROD_Z, 11.5, PULLEY_TOP, SHELF_Y + LIP_T).cut(cyl_y(x, ROD_Z, 8.3, 0, 1000))
        p = cyl_y(x, ROD_Z, 13.0, PULLEY_TOP - 8, PULLEY_TOP)                     # hub
        p = p.union(cyl_y(x, ROD_Z, 16.0, BELT_Y[1], BELT_Y[1] + 1))                # flanges
        p = p.union(cyl_y(x, ROD_Z, PULLEY_PD - 0.5, BELT_Y[0], BELT_Y[1]))
        p = p.union(cyl_y(x, ROD_Z, 16.0, BELT_Y[0] - 1, BELT_Y[0]))
        hw[f"GT2 pulley {side}"] = p.cut(cyl_y(x, ROD_Z, BRG_d, 0, 1000))
    mid = (LEFT_ROD_X + RIGHT_ROD_X) / 2
    r_out, r_in = PULLEY_PD / 2 + 1.1, PULLEY_PD / 2 - 0.3
    belt = cq.Workplane("XZ", origin=(0, BELT_Y[1], 0)).center(mid, ROD_Z)
    hw["GT2 belt loop"] = belt.slot2D(CENTER_DIST + 2 * r_out, 2 * r_out).extrude(BELT_Y[1] - BELT_Y[0]).cut(
        cq.Workplane("XZ", origin=(0, BELT_Y[1] + 1, 0)).center(mid, ROD_Z)
        .slot2D(CENTER_DIST + 2 * r_in, 2 * r_in).extrude(BELT_Y[1] - BELT_Y[0] + 2))
    hw["T8 lead screw right"] = cyl_y(RIGHT_ROD_X, ROD_Z, 8.0, *ROD_Y)
    nut = cyl_y(RIGHT_ROD_X, ROD_Z, NUT_FLANGE_D, NUT_TOP_Y - NUT_FLANGE_T, NUT_TOP_Y)
    nut = nut.union(cyl_y(RIGHT_ROD_X, ROD_Z, NUT_BODY_D, NUT_TOP_Y - NUT_LEN, NUT_TOP_Y))
    hw["T8 nut right"] = nut.cut(cyl_y(RIGHT_ROD_X, ROD_Z, 8.0, 0, 1000))
    return hw


def make_printed():
    return {
        "top block left": make_top_block(LEFT_ROD_X, TENSION_SLOT / 2),
        "top block right": make_top_block(RIGHT_ROD_X, TENSION_SLOT),
        "nut bracket right": make_nut_bracket(),
    }


def print_pose(wp: cq.Workplane, down: str) -> cq.Workplane:
    """Rotate a part from Ender coordinates onto the print bed. down = which face
    goes on the bed: '-y' (bottom face down) or '+y' (top face down)."""
    wp = wp.rotate((0, 0, 0), (1, 0, 0), 90 if down == "-y" else -90)
    bb = wp.val().BoundingBox()
    return wp.translate((-bb.center.x, -bb.center.y, -bb.zmin))


BOM = f"""Buy:
  1x T8 lead screw, 8 mm lead (Tr8x8), {ROD_Y[1] - ROD_Y[0]:.0f} mm, with brass flange nut
     (match your stock screw's length; measure it)
  2x GT2 20T pulley, 8 mm bore, 6 mm belt
  1x GT2 6 mm closed belt loop, {BELT_LOOP:.0f} mm  (sets the screw spacing: {CENTER_DIST:.1f} mm)
  2x 608ZZ bearing      2x 8 mm shaft collar
  4x M5x10 + 4x M5 drop-in T-nuts for 2020 (top blocks)
  2x M5x45 + nylocs (replace the right fixed-roller M5x30s; through the bracket)
  4x M3x10 + nuts (T8 nut)
Print (PETG): top block left, top block right, nut bracket right, 2x spacer, 4x shim"""


def ender_check(printed, hardware):
    """Load the Ender, report collisions with the new parts and how far Z can still travel."""
    import ender3

    print("loading Ender-3 STEP ...")
    parts = ender3.load_parts(skip=("ASM Power Supply", "ASM Extruder"))
    new = {**printed, **hardware}
    # Bounding boxes once, up front (recomputing them between booleans can stall OCCT).
    # The stock screw is skipped: everything is built around its axis, and booleans on
    # its modeled thread take minutes.
    boxes = [(path, e, e.BoundingBox()) for path, e in parts if path[-1] != "Z threaded rod"]
    hits = []
    for name, wp in new.items():
        s = wp.val()
        sb = s.BoundingBox()
        for path, e, eb in boxes:
            if sb.xmax < eb.xmin or eb.xmax < sb.xmin or sb.ymax < eb.ymin or eb.ymax < sb.ymin \
                    or sb.zmax < eb.zmin or eb.zmax < sb.zmin:
                continue
            v = s.intersect(e).Volume()
            if v > 0.5:
                hits.append((name, " / ".join(path[1:]), v))
    print("collisions (> 0.5 mm^3):" if hits else "collisions: none")
    for h in hits:
        print(f"  {h[0]}  x  {h[1]}: {h[2]:.1f} mm^3")

    # Z travel: the gantry (plus the right bracket and nut) moving up vs the new fixed parts.
    moving = [eb for p, _, eb in boxes if "ASM X-Axis" in p]
    moving += [new[k].val().BoundingBox() for k in ("nut bracket right", "T8 nut right")]
    fixed = [new[k].val().BoundingBox() for k in new
             if k not in ("nut bracket right", "T8 nut right", "T8 lead screw right")]
    up = min(f.ymin - m.ymax for m in moving for f in fixed
             if m.xmax > f.xmin and f.xmax > m.xmin and m.zmax > f.zmin and f.zmax > m.zmin and f.ymin >= m.ymax)
    nozzle = min(eb.ymin for p, _, eb in boxes if p[-1] == "nozzle")
    bed = max(eb.ymax for p, _, eb in boxes if p[-1] == "Hot bed")
    print(f"gantry can rise {up:.0f} mm more before touching the belt or blocks "
          f"(nozzle-to-bed {nozzle - bed:.0f} mm now, up to {nozzle - bed + up:.0f} mm)")

    asm = ender3.to_assembly(parts)
    for name, wp in printed.items():
        asm.add(wp, name=name, color=cq.Color(0.95, 0.55, 0.1, 1))
    for name, wp in hardware.items():
        asm.add(wp, name=name, color=cq.Color(0.2, 0.35, 0.8, 1))
    return asm


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    printed = make_printed()
    hardware = make_hardware()

    for name, wp in printed.items():
        assert wp.val().isValid(), name
    cq.exporters.export(print_pose(printed["top block left"], "-y"), str(out / "dual_z_top_block_left.stl"))
    cq.exporters.export(print_pose(printed["top block right"], "-y"), str(out / "dual_z_top_block_right.stl"))
    cq.exporters.export(print_pose(printed["nut bracket right"], "+y"), str(out / "dual_z_nut_bracket.stl"))
    cq.exporters.export(make_spacer(), str(out / "dual_z_spacer.stl"))
    cq.exporters.export(make_shim(), str(out / "dual_z_shim.stl"))

    parts = cq.Assembly(name="dual_z")
    for name, wp in printed.items():
        parts.add(wp, name=name, color=cq.Color(0.95, 0.55, 0.1, 1))
    for name, wp in hardware.items():
        parts.add(wp, name=name, color=cq.Color(0.2, 0.35, 0.8, 1))
    parts.export(str(out / "dual_z_parts.step"))

    print(f"screw spacing {CENTER_DIST:.1f} mm -> right screw at X {RIGHT_ROD_X:.1f}, Z {ROD_Z:.0f}")
    print(BOM)

    show_me = parts
    if "--ender" in sys.argv:
        show_me = ender_check(printed, hardware)
        show_me.export(str(out / "dual_z_on_ender.step"))

    try:
        from ocp_vscode import show
        show(show_me)
    except Exception as e:
        print("viewer skipped:", e)
