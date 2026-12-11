"""Indenter sheets: 4 x 4 indenters on a 140 mm square plate that seats on indenter_base.py.

Each sheet is a list of 16 shape functions (SHEETS below). A new sheet is a new list.
Each shape function also records its family and parameters, which get written to a CSV
next to the STL, so the rig and the model labels come from the same list.

Sheet interface (matches indenter_base.py):
  - Center: countersunk hole for an M3 x 10 flat-head brass screw into the base's insert.
    The cone head centers and clamps the sheet.
  - Underside: four radial slots at 55 mm, one per base pin, chamfered at the mouth. Long
    radially, so a sheet printed slightly larger or smaller than the base still seats.
  - Top: engraved sheet name at the front, arrow pointing to the back (rotation 0 = arrow
    toward the base's BACK label).

Indenters: every tip is TIP_H above the sheet top. Each sits on a sturdy pedestal; the tip
feature itself is TIP_LEN tall, so presses deeper than ~5 mm would reach the pedestal.
Positions are numbered 1-16 row by row from the back left (arrow side), seen from above.

XY alignment posts (sheets listed in ALIGNED): two tall spires in opposite corners, back left
and front right, each ending in the 23 degree draft point that won the point test (7 mm
base, 7 mm tall, ~1 mm flat top). The skin holder carries a matching pointer whose tip sits
POINTER_RISE above the skin surface. Jog the pointer over a post (leave a ~0.5 mm gap,
check from the front and the side), M114, repeat on the other post: the midpoint is the
sheet center, the line between them gives the rotation. The post top is ALIGN_CLEAR above
the indenter tips plus POINTER_RISE, so the skin clears every tip while the pointer is on a
post. Holder rules: pointer 18 mm or more from the skin center, along X or Y (not
diagonal), so neither the skin nor the pointer touches a post during alignment or presses.

Z touch-off pad (same sheets): a flat-topped column, 8 mm across, in the back right corner,
its top ALIGN_CLEAR above the indenter tips. Center the skin over it, step down until the
load cell sees contact, fit force vs Z back to zero force: that Z is the skin surface at
the pad top (PLATE_T + PAD_TOP above the sheet bottom). Nothing else on the sheet is that
high near the pad, so only the pad touches the skin.

Coordinates: X right, Y toward the arrow, Z up; sheet bottom at Z = 0, center at the origin.

Print: PLA, bottom down, 5 perimeters, 40% infill, 0.2 mm layers with a 0.1 mm height
range modifier from Z = PLATE_T + PED_H to the top (the tips). No supports.

Run:  python indenter_sheets.py   -> out/sheets/<name>.stl, .step, .csv for every sheet
"""
from math import copysign, radians, tan
from pathlib import Path

import cadquery as cq

# Plate and grid
SHEET_SIZE = 140.0
PLATE_T = 6.0
PITCH = 30.0
GRID = [(-45.0 + PITCH * c, 45.0 - PITCH * r) for r in range(4) for c in range(4)]
BOTTOM_CHAMFER = 0.6
MAX_FOOTPRINT = PITCH - 4.0  # leave at least 4 mm between neighboring pedestals

# Indenter heights (from the sheet top)
TIP_H = 25.0
TIP_LEN = 6.0
PED_H = TIP_H - TIP_LEN
PED_D = 18.0

# Center screw: ISO 10642 M3 flat head, 90 degrees
SCREW_HOLE_D = 3.4
CSK_D = 7.0

# Base pin slots (base pins: 6 mm, 4 mm tall, 55 mm from center)
SLOT_R = 55.0
SLOT_W = 6.3     # tangential: tight, this sets rotation
SLOT_L = 10.0    # radial: loose, absorbs scale differences between printers
SLOT_DEPTH = 4.6
SLOT_CHAMFER = 0.8

LABEL_DEPTH = 0.4

# XY alignment posts
POINTER_RISE = 8.0     # pointer tip above the skin surface on the holder: must match the holder
ALIGN_CLEAR = 2.0      # skin bottom above the indenter tips while the pointer is on a post
ALIGN_TOP = TIP_H + POINTER_RISE + ALIGN_CLEAR  # post top above the sheet top
ALIGN_POINT_D, ALIGN_POINT_H, ALIGN_DRAFT = 7.0, 7.0, 23.0  # the point test winner
ALIGN_BASE_D = 12.0    # spire base; tapers up to the point's 7 mm
ALIGN_XY = [(-62.5, 62.5), (62.5, -62.5)]  # back left, front right
# Per-sheet overrides. QUICK 1: the head can't reach the back ~25 mm of the sheet (largest Y)
# on the user's SE, so the back spire and the Z pad moved 25 mm forward (Nov 2026).
BACK_REACH_LOSS = 25.0
ALIGN_XY_BY_SHEET = {
    "QUICK 1": [(-62.5, 62.5 - BACK_REACH_LOSS), (62.5, -62.5)],
    "QUICK 2": [(-62.5, -62.5), (62.5, -62.5)],  # both spires on the front corners
}

# Z touch-off pad: flat-topped column in the back right corner. Its top is ALIGN_CLEAR above
# the indenter tips, so the skin touches only the pad.
PAD_TOP = TIP_H + ALIGN_CLEAR  # above the sheet top (QUICK 1: 2 mm ABOVE the tips)
PAD_BELOW_TIPS = 2.0           # VARIETY sheets: pad top this far BELOW the tips, so no press can
                               # ever touch it; the indenters are ~35 mm away, so the skin still
                               # reaches it for the touch-off without meeting an indenter
PAD_TOP_BY_SHEET = {}          # filled below for the VARIETY sheets
PAD_D = 8.0            # flat top
PAD_BASE_D = 12.0
PAD_XY = (63.0, 63.0)
PAD_XY_BY_SHEET = {
    "QUICK 1": (63.0, 63.0 - BACK_REACH_LOSS),
    "QUICK 2": (30.0, -63.0),  # front edge, off center: the base's front pin slot is at x = 0
}


class Indenter:
    """One indenter: family and parameters for the labels, build() for the geometry.
    build() returns a solid with its base at Z = 0, tip at Z = TIP_H, centered on the origin."""

    def __init__(self, family, params, build, footprint, tip_r):
        self.family, self.params, self.build, self.footprint = family, params, build, footprint
        self.tip_r = tip_r  # radius around the center holding everything above the pedestal


def _pedestal(d=PED_D):
    return cq.Workplane("XY").circle(d / 2).extrude(PED_H)


def flat(d):
    """Flat round punch, diameter d."""
    ped_d = max(PED_D, d + 4.0)

    def build():
        tip = cq.Workplane("XY", origin=(0, 0, PED_H)).circle(d / 2).extrude(TIP_LEN)
        return _pedestal(ped_d).union(tip)

    return Indenter("flat", {"d": d}, build, ped_d, d / 2)


def edge(angle, r=0.0, rot=0.0, length=12.0, width=12.0):
    """Straight ridge (wedge) with the given included angle, ridge along X before rotating
    by rot degrees. r rounds the ridge (0 = as sharp as the printer makes it, ~0.2 mm).
    Narrow angles are TIP_LEN tall and narrower than width; wide angles are width wide and
    shorter, standing on a square column."""
    half = radians(angle / 2)
    w = min(width, 2 * TIP_LEN * tan(half))
    h = (w / 2) / tan(half)
    shoulder = PED_H + TIP_LEN - h

    def build():
        body = _pedestal()
        if shoulder > PED_H + 1e-6:
            body = body.union(
                cq.Workplane("XY", origin=(0, 0, PED_H)).rect(length, width).extrude(shoulder - PED_H))
        roof = (
            cq.Workplane("YZ", origin=(-length / 2, 0, 0))
            .polyline([(-w / 2, shoulder), (w / 2, shoulder), (0, TIP_H)]).close()
            .extrude(length)
        )
        if r > 0:
            roof = roof.edges(">Z").fillet(r)
        return body.union(roof).rotate((0, 0, 0), (0, 0, 1), rot)

    return Indenter("edge", {"angle": angle, "r": r, "rot": rot, "length": length}, build, PED_D,
                    ((length / 2) ** 2 + (width / 2) ** 2) ** 0.5)


def sphere(d):
    """Round-tipped rod: hemisphere of diameter d on a rod of the same diameter, top at TIP_H."""
    r = d / 2
    assert r <= TIP_LEN, "sphere wider than the tip length"
    ped_d = max(PED_D, d + 4.0)

    def build():
        from math import cos, sin, pi
        prof = cq.Workplane("XZ").moveTo(0, PED_H).lineTo(r, PED_H)
        if TIP_H - r > PED_H + 1e-6:
            prof = prof.lineTo(r, TIP_H - r)
        tip = (prof.threePointArc((r * cos(pi / 4), TIP_H - r + r * sin(pi / 4)), (0, TIP_H))
               .close().revolve(360, (0, 0, 0), (0, 1, 0)))
        return _pedestal(ped_d).union(tip)

    return Indenter("sphere", {"d": d}, build, ped_d, r)


def two_point(spacing, d=3.0, rot=0.0):
    """Two flat round tips of diameter d, centers spacing apart along X before rotating."""
    margin = 2.5
    ped_l, ped_w = spacing + d + 2 * margin, d + 2 * margin

    def build():
        ped = cq.Workplane("XY").rect(ped_l, ped_w).extrude(PED_H).edges("|Z").fillet(2.0)
        tips = (
            cq.Workplane("XY", origin=(0, 0, PED_H))
            .pushPoints([(-spacing / 2, 0), (spacing / 2, 0)]).circle(d / 2).extrude(TIP_LEN)
        )
        return ped.union(tips).rotate((0, 0, 0), (0, 0, 1), rot)

    return Indenter("two_point", {"spacing": spacing, "d": d, "rot": rot}, build, ped_l, (spacing + d) / 2)


# New shapes for the CORE / SIZES / SHAPES sheets (Dec 2026). No sharp edges: every contact is
# an area (flat outlines) or rounded with a radius of 2 mm or more (rod), gentle on tiled skins.
def ellipse(a, b, rot=0.0):
    """Flat elliptical punch, a x b mm (a along X before rotating by rot degrees)."""
    ped_d = max(PED_D, a + 4.0)

    def build():
        tip = cq.Workplane("XY", origin=(0, 0, PED_H)).ellipse(a / 2, b / 2).extrude(TIP_LEN)
        return _pedestal(ped_d).union(tip.rotate((0, 0, 0), (0, 0, 1), rot))

    return Indenter("ellipse", {"a": a, "b": b, "rot": rot}, build, ped_d, a / 2)


def ring(d, d_in):
    """Flat ring (annulus): outer diameter d, hole d_in."""
    ped_d = max(PED_D, d + 4.0)

    def build():
        tip = cq.Workplane("XY", origin=(0, 0, PED_H)).circle(d / 2).circle(d_in / 2).extrude(TIP_LEN)
        return _pedestal(ped_d).union(tip)

    return Indenter("ring", {"d": d, "d_in": d_in}, build, ped_d, d / 2)


def square(s, rot=0.0):
    """Flat square punch, side s, turned rot degrees."""
    ped_d = max(PED_D, s * 2 ** 0.5 + 4.0)

    def build():
        tip = cq.Workplane("XY", origin=(0, 0, PED_H)).rect(s, s).extrude(TIP_LEN)
        return _pedestal(ped_d).union(tip.rotate((0, 0, 0), (0, 0, 1), rot))

    return Indenter("square", {"s": s, "rot": rot}, build, ped_d, s / 2 ** 0.5)


def rod(d, length=12.0, rot=0.0):
    """Rounded ridge: a bar d wide with a half-round top (radius d/2), length long along X
    before turning rot degrees. A line contact like an edge, but blunt."""
    r = d / 2

    def build():
        z0 = TIP_H - r
        prof = (cq.Workplane("YZ", origin=(-length / 2, 0, 0)).moveTo(-r, PED_H).lineTo(r, PED_H)
                .lineTo(r, z0).threePointArc((0, TIP_H), (-r, z0)).close())
        bar = prof.extrude(length)
        return _pedestal().union(bar).rotate((0, 0, 0), (0, 0, 1), rot)

    return Indenter("rod", {"d": d, "length": length, "rot": rot}, build, PED_D,
                    ((length / 2) ** 2 + r ** 2) ** 0.5)


# Archived 2026-11-22, not built: the full sheets had their spires in the corners, the back one
# out of the SE's reach; QUICK 2 moved everything to the front. Files: out/sheets/archive/.
ARCHIVED_SHEETS = {
    "SIZE 1": [flat(d) for d in (2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)],
    "EDGE 1": (
        [edge(a) for a in (20, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165)]
        + [edge(90, r=rr) for rr in (0.5, 1.0, 2.0)]
        + [edge(90, rot=45), edge(60, rot=45)]
    ),
    "2-TIP 1": [two_point(s) for s in range(4, 19)] + [flat(3)],
    # Rows from the back: spheres, flats, edges (along X, along Y, diagonal), two-points.
    "BASIC 1": (
        [sphere(d) for d in (3, 5, 8, 12)]
        + [flat(d) for d in (3, 5, 8, 12)]
        + [edge(60), edge(90), edge(90, rot=90), edge(90, rot=45)]
        + [two_point(s) for s in (6, 10, 14)] + [flat(2)]
    ),
    # QUICK 2 was QUICK 1's indenters with every calibration feature at the front.
}

# Brick layout for the 12-indenter VARIETY sheets (Nov 2026): 4 rows of 3 / 4 / 3 / 2, 30 mm
# apart, rows 2 and 4 shifted half a pitch. Row 4 has no right-hand position: it would sit on
# the front-right spire. Kept ~33 mm or more from the spires and the pad so the skin can also
# press off center (cad/check_clearance.py sweeps that).
# The rows alternate, so the pointer on the skin holder (POINTER_FORWARD in front of the skin
# center, its tip 0.5 mm below the skin) lands in the gap between two indenters of the row in
# front, not on one of them. Spires and pad stay exactly where QUICK 1 has them, so
# host/collect.py calibrates every sheet the same way. Positions are numbered row by row from
# the back left.
#
# Clearances while the skin presses an indenter (tpu_skin.py, reskin_board.py):
#   - the TPU skin is 20 x 20 mm: corners 14.1 mm from its center, at the skin surface
#   - the board sits 6 mm above the skin surface; with its connector tail it reaches ~20.2 mm
#     from the skin center (depends on how it's turned, so take the worst case)
#   - a spire stands 10 mm above the tips, up to the board, ~3.5 mm in radius at that height:
#     20.2 + 3.5 = 23.7 mm needed; SPIRE_CLEAR adds margin for calibration and print error
#   - the pad top is only 2 mm above the tips, so it can only meet the skin square:
#     14.1 + 4.3 = 18.4 mm needed
POINTER_FORWARD = 17.0   # pointer tip ahead of the skin center (toward the front of the printer)
SPIRE_CLEAR = 27.0       # indenter center to spire center
PAD_CLEAR = 24.0         # indenter center to Z pad center
POINTER_CLEAR = 8.0      # pointer axis to the top part (above the pedestal) of any other indenter
                         # or to a spire / pad base, during a press. Pedestals stop PED_H up, 4+ mm
                         # below the pointer tip, so only the tops can reach it.
BRICK_PITCH = 30.0
BRICK_ROWS = [  # (y, x positions)
    (40.0, [-30.0, 0.0, 30.0]),
    (10.0, [-45.0, -15.0, 15.0, 45.0]),
    (-20.0, [-30.0, 0.0, 30.0]),
    (-50.0, [-15.0, 15.0]),
]

# Magnet pockets (VARIETY sheets, Nov 2026). There is no base: the sheet sits straight on the
# SE's steel print plate, and with nothing holding its edges it flopped and its corners lifted.
# A disc magnet dropped into each pocket pulls the sheet down onto the steel through a
# MAG_FLOOR-thick floor. The pockets are open on top so the magnets lift out (pry notch toward
# the plate edge, or pull with a steel screwdriver), e.g. to compare data with and without them.
# Magnets near the skin add a field that changes as the skin moves down during a press, so they
# stay in the corners, as far from the indenters as possible. Estimated extra change during a press
# at the worst indenter (dipole model, upper bound): 6 x 2 mm ~0.07 mT, 12 x 2 mm ~0.3 mT, vs a
# ~0.1 mT press signal at 200 g, so compare presses with and without the magnets.
# The front-right pocket is moved in along X to stay clear of the front-right spire.
MAGNET_POCKETS = [(-58.0, 58.0), (58.0, 58.0), (-58.0, -58.0), (36.0, -58.0)]  # in from the edge for 12 mm
MAG_D = 12.0             # magnet diameter (user's choice, Nov 2026: suits the bed's magnet layout)
                         # pocket depth PLATE_T - MAG_FLOOR = 4.5 mm: magnets up to 4.5 mm thick sit flush or below
MAG_CLEAR = 0.3          # added to the diameter: drops in and lifts out by hand
MAG_FLOOR = 1.5          # plastic between the magnet and the steel print plate
NOTCH_W = 2.5            # pry notch width
POCKET_CLEAR = 3.0       # pocket (incl. notch) edge to any pedestal, spire or pad base, plate edge

BRICK = [(x, y) for y, xs in BRICK_ROWS for x in xs]

S8, F8, E90, S3 = sphere(8), flat(8), edge(90), sphere(3)  # QUICK 1's four
SHEETS = {
    "QUICK 1": (  # four indenters in the middle 2 x 2 (positions 6, 7, 10, 11), fast to print
        [None] * 5 + [S8, F8] + [None] * 2 + [E90, S3] + [None] * 5
    ),
    # Sizes: spheres and flats at matching diameters 3 / 5 / 6 / 8 / 12 mm, plus a 10 mm sphere
    # and a 2 mm flat. Rows from the back (3 / 4 / 3 / 2).
    "VARIETY 1": [sphere(3), sphere(5), sphere(6),
                  sphere(8), sphere(10), sphere(12), flat(2),
                  flat(3), flat(5), flat(6),
                  flat(8), flat(12)],
    # Shapes: edge angles, edge direction and roundness, two-point spacings.
    "VARIETY 2": [edge(30), edge(45), edge(60),
                  edge(90), edge(120), edge(150), edge(90, rot=90),
                  edge(90, rot=45), edge(90, r=2.0), two_point(4),
                  two_point(7), two_point(10)],
    # QUICK 1's four indenters, 3 copies each, each in three different rows, so a model can't
    # tell them apart by where they sit on the sheet.
    "VARIETY 3": [S8, F8, E90,
                  S3, E90, S8, F8,
                  F8, S3, S8,
                  E90, S3],
    # Experiment sheets (Nov 2026), same brick layout. The skin turned out to sense force,
    # where, and coarse shape (point / line / area), but not fine shape (3 vs 8 mm spheres look
    # the same), so these test things at the skin's own scale. Every indenter has 2 copies in
    # different rows (positions k and k + 6), so --split spot can test at unseen spots.
    # ORIENT: one 90 deg edge turned 0 / 30 / 60 / 90 / 120 / 150 deg. Can the skin tell which way
    # a line runs? (A 12 mm ridge spans several magnets, so it should.)
    "ORIENT 1": [edge(90, rot=a) for a in (0, 30, 60, 90, 120, 150)] * 2,
    # SPACING: one 3 mm flat tip vs two 3 mm tips 4 / 6 / 8 / 10 / 12 mm apart (along X), the
    # classic two-point test: below which spacing do two points feel like one? The magnets are
    # 7 mm apart, so expect the answer near there. 12 mm leaves the outer tips 1.5 mm inside the
    # skin's edge, so use OFFSET_MM of 1.5 or less on this sheet if both tips must stay on it.
    "SPACING 1": [flat(3)] + [two_point(s) for s in (4, 6, 8, 10, 12)]
                 + [flat(3)] + [two_point(s) for s in (4, 6, 8, 10, 12)],
    # Second prints (Nov 28): the same indenters as ORIENT 1 / VARIETY 3, at different positions,
    # so the model trains on more physical copies of each (the limit at unseen spots is copy-to-copy
    # print differences, not the number of presses). Every indenter sits at a position different
    # from the first sheet, and its copies are in different rows. Train both sheets together.
    "ORIENT 2": [edge(90, rot=a) for a in (90, 150, 30)]
                + [edge(90, rot=a) for a in (60, 0, 120, 150)]
                + [edge(90, rot=a) for a in (90, 30, 60)]
                + [edge(90, rot=a) for a in (0, 120)],
    "VARIETY 4": [E90, S3, F8,
                  S8, F8, S3, E90,
                  S8, F8, E90,
                  S3, S8],
    # More prints of the same three experiments (Nov 28), arranged by a small search so copies sit
    # in different rows and (almost) never at a position another sheet of the family uses for
    # the same indenter. Rows from the back: 3 / 4 / 3 / 2.
    "ORIENT 3": [edge(90, rot=a) for a in (150, 60, 0)]
                + [edge(90, rot=a) for a in (120, 150, 0, 30)]
                + [edge(90, rot=a) for a in (60, 90, 120)]
                + [edge(90, rot=a) for a in (90, 30)],
    "ORIENT 4": [edge(90, rot=a) for a in (60, 0, 150)]
                + [edge(90, rot=a) for a in (30, 60, 90, 120)]
                + [edge(90, rot=a) for a in (120, 90, 150)]
                + [edge(90, rot=a) for a in (30, 0)],
    "VARIETY 5": [F8, E90, S8,
                  E90, S8, F8, S3,
                  S3, E90, F8,
                  S8, S3],
    "SPACING 2": [two_point(4), flat(3), two_point(12),
                  two_point(10), flat(3), two_point(4), two_point(6),
                  two_point(10), two_point(8), two_point(12),
                  two_point(8), two_point(6)],
    "SPACING 3": [two_point(8), two_point(12), two_point(10),
                  two_point(6), two_point(8), flat(3), two_point(4),
                  two_point(6), two_point(10), two_point(4),
                  two_point(12), flat(3)],
}
# --- Multi-spire sheets (Dec 2026) --------------------------------------------------------------
# The eye calibration on two spires was off by ~0.25 mm run to run (J, VARIETY 3, stop and
# restart on an untouched sheet), and that shifts every location label in a run. These sheets
# carry SIX spires around the edge: host/collect.py fits all of them by least squares (and can
# repeat each one, --cal-passes), which shrinks the eye error and measures it every run.
# Spires 1 and 2 sit exactly where every older sheet has them, so the old two-spire calibration
# still works. Extra spires only fit where they keep ~32.5 mm from every indenter (the existing
# spire 1 has that much and 7.5 mm off-center presses are safe next to it) and stay out of the
# back strip the head can't reach. Magnet pockets moved off the front corners to make room.
MULTI_SPIRES = [(-62.5, 37.5), (62.5, -62.5),      # 1 back left, 2 front right (as before)
                (-62.5, -25.0), (62.5, -25.0),     # 3 left side, 4 right side
                (-45.0, -62.5), (45.0, -62.5)]     # 5 front left, 6 front right (inner)
MULTI_POCKETS = [(-58.0, 58.0), (58.0, 58.0), (-58.0, -44.0), (58.0, -44.0)]

C3, C5, C8, CF = sphere(3), sphere(5), sphere(8), flat(8)
SHEETS.update({
    # CORE: the indenters behind most of the I / J / K data (spheres 3, 5, 8, flat 8), 3 copies
    # each, each copy in a different row and column, so new runs line up with the old ones but
    # with much better labels. CORE 2 is the same set in another arrangement (copy-to-copy).
    "CORE 1": [C3, C8, CF,
               C5, CF, C3, C8,
               CF, C5, C8,
               C3, C5],
    "CORE 2": [CF, C5, C3,
               C8, C3, C5, CF,
               C5, CF, C8,
               C8, C3],
    # SIZES: sizes the skins have never been pressed with (spheres 2.5 / 4 / 7 / 9 / 11, flats
    # 2.5 / 4 / 7 / 10) plus three anchors. Train on VARIETY 1's sizes, test here: does the
    # model interpolate between sizes it knows?
    "SIZES 1": [sphere(2.5), sphere(4), sphere(7),
                sphere(9), sphere(11), flat(2.5), flat(4),
                flat(7), flat(10), C3,
                C8, CF],
    # SHAPES: blunt new shapes. Elliptical and square flats at three / two turns, a rounded rod
    # (2 mm radius, a blunt line) at three turns, a ring, plus anchors.
    "SHAPES 1": [ellipse(10, 5, 0), rod(4, rot=0), square(8, 0),
                 ring(8, 4), ellipse(10, 5, 45), rod(4, rot=90), CF,
                 square(8, 45), ellipse(10, 5, 90), rod(4, rot=45),
                 C8, ring(10, 6)],
})
MULTI_SHEETS = ["CORE 1", "CORE 2", "SIZES 1", "SHAPES 1"]
MAGNET_POCKETS_BY_SHEET = {n: MULTI_POCKETS for n in MULTI_SHEETS}

GRID_BY_SHEET = {"VARIETY 1": BRICK, "VARIETY 2": BRICK, "VARIETY 3": BRICK,
                 "ORIENT 1": BRICK, "SPACING 1": BRICK, "ORIENT 2": BRICK, "VARIETY 4": BRICK,
                 "ORIENT 3": BRICK, "ORIENT 4": BRICK, "VARIETY 5": BRICK,
                 "SPACING 2": BRICK, "SPACING 3": BRICK}
for _name in MULTI_SHEETS:
    GRID_BY_SHEET[_name] = BRICK
    ALIGN_XY_BY_SHEET[_name] = MULTI_SPIRES
for _name in GRID_BY_SHEET:
    PAD_TOP_BY_SHEET[_name] = TIP_H - PAD_BELOW_TIPS
ALIGNED = set(SHEETS)                     # every sheet gets the spires and the Z pad
SKELETON = {"QUICK 1"}                    # printed on the cut-down plate (X bar + diagonals)
for _name in SHEETS:                      # all sheets share QUICK 1's calibration features
    ALIGN_XY_BY_SHEET.setdefault(_name, ALIGN_XY_BY_SHEET["QUICK 1"])
    PAD_XY_BY_SHEET.setdefault(_name, PAD_XY_BY_SHEET["QUICK 1"])
ARM_W = 22.0                      # skeleton arm width


def _align_post(x, y):
    """Tapered spire ending in the draft point, top at PLATE_T + ALIGN_TOP."""
    col_h = ALIGN_TOP - ALIGN_POINT_H
    col = cq.Workplane("XY").add(cq.Solid.makeCone(
        ALIGN_BASE_D / 2, ALIGN_POINT_D / 2, col_h, cq.Vector(x, y, PLATE_T)))
    point = (cq.Workplane("XY", origin=(x, y, PLATE_T + col_h)).circle(ALIGN_POINT_D / 2)
             .extrude(ALIGN_POINT_H, taper=ALIGN_DRAFT))
    return col.union(point)


def _z_pad(x, y, top=PAD_TOP):
    """Tapered column with a flat top at PLATE_T + top."""
    return cq.Workplane("XY").add(cq.Solid.makeCone(
        PAD_BASE_D / 2, PAD_D / 2, top, cq.Vector(x, y, PLATE_T)))


def _slot_cutter():
    """One radial slot from the bottom face, with a chamfered mouth, along +Y at SLOT_R."""
    mouth = (
        cq.Workplane("XY")
        .rect(SLOT_W + 2 * SLOT_CHAMFER, SLOT_L + 2 * SLOT_CHAMFER)
        .workplane(offset=SLOT_CHAMFER).rect(SLOT_W, SLOT_L).loft()
    )
    straight = cq.Workplane("XY").rect(SLOT_W, SLOT_L).extrude(SLOT_DEPTH)
    return mouth.union(straight).translate((0, SLOT_R, 0))


def _skeleton_plate(features):
    """Fast-print plate: a bar along X (carries the two X pin slots) plus both diagonals
    (carry the middle 2 x 2 indenters, the spires and the Z pad), trimmed to the sheet square.
    A spire or pad moved off its diagonal gets a tab running along Y back to that diagonal.
    The base's two Y pins stand in open air, so only the X slots lock rotation."""
    square = cq.Workplane("XY").box(SHEET_SIZE, SHEET_SIZE, PLATE_T, centered=(True, True, False))
    long = SHEET_SIZE * 1.5
    plate = cq.Workplane("XY").rect(long, ARM_W).extrude(PLATE_T)
    for a in (45, -45):
        plate = plate.union(cq.Workplane("XY").rect(long, ARM_W).extrude(PLATE_T)
                            .rotate((0, 0, 0), (0, 0, 1), a))
    tab_w = ALIGN_BASE_D + 4.0
    for x, y in features:
        y_arm = -x if x * y < 0 else x  # the diagonal through this spire's corner
        if abs(y - y_arm) > 1.0:
            y0, y1 = sorted((y - copysign(tab_w / 2, y_arm - y), y_arm))
            plate = plate.union(cq.Workplane("XY").center(x, (y0 + y1) / 2)
                                .rect(tab_w, y1 - y0).extrude(PLATE_T))
    return plate.intersect(square)


def check_layout(name, indenters):
    """Clearances on a sheet. Returns a dict of the smallest ones (mm); asserts the rules on the
    VARIETY sheets (QUICK 1 predates them and is only reported)."""
    grid = GRID_BY_SHEET.get(name, GRID)
    spires = ALIGN_XY_BY_SHEET.get(name, ALIGN_XY)
    pad = PAD_XY_BY_SHEET.get(name, PAD_XY)
    feats = spires + [pad]
    used = [((x, y), ind) for (x, y), ind in zip(grid, indenters) if ind is not None]
    gap = min((((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 - (a.footprint + b.footprint) / 2
               for i, ((x1, y1), a) in enumerate(used) for (x2, y2), b in used[i + 1:]), default=99)
    spire = min((((x - fx) ** 2 + (y - fy) ** 2) ** 0.5 for (x, y), _ in used for fx, fy in spires), default=99)
    padd = min((((x - pad[0]) ** 2 + (y - pad[1]) ** 2) ** 0.5 for (x, y), _ in used), default=99)
    ptr = 99.0
    for (x, y), _ in used:
        px, py = x, y - POINTER_FORWARD
        for (x2, y2), b in used:
            if (x2, y2) != (x, y):
                ptr = min(ptr, ((px - x2) ** 2 + (py - y2) ** 2) ** 0.5 - b.tip_r)
        for fx, fy in feats:
            ptr = min(ptr, ((px - fx) ** 2 + (py - fy) ** 2) ** 0.5 - ALIGN_BASE_D / 2)
    screw = min(((x ** 2 + y ** 2) ** 0.5 - ind.footprint / 2 - CSK_D / 2 for (x, y), ind in used), default=99)
    edge = min((SHEET_SIZE / 2 - max(abs(x), abs(y)) - ind.footprint / 2 for (x, y), ind in used), default=99)
    pocket = 99.0
    if name in GRID_BY_SHEET:
        pr = (MAG_D + MAG_CLEAR) / 2
        for cx, cy in MAGNET_POCKETS_BY_SHEET.get(name, MAGNET_POCKETS):
            reach = pr + 2.0  # the pry notch runs 2 mm past the pocket, toward the plate edge
            pocket = min(pocket, SHEET_SIZE / 2 - max(abs(cx), abs(cy)) - reach)
            for (x, y), ind in used:
                pocket = min(pocket, ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5 - ind.footprint / 2 - pr)
            for fx, fy in feats:
                pocket = min(pocket, ((cx - fx) ** 2 + (cy - fy) ** 2) ** 0.5 - ALIGN_BASE_D / 2 - pr)
        screw = 99.0  # no center screw on these sheets
    out = dict(pedestal_gap=gap, to_spire=spire, to_pad=padd, pointer=ptr, screw=screw, sheet_edge=edge,
               magnet_pockets=pocket)
    if name in GRID_BY_SHEET:
        assert gap >= 3.0, f"{name}: pedestals only {gap:.1f} mm apart"
        assert spire >= SPIRE_CLEAR, f"{name}: an indenter is {spire:.1f} mm from a spire"
        assert padd >= PAD_CLEAR, f"{name}: an indenter is {padd:.1f} mm from the Z pad"
        assert ptr >= POINTER_CLEAR, f"{name}: pointer passes {ptr:.1f} mm from a pedestal or spire"
        assert screw >= 1.0, f"{name}: an indenter covers the center screw"
        assert edge >= 1.0, f"{name}: an indenter hangs off the sheet"
        assert pocket >= POCKET_CLEAR, f"{name}: a magnet pocket is only {pocket:.1f} mm from something"
    return out


def make_sheet(name, indenters, align=False, skeleton=False):
    grid = GRID_BY_SHEET.get(name, GRID)
    assert len(indenters) == len(grid), f"{name}: needs {len(grid)} positions (None = empty), has {len(indenters)}"
    for i, ind in enumerate(indenters):
        if name not in GRID_BY_SHEET:  # brick sheets are checked by check_layout instead
            assert ind is None or ind.footprint <= MAX_FOOTPRINT, f"{name} #{i + 1}: footprint {ind.footprint:.1f} mm too big"
        if skeleton and ind is not None:
            assert grid[i] in [(-15.0, 15.0), (15.0, 15.0), (-15.0, -15.0), (15.0, -15.0)], \
                f"{name} #{i + 1}: skeleton plates only carry the middle 2 x 2"
    check_layout(name, indenters)

    spires = ALIGN_XY_BY_SHEET.get(name, ALIGN_XY)
    pad_xy = PAD_XY_BY_SHEET.get(name, PAD_XY)
    if skeleton:
        sheet = _skeleton_plate(spires + [pad_xy])
    else:
        sheet = cq.Workplane("XY").box(SHEET_SIZE, SHEET_SIZE, PLATE_T, centered=(True, True, False))
    sheet = sheet.faces("<Z").edges().chamfer(BOTTOM_CHAMFER)

    for (x, y), ind in zip(grid, indenters):
        if ind is not None:
            sheet = sheet.union(ind.build().translate((x, y, PLATE_T)))
    if align:
        for x, y in spires:
            sheet = sheet.union(_align_post(x, y))
        sheet = sheet.union(_z_pad(*pad_xy, PAD_TOP_BY_SHEET.get(name, PAD_TOP)))

    if name in GRID_BY_SHEET:
        # Magnet pockets, open on top, MAG_FLOOR of plastic under the magnet, a pry notch toward
        # the plate edge. No center screw or pin slots: these sheets sit straight on the bed.
        depth = PLATE_T - MAG_FLOOR
        r = (MAG_D + MAG_CLEAR) / 2
        for cx, cy in MAGNET_POCKETS_BY_SHEET.get(name, MAGNET_POCKETS):
            sheet = sheet.cut(cq.Workplane("XY", origin=(cx, cy, MAG_FLOOR)).circle(r).extrude(depth))
            ux, uy = (1 if cx > 0 else -1), (1 if cy > 0 else -1)   # toward the nearest corner
            n = (ux * ux + uy * uy) ** 0.5
            ang = __import__("math").degrees(__import__("math").atan2(uy, ux))
            notch = (cq.Workplane("XY").center((r + 2.0) / 2, 0).rect(r + 2.0, NOTCH_W).extrude(depth)
                     .rotate((0, 0, 0), (0, 0, 1), ang).translate((cx, cy, MAG_FLOOR)))
            sheet = sheet.cut(notch)
    else:
        # Center countersunk screw hole.
        sheet = sheet.cut(cq.Workplane("XY").circle(SCREW_HOLE_D / 2).extrude(PLATE_T))
        csk_h = (CSK_D - SCREW_HOLE_D) / 2
        sheet = sheet.cut(cq.Workplane(obj=cq.Solid.makeCone(
            SCREW_HOLE_D / 2, CSK_D / 2, csk_h, cq.Vector(0, 0, PLATE_T - csk_h))))

        # Radial pin slots underneath (skeleton: only the two on the X bar).
        slot = _slot_cutter()
        for a in ((90, 270) if skeleton else (0, 90, 180, 270)):
            sheet = sheet.cut(slot.rotate((0, 0, 0), (0, 0, 1), a))

    if skeleton:
        # Name on the left of the X bar, arrow (pointing to the back) on the right.
        sheet = sheet.cut(
            cq.Workplane("XY", origin=(-32.0, 0, PLATE_T - LABEL_DEPTH))
            .text(name, 5.0, LABEL_DEPTH, halign="center", valign="center"))
        sheet = sheet.cut(
            cq.Workplane("XY", origin=(34.0, 0, PLATE_T - LABEL_DEPTH))
            .polyline([(-5, -3), (5, -3), (0, 4)]).close().extrude(LABEL_DEPTH))
        return sheet

    if name in MULTI_SHEETS:  # spire numbers, 10 mm in from each spire toward the sheet center
        for k, (x, y) in enumerate(spires, start=1):
            d = (x * x + y * y) ** 0.5
            lx, ly = x - 10.0 * x / d, y - 10.0 * y / d
            sheet = sheet.cut(cq.Workplane("XY", origin=(lx, ly, PLATE_T - LABEL_DEPTH))
                              .text(str(k), 5.0, LABEL_DEPTH, halign="center", valign="center"))

    # Name at the front, arrow at the back.
    label_y = SHEET_SIZE / 2 - 7.0
    sheet = sheet.cut(
        cq.Workplane("XY", origin=(0, -label_y, PLATE_T - LABEL_DEPTH))
        .text(name, 6.0, LABEL_DEPTH, halign="center", valign="center"))
    sheet = sheet.cut(
        cq.Workplane("XY", origin=(0, label_y, PLATE_T - LABEL_DEPTH))
        .polyline([(-5, -3), (5, -3), (0, 4)]).close().extrude(LABEL_DEPTH))
    return sheet


def write_csv(path, name, indenters):
    keys = sorted({k for ind in indenters if ind is not None for k in ind.params})
    with open(path, "w") as f:
        f.write(",".join(["sheet", "pos", "x", "y", "family"] + keys) + "\n")
        for i, ((x, y), ind) in enumerate(zip(GRID_BY_SHEET.get(name, GRID), indenters), start=1):
            if ind is None:
                continue
            vals = [str(ind.params.get(k, "")) for k in keys]
            f.write(",".join([name, str(i), f"{x:g}", f"{y:g}", ind.family] + vals) + "\n")


def write_cal(path, name):
    """Calibration features for host/collect.py and check_clearance.py, heights above the
    sheet TOP (sheet coordinates: X right, Y toward the arrow)."""
    import json
    spires = ALIGN_XY_BY_SHEET.get(name, ALIGN_XY)
    pad = PAD_XY_BY_SHEET.get(name, PAD_XY)
    path.write_text(json.dumps({
        "sheet": name, "tip_h": TIP_H, "plate_t": PLATE_T,
        "spires": [{"x": x, "y": y, "top": ALIGN_TOP} for x, y in spires],
        "pad": {"x": pad[0], "y": pad[1], "top": PAD_TOP_BY_SHEET.get(name, PAD_TOP), "flat_d": PAD_D},
    }, indent=1))


def label(ind):
    """Short name, same rule as host/collect.py: family plus the parameters that matter."""
    parts = [ind.family]
    for k, v in ind.params.items():
        if k == "length" or (k in ("r", "rot") and not v):
            continue
        parts.append(f"{k}{v:g}")
    return "_".join(parts)


def layout_png(name, indenters, path):
    """Top view: indenters, spires, pad, and where the pointer sits during each press."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    grid = GRID_BY_SHEET.get(name, GRID)
    fig, ax = plt.subplots(figsize=(7, 7.4))
    ax.add_patch(Rectangle((-SHEET_SIZE / 2, -SHEET_SIZE / 2), SHEET_SIZE, SHEET_SIZE, fc="0.93", ec="0.5"))
    for i, ((x, y), ind) in enumerate(zip(grid, indenters), start=1):
        if ind is None:
            continue
        ax.add_patch(Circle((x, y), ind.footprint / 2, fc="#9db9d8", ec="#3a6a9a"))
        ax.text(x, y + 1.5, str(i), ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x, y - 3.0, label(ind).replace("_", " "), ha="center", va="center", fontsize=5.5)
        ax.plot(x, y - POINTER_FORWARD, "v", color="#c0392b", ms=4)
    for k, (fx, fy) in enumerate(ALIGN_XY_BY_SHEET.get(name, ALIGN_XY), start=1):
        ax.add_patch(Circle((fx, fy), ALIGN_BASE_D / 2, fc="#555", ec="k"))
        ax.text(fx, fy, str(k), ha="center", va="center", fontsize=8, color="w", weight="bold")
        ax.text(fx, fy - 9, f"spire {k}", ha="center", fontsize=7)
    px, py = PAD_XY_BY_SHEET.get(name, PAD_XY)
    ax.add_patch(Circle((px, py), PAD_BASE_D / 2, fc="#aaa", ec="k"))
    ax.text(px, py - 9, "Z pad", ha="center", fontsize=7)
    if name in GRID_BY_SHEET:
        for cx, cy in MAGNET_POCKETS_BY_SHEET.get(name, MAGNET_POCKETS):
            ax.add_patch(Circle((cx, cy), (MAG_D + MAG_CLEAR) / 2, fc="#e8c46a", ec="k"))
            ax.text(cx, cy - 7, "magnet", ha="center", fontsize=6)
    else:
        ax.add_patch(Circle((0, 0), CSK_D / 2, fc="w", ec="k"))
    ax.annotate("", xy=(0, 69), xytext=(0, 61), arrowprops=dict(arrowstyle="->"))
    ax.text(3, 63, "back", fontsize=7)
    c = check_layout(name, indenters)
    ax.set_title(f"{name}  (red marks: pointer during each press)\n"
                 + ", ".join(f"{k.replace('_', ' ')} {v:.1f}" for k, v in c.items()) + " mm", fontsize=8)
    ax.set_xlim(-75, 75)
    ax.set_ylim(-75, 75)
    ax.set_aspect("equal")
    ax.set_xlabel("sheet x (mm)")
    ax.set_ylabel("sheet y (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    out = Path(__file__).parent / "out" / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    # python indenter_sheets.py                -> every sheet in SHEETS
    # python indenter_sheets.py variety_1 ...  -> just these (file stems)
    # python indenter_sheets.py --check        -> clearances and layout PNGs only, no CAD
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = [n for n in SHEETS if not args or n.lower().replace(" ", "_") in args]
    for name in names:
        stem = name.lower().replace(" ", "_")
        c = check_layout(name, SHEETS[name])
        print(f"{name}: " + ", ".join(f"{k} {v:.1f}" for k, v in c.items()) + " mm")
        layout_png(name, SHEETS[name], out / f"{stem}_layout.png")
        write_cal(out / f"{stem}_cal.json", name)
    if "--check" in sys.argv:
        sys.exit()
    built = []
    for name in names:
        indenters = SHEETS[name]
        stem = name.lower().replace(" ", "_")
        sheet = make_sheet(name, indenters, align=name in ALIGNED, skeleton=name in SKELETON)
        cq.exporters.export(sheet, str(out / f"{stem}.stl"))
        cq.exporters.export(sheet, str(out / f"{stem}.step"))
        write_csv(out / f"{stem}.csv", name, indenters)
        built.append(sheet)
        top = PLATE_T + (ALIGN_TOP if name in ALIGNED else TIP_H)
        print(f"{name}: {SHEET_SIZE:.0f} x {SHEET_SIZE:.0f} x {top:.0f} mm, "
              f"valid {sheet.val().isValid()}, -> out/sheets/{stem}.stl")

    # Side by side in the OCP viewer, 160 mm apart along X.
    try:
        from ocp_vscode import show
        show(*[s.translate((i * (SHEET_SIZE + 20), 0, 0)) for i, s in enumerate(built)], names=names)
    except Exception as e:
        print("viewer skipped:", e)
