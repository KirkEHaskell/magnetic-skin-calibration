"""Mechanical model of the ReSkin 5X rigid sensor board (shape only, no electronics).

Dimensions come from ReSkin's released Gerber, drill and pick-and-place files
(github.com/raunaqbhirangi/reskin_sensor, circuits/5X_ReSkin.Zip):
  - 20 x 20 mm sensing square plus a 10 x 9 mm connector tab (29 mm total), 0.6 mm FR-4
  - four 2.4 mm plated holes at (+-8, +-8) mm, used for M2 screws
  - five MLX90393 (3 x 3 mm QFN) spaced 7 mm apart, all parts on the top side

Coordinates: origin at the center of the 20 x 20 square, top of the board at Z = 0,
board extends down to Z = -0.6, parts sit on Z = 0. Units are mm.

Run:  python reskin_board.py   -> writes out/reskin_board.step and out/reskin_board.stl
"""
from pathlib import Path

import cadquery as cq

# ---- Board -------------------------------------------------------------------
BOARD_T = 0.6
SQ = 20.0                      # sensing square, side length
TAB_W, TAB_L = 10.0, 9.0       # connector tab below the square (-Y side)
HOLE_D = 2.4
HOLES = [(sx * 8.0, sy * 8.0) for sx in (-1, 1) for sy in (-1, 1)]

# ---- Parts (x, y centers from the pick-and-place file) -------------------------
CHIP_SIZE = (3.0, 3.0, 1.0)    # MLX90393 QFN-16, 3 x 3 x 1 mm
CHIPS = {
    "U1": (0.0, 0.1),          # center
    "U3": (7.0, 0.1),
    "U5": (-7.0, 0.1),
    "U2": (0.0, 7.1),
    "U4": (0.0, -6.9),
}

PASSIVE_SIZE = (1.0, 0.5, 0.5)  # 0402 caps and resistors
# (x, y, long axis along Y?)
PASSIVES = {
    "C_1": (3.0, -0.15, True),
    "C_2": (-3.1, 7.35, True),
    "C_3": (6.675, -3.05, False),
    "C_4": (0.3, -2.95, False),
    "C_5": (-7.0, -3.05, False),
    "C_6": (-3.56, -11.9, False),
    "C_7": (-3.56, -10.8, False),
    "C_8": (-3.56, -9.7, False),
    "C_9": (-3.56, -8.6, False),
    "R_1": (0.0, -11.3, False),
    "R_2": (2.8, -11.3, False),
}

# JST-SH 4-pin side-entry connector (SM04B-SRSS-TB). Body size is approximate.
CONNECTOR_SIZE = (6.0, 4.25, 2.95)
CONNECTOR_XY = (0.05, -15.475)


def make_pcb() -> cq.Workplane:
    """The bare board: square + tab, with the four mounting holes."""
    square = cq.Workplane("XY").rect(SQ, SQ).extrude(-BOARD_T)
    tab = (
        cq.Workplane("XY")
        .center(0, -SQ / 2 - TAB_L / 2)
        .rect(TAB_W, TAB_L)
        .extrude(-BOARD_T)
    )
    board = square.union(tab)
    # Select the top face, put a workplane on it, and drill through at each hole point.
    return board.faces(">Z").workplane().pushPoints(HOLES).hole(HOLE_D)


def part_box(size, xy, along_y=False) -> cq.Workplane:
    """A box sitting on the board top (Z = 0), centered at xy."""
    sx, sy, sz = size
    if along_y:
        sx, sy = sy, sx
    return (
        cq.Workplane("XY")
        .box(sx, sy, sz, centered=(True, True, False))
        .translate((xy[0], xy[1], 0))
    )


def make_chips():
    return {name: part_box(CHIP_SIZE, xy) for name, xy in CHIPS.items()}


def make_passives():
    return {name: part_box(PASSIVE_SIZE, (x, y), ay) for name, (x, y, ay) in PASSIVES.items()}


def make_connector() -> cq.Workplane:
    return part_box(CONNECTOR_SIZE, CONNECTOR_XY)


def make_assembly() -> cq.Assembly:
    """Colored assembly for STEP export and viewing."""
    asm = cq.Assembly(name="reskin_board")
    asm.add(make_pcb(), name="pcb", color=cq.Color(0.1, 0.45, 0.2))
    for name, shape in make_chips().items():
        asm.add(shape, name=name, color=cq.Color(0.15, 0.15, 0.15))
    for name, shape in make_passives().items():
        asm.add(shape, name=name, color=cq.Color(0.75, 0.6, 0.4))
    asm.add(make_connector(), name="J1", color=cq.Color(0.95, 0.95, 0.9))
    return asm


def make_solid() -> cq.Workplane:
    """Everything fused into one body, for STL export."""
    body = make_pcb()
    for shape in [*make_chips().values(), *make_passives().values(), make_connector()]:
        body = body.union(shape)
    return body


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    make_assembly().export(str(out / "reskin_board.step"))
    cq.exporters.export(make_solid(), str(out / "reskin_board.stl"))
    print("wrote", out / "reskin_board.step", "and", out / "reskin_board.stl")

    # Send the model to the OCP CAD Viewer in VS Code, if it is installed and open.
    try:
        from ocp_vscode import show
        show(make_assembly())
    except Exception as e:
        print("viewer skipped:", e)
