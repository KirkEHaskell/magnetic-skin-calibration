"""Hold-down clip for the indenter sheets: grips the edge of the printer bed and presses the
sheet's rim down with a springy arm. Use one on the left and one on the right side of the
sheet (two more on the front/back if needed). Non-magnetic, so it can't affect the skin.

Side view (X = from the bed edge in toward the sheet, Z up, bed top at Z = 0):

            spine  arm (flexes up a little when the pad rides onto the sheet)
              |   ______________________________________________
              |  |__________________________________________    |  <- pad presses the sheet
              |  |jaw|                                       |__|     rim down by PRELOAD
     bed top  |  |___|_______________________                 [==== sheet (PLATE_T) ====]
     bed  ->  |  |                               (bed, BED_T thick, incl. the steel plate)
     bottom   |  |___ lip __                     __________________________________________
              |________|

How it holds: pressing down on the sheet tips the clip about the jaw's inner edge, which
squeezes the bed between the jaw and the lip. So the jaw gap only needs to be about right.

MEASURE these on the printer and change them below:
  BED_T  bed thickness at the edge where the clip goes, with the steel print plate on it
         (calipers across the edge). The lip goes under the bed: check nothing is in the way
         there (wires, screws), ~LIP_L in from the edge.
  REACH  bed edge to the sheet's edge, along the arm. Bed ~235 mm wide, sheet 140 mm: about
         47 mm per side with the sheet centered left-right.

Where the pad goes on a VARIETY sheet: the middle of the left or right side, roughly sheet
y = -40 to +20 (clear of the spires, the Z pad and the corner magnet pockets). The pad covers
OVERLAP mm of the 140 mm sheet's rim; the nearest indenter pedestal is 16 mm in from the edge.
The arm's top is ARM_TOP above the bed, far below the skin (~29 mm) and the pointer.

Print: lying on its side (the profile flat on the bed), so every layer is the whole C shape
and the arm bends along the layers, not across them. PLA or PETG, 4 perimeters, 30% infill,
no supports. Print one, test the fit, then adjust BED_T / REACH / PRELOAD.

Run:  python sheet_clip.py    -> out/sheet_clip.stl, out/sheet_clip.step, out/sheet_clip_side.png
"""
from pathlib import Path

import cadquery as cq

# --- measure / adjust ----------------------------------------------------------------------
BED_T = 7.6        # bed + steel print plate thickness at the edge (mm): MEASURE
REACH = 53.0       # bed edge to sheet edge (mm): MEASURE where you put the sheet
OVERLAP = 8.0      # how far the pad reaches onto the sheet's rim
PRELOAD = 0.6      # pad sits this far below the sheet top before it's pushed on: sets the force
PLATE_T = 6.0      # sheet plate thickness (indenter_sheets.PLATE_T)
# --- shape ---------------------------------------------------------------------------------
WIDTH = 15.0       # clip width (along the bed edge)
ARM_T = 4.0        # arm thickness: thicker = stiffer = more hold-down force
SPINE_T = 4.0      # vertical part outside the bed edge
JAW_L = 8.0        # top jaw length on the bed surface
LIP_L = 8.0        # bottom lip length under the bed
LIP_T = 3.0        # bottom lip thickness
EDGE_CLEAR = 0.3   # gap between the spine and the bed's edge
JAW_CLEAR = 0.15   # extra jaw gap over BED_T so it slides on
LEAD_IN = 1.5      # chamfer on the pad's inner end so it rides up onto the sheet

PAD_Z = PLATE_T - PRELOAD          # pad underside (arm underside) above the bed top
ARM_TOP = PAD_Z + ARM_T


def make_clip() -> cq.Workplane:
    x0 = -EDGE_CLEAR - SPINE_T     # spine outer face
    xi = -EDGE_CLEAR               # spine inner face (facing the bed edge)
    x_end = REACH + OVERLAP        # pad's inner end
    z_lip_top = -BED_T - JAW_CLEAR
    z_bottom = z_lip_top - LIP_T
    # One closed side profile in the XZ plane, counterclockwise from the bottom outer corner.
    pts = [
        (x0, z_bottom),
        (LIP_L, z_bottom),            # lip underside
        (LIP_L, z_lip_top),           # lip tip
        (xi, z_lip_top),              # lip top, back to the spine (the bed sits above here)
        (xi, 0.0),                    # spine inner face, up the bed edge
        (JAW_L, 0.0),                 # jaw underside, on the bed top
        (JAW_L, PAD_Z),               # jaw inner face up to the arm
        (x_end - LEAD_IN, PAD_Z),     # arm underside (the pad is its last OVERLAP mm)
        (x_end, PAD_Z + LEAD_IN),     # lead-in chamfer
        (x_end, ARM_TOP),
        (x0, ARM_TOP),                # arm top, back over the spine
    ]
    prof = cq.Workplane("XZ").polyline(pts).close().extrude(-WIDTH)
    # Round the inside corner where the arm leaves the jaw (stress riser when it flexes).
    try:
        prof = prof.edges("|Y").edges(cq.selectors.NearestToPointSelector((JAW_L, WIDTH / 2, PAD_Z))).fillet(1.5)
    except Exception:
        pass
    return prof


def side_png(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    x0, xi, x_end = -EDGE_CLEAR - SPINE_T, -EDGE_CLEAR, REACH + OVERLAP
    z_lip_top = -BED_T - JAW_CLEAR
    z_bottom = z_lip_top - LIP_T
    pts = [(x0, z_bottom), (LIP_L, z_bottom), (LIP_L, z_lip_top), (xi, z_lip_top), (xi, 0), (JAW_L, 0),
           (JAW_L, PAD_Z), (x_end - LEAD_IN, PAD_Z), (x_end, PAD_Z + LEAD_IN), (x_end, ARM_TOP), (x0, ARM_TOP)]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.add_patch(Rectangle((0, -BED_T), REACH + 40, BED_T, fc="0.8", ec="0.5"))
    ax.text(REACH / 2, -BED_T / 2, "bed + steel plate (BED_T)", ha="center", va="center", fontsize=8)
    ax.add_patch(Rectangle((REACH, 0), 40, PLATE_T, fc="#9db9d8", ec="#3a6a9a"))
    ax.text(REACH + 20, PLATE_T / 2, "sheet", ha="center", va="center", fontsize=8)
    ax.add_patch(Polygon(pts, closed=True, fc="#e8a33a", ec="k", alpha=0.85))
    ax.annotate("", xy=(0, ARM_TOP + 3), xytext=(REACH, ARM_TOP + 3), arrowprops=dict(arrowstyle="<->"))
    ax.text(REACH / 2, ARM_TOP + 4, f"REACH {REACH:g} mm", ha="center", fontsize=8)
    ax.set_title(f"sheet_clip side view: pad {PRELOAD:g} mm into the sheet before it's pushed on "
                 f"(the arm flexes up), arm top {ARM_TOP:.1f} mm above the bed", fontsize=9)
    ax.set_xlim(x0 - 5, REACH + 45)
    ax.set_ylim(z_bottom - 3, ARM_TOP + 8)
    ax.set_aspect("equal")
    ax.set_xlabel("mm from the bed edge")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    clip = make_clip()
    cq.exporters.export(clip, str(out / "sheet_clip.stl"))
    cq.exporters.export(clip, str(out / "sheet_clip.step"))
    side_png(out / "sheet_clip_side.png")
    bb = clip.val().BoundingBox()
    # rough hold-down force: cantilever from the jaw to the pad center, E ~ 3.5 GPa (PLA)
    L = REACH + OVERLAP / 2 - JAW_L
    k = 3 * 3500 * (WIDTH * ARM_T ** 3 / 12) / L ** 3
    print(f"sheet_clip: {bb.xlen:.1f} x {bb.zlen:.1f} x {bb.ylen:.1f} mm, valid {clip.val().isValid()}")
    print(f"  arm top {ARM_TOP:.1f} mm above the bed; pad presses ~{k * PRELOAD:.1f} N "
          f"(~{k * PRELOAD / 9.81 * 1000:.0f} g) on the sheet when pushed on")
