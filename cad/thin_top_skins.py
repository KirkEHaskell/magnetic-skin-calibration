"""Two skins that test one idea: the solid contact layer is what makes E/F/G stiff and blind to
sphere size.

E/F/G have a 0.6 mm solid sheet on top of the soft woodpile. That sheet bends as a plate and
spreads every press into a wide bowl (spreading length ~3.2 mm, bowl ~6-10 mm across), so a
3 mm and a 12 mm sphere push the magnets the same way, and the lattice softness is mostly hidden
(G measured ~2x softer than C, the lattice alone should be ~13x). Plate stiffness goes as
thickness^3, so:

  thin_top   G's lattice (3.2 mm pitch) under a ONE-layer (0.2 mm) solid surface:
             ~27x less bending, spreading length ~1.4 mm. Still closed and smooth.
  tiles      G's lattice under separate 1.15 mm square tiles, 0.2 mm thick, on a 1.6 mm grid
             (0.45 mm gaps). No sheet at all to bend; each tile sits on its own rod, or on a
             short post down to a deeper rod, so every tile is held by the lattice.

Everything else is skin G (soft_skins.py soft_p32), so the only change is the surface, plus one:
the magnet cups have a 1-line (0.45 mm) wall instead of 2 lines (G 4.4 mm across, now 3.5 mm),
so the stiff puck over each chip is smaller. Magnets stay 0.8 mm below the surface (same field
and chip gain as E/F/G), same pause height.

PRINT UPSIDE DOWN like the others (STLs are pre-flipped). Pause after the 2.0 mm layer (put the
pause on the 2.2 mm layer in PrusaSlicer), glue + magnets, same pole up as B, resume.

Run:  python cad/thin_top_skins.py  -> cad/out/thin_top_skins/<name>.stl/.step/_layers.png
"""
from pathlib import Path

import cadquery as cq

import reskin_board as rb
import soft_skins as ss
import tpu_skin as ts

PITCH = 3.2            # skin G's lattice
TOP_T = 0.2            # one layer
CUP_WALL = 0.45        # one line
TILE = 1.15            # tile size; grid = PITCH / 2 -> 0.45 mm gaps
GRID = PITCH / 2
CUP_GAP = 0.45         # gap between the tiles and a cup top

ss.SKIN_T = TOP_T      # the woodpile starts right under the surface layer
H = ss.H


def tiles():
    """Tiles on a GRID x GRID grid lined up with the woodpile. Which rod holds each tile:
    y on a layer-0 X rod -> directly; else x on a layer-1 Y rod -> post 1 layer deep;
    else -> post 2 layers deep to the shifted layer-2 X rods (half a pitch over)."""
    half, y_c = rb.SQ / 2, rb.CHIPS["U1"][1]
    cup_r = ss.POCKET_D / 2 + CUP_WALL
    n = int(half / GRID) + 2
    pts = {0: [], 1: [], 2: []}
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * GRID, y_c + j * GRID
            if abs(x) > half + TILE / 2 or abs(y) > half + TILE / 2:
                continue
            near_cup = any(abs(x - cx) < TILE / 2 + cup_r + CUP_GAP and abs(y - cy) < TILE / 2 + cup_r + CUP_GAP
                           and ((max(abs(x - cx) - TILE / 2, 0)) ** 2 + (max(abs(y - cy) - TILE / 2, 0)) ** 2)
                           < (cup_r + CUP_GAP) ** 2
                           for cx, cy in rb.CHIPS.values())
            if near_cup:
                continue
            k = 0 if j % 2 == 0 else (1 if i % 2 == 0 else 2)
            pts[k].append((x, y))
    z_top = H - TOP_T
    body = (cq.Workplane("XY").workplane(offset=z_top).pushPoints(sum(pts.values(), []))
            .rect(TILE, TILE).extrude(TOP_T))
    post = 0.9
    for k in (1, 2):  # posts from the tile down into the top half of rod layer k
        depth = k * ss.ROD_H + ss.ROD_H / 2
        body = body.union(cq.Workplane("XY").workplane(offset=z_top - depth).pushPoints(pts[k])
                          .rect(post, post).extrude(depth))
    return body, {k: len(v) for k, v in pts.items()}


def make_skin(top):
    half, fs = rb.SQ / 2, ts.FLANGE_SIZE
    lattice, n_layers = ss.woodpile(PITCH)
    if top == "thin_top":
        skin, info = ss.box(-half, half, -half, half, H - TOP_T, H).union(lattice), None
    else:
        t, info = tiles()
        skin = t.union(lattice)
    cup_z0 = H - ss.MAG_DEPTH - ss.POCKET_H - ss.CUP_ROOF
    for x, y in rb.CHIPS.values():
        skin = skin.union(cq.Workplane("XY").circle(ss.POCKET_D / 2 + CUP_WALL).extrude(H - cup_z0)
                          .translate((x, y, cup_z0)))
    for sx in (-1, 1):  # corner walls + flanges, as soft_skins.py
        for sy in (-1, 1):
            a, b = sorted((sx * (half - fs), sx * half))
            c, d = sorted((sy * (half - fs), sy * half))
            wx = (a - ss.WALL_T, a) if sx > 0 else (b, b + ss.WALL_T)
            wy = (c - ss.WALL_T, c) if sy > 0 else (d, d + ss.WALL_T)
            skin = skin.union(ss.box(*wx, min(c, wy[0]), max(d, wy[1]), 0, H))
            skin = skin.union(ss.box(min(a, wx[0]), max(b, wx[1]), *wy, 0, H))
            skin = skin.union(ss.box(a, b, c, d, 0, ts.FLANGE_T))
            skin = skin.cut(ss.box(a, b, c, d, ts.FLANGE_T, H + 1))
    skin = skin.intersect(ss.box(-half, half, -half, half, 0, H))
    for x, y in rb.HOLES:
        skin = skin.cut(cq.Workplane("XY").circle(rb.HOLE_D / 2).extrude(H).translate((x, y, 0)))
    for xy in rb.CHIPS.values():
        skin = skin.cut(ts.recess(rb.CHIP_SIZE, xy))
    for x, y, along_y in rb.PASSIVES.values():
        if abs(x) < half + 1 and abs(y) < half + 1:
            skin = skin.cut(ts.recess(rb.PASSIVE_SIZE, (x, y), along_y, depth=0.7))
    z1 = H - ss.MAG_DEPTH
    for x, y in rb.CHIPS.values():
        skin = skin.cut(cq.Workplane("XY").circle(ss.POCKET_D / 2).extrude(ss.POCKET_H)
                        .translate((x, y, z1 - ss.POCKET_H)))
    parts = sorted(skin.clean().solids().vals(), key=lambda s: s.Volume())
    dropped = [round(s.Volume(), 2) for s in parts[:-1]]
    if dropped:
        print(f"  dropped {len(dropped)} loose piece(s), mm^3: {dropped}")
    return cq.Workplane("XY").add(parts[-1]), n_layers, info


if __name__ == "__main__":
    out = Path(__file__).parent / "out" / "thin_top_skins"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("thin_top", "tiles"):
        skin, n, info = make_skin(name)
        v = skin.val()
        cq.exporters.export(skin, str(out / f"{name}.step"))
        flipped = skin.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, 0, H))
        cq.exporters.export(flipped, str(out / f"{name}.stl"), tolerance=0.01, angularTolerance=0.1)
        bb = flipped.val().BoundingBox()
        print(f"{name}: {n} rod layers, valid {v.isValid()}, {len(skin.solids().vals())} solid(s), "
              f"volume {v.Volume():.0f} mm^3, box {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.2f}, "
              f"z {bb.zmin:.2f}..{bb.zmax:.2f}" + (f", tiles by support layer {info}" if info else ""))
        try:
            ss.layer_png(skin, name, out / f"{name}_layers.png", heights=(0.1, 0.4, 0.8))
        except Exception as ex:
            print("  (no picture:", ex, ")")
    print(f"pause after the {ss.MAG_DEPTH + ss.POCKET_H:.1f} mm layer, same as E/F/G")
