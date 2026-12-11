"""Sweep N52 disc magnet sizes and depths over one MLX90393 for a 3 mm skin.

Geometry (all mm, sensing point of the chip at the origin):
  - Hall sensing point sits ~0.4 mm below the top of the chip package (assumption).
  - Skin sits directly on the chip top; skin is SKIN thick.
  - Magnet top is DEPTH below the skin surface; magnet hangs directly over the chip.
  - A press pushes the magnet straight down by up to half of the elastomer under it.
  - Shear slides the magnet sideways up to 0.5 mm while fully pressed.
MLX90393 saturation onset ~50 mT (datasheet BSAT), so aim for < ~40 mT worst case.
"""
import numpy as np
import magpylib as magpy

POL = 1.45            # N52 polarization, tesla
CHIP_TOP = 0.4        # sensing point to package top
SKIN = 3.0
MIN_UNDER = 0.5       # need at least this much elastomer under the magnet
NEIGHBOR = 7.0        # ReSkin/AnySkin chip spacing
SAT, COMFORT = 50.0, 40.0

def B(d, t, x, z):
    """Field (mT) at the chip, magnet center offset sideways x and up z (mm)."""
    obs = np.column_stack([-np.atleast_1d(x), np.zeros(np.size(x)), -np.atleast_1d(z)]) * 1e-3
    return magpy.getB("Cylinder", obs, dimension=(d * 1e-3, t * 1e-3),
                      polarization=(0, 0, POL)).reshape(-1, 3) * 1e3

rows = []
for d in [1.0, 1.5, 2.0, 3.0]:
    for t in [0.5, 1.0, 1.5]:
        for depth in [1.0, 1.5, 2.0]:
            top = CHIP_TOP + SKIN - depth
            under = top - t - CHIP_TOP            # elastomer below magnet
            if under < MIN_UNDER:
                continue
            zc = top - t / 2                       # magnet center height at rest
            press = 0.5 * under
            bz_rest = B(d, t, 0, zc)[0, 2]
            bz_full = B(d, t, 0, zc - press)[0, 2]
            xs = np.linspace(0, 0.5, 51)
            shear = B(d, t, xs, np.full_like(xs, zc - press))
            worst = max(abs(bz_full), np.abs(shear[:, :2]).max(), np.abs(shear[:, 2]).max())
            touch = B(d, t, 0, zc - 0.1)[0, 2] - bz_rest       # first 0.1 mm of press
            slide = B(d, t, 0.1, zc)[0, 0]                      # 0.1 mm sideways at rest
            nb = B(d, t, NEIGHBOR, zc - press)[0, 2] - B(d, t, NEIGHBOR, zc)[0, 2]
            xtalk = 100 * abs(nb) / abs(bz_full - bz_rest)
            verdict = "SATURATES" if worst > SAT else ("tight" if worst > COMFORT else "ok")
            rows.append((d, t, depth, under, press, bz_rest, worst, touch, abs(slide), xtalk, verdict))

hdr = (f"{'dia':>4} {'thk':>4} {'depth':>5} {'under':>5} {'press':>5} | {'Bz rest':>7} {'worst':>6} | "
       f"{'0.1mm press':>11} {'0.1mm slide':>11} | {'xtalk%':>6}  verdict")
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r[0]:>4} {r[1]:>4} {r[2]:>5} {r[3]:>5.2f} {r[4]:>5.2f} | {r[5]:>7.1f} {r[6]:>6.1f} | "
          f"{r[7]:>11.2f} {r[8]:>11.2f} | {r[9]:>6.3f}  {r[10]}")
print("\nAll fields in mT. 'worst' = largest |Bx|,|By|,|Bz| over full press plus 0.5 mm shear.")
print("Earth's field for scale: ~0.05 mT.")
