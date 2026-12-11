"""Skin sweep with the bench-measured magnets and sensing depth (Oct 15, 2026).

Bench results (see the plan's "Bench check"):
  - sensing point 0.36 mm below the MLX90393 package top (fit; datasheet ~0.38-0.58 mm)
  - 2 x 1 mm "N52" magnets behave like 0.87 T (fit 0.85 T); 1 x 0.5 mm "N52" like ~0.95 T
Same model as magnet_n42.py otherwise: press = half the elastomer under the magnet,
+-0.5 mm shear at full press. X/Y saturate near 50 mT. Z can read to ~79 mT at the
sketch's settings (GAIN_SEL 0, RES_17), but past 50 mT is beyond the datasheet's
saturation onset, so treat 50-79 mT on Z as unverified.
"""
import numpy as np, magpylib as magpy

CHIP_TOP = 0.36                    # measured sensing depth below the chip top
MAGNETS = [(1.0, 0.5, 0.95), (2.0, 1.0, 0.87)]   # diameter, thickness, polarization (T)


def B(d, t, pol, x, z):
    obs = np.column_stack([-np.atleast_1d(x), np.zeros(np.size(x)), -np.atleast_1d(z)]) * 1e-3
    return magpy.getB("Cylinder", obs, dimension=(d*1e-3, t*1e-3),
                      polarization=(0, 0, pol)).reshape(-1, 3) * 1e3


print(f"{'magnet':>7} {'skin':>4} {'off':>4} {'depth':>5} | {'maxXY':>6} {'maxZ':>6} | "
      f"{'0.1mm press':>11} {'0.1mm slide':>11} | verdict")
for d, t, pol in MAGNETS:
    for skin in [3.0, 3.5, 4.0, 5.0, 6.0]:
        for off in [0.0, 2.5]:
            for depth in [1.0, 1.5]:
                top = CHIP_TOP + skin - depth
                under = top - t - CHIP_TOP
                if under < 0.5:
                    continue
                zc = top - t / 2
                press = 0.5 * under
                xs = np.linspace(off - 0.5, off + 0.5, 41)
                f = B(d, t, pol, xs, np.full_like(xs, zc - press))
                xy, z = np.abs(f[:, :2]).max(), np.abs(f[:, 2]).max()
                rest = B(d, t, pol, off, zc)[0]
                touch = np.linalg.norm(B(d, t, pol, off, zc - 0.1)[0] - rest)
                slide = np.linalg.norm(B(d, t, pol, off + 0.1, zc)[0] - rest)
                if xy <= 40 and z <= 40:
                    v = "ok"
                elif xy <= 50 and z <= 50:
                    v = "tight"
                elif xy <= 50 and z <= 79:
                    v = "Z past 50 mT (unverified)"
                else:
                    v = "SATURATES"
                print(f"{d:>3}x{t:<3} {skin:>4} {off:>4} {depth:>5} | {xy:>6.1f} {z:>6.1f} | "
                      f"{touch:>11.2f} {slide:>11.2f} | {v}")
