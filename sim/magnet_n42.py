"""Usable geometry for the purchased magnets: N42 2x1 mm and 1x0.5 mm discs.

Same model as magnet_sweep.py (sensing point 0.4 mm below chip top, press = half the
elastomer under the magnet, +/-0.5 mm shear at full press), but reports X/Y and Z
separately: X/Y saturate near 50 mT; Z may reach ~90 mT at the widest gain (unconfirmed).
"""
import numpy as np, magpylib as magpy
POL, CHIP_TOP = 1.30, 0.4          # N42 ~1.28-1.32 T
def B(d, t, x, z):
    obs = np.column_stack([-np.atleast_1d(x), np.zeros(np.size(x)), -np.atleast_1d(z)]) * 1e-3
    return magpy.getB("Cylinder", obs, dimension=(d*1e-3, t*1e-3), polarization=(0,0,POL)).reshape(-1,3)*1e3
print(f"{'magnet':>7} {'skin':>4} {'off':>4} {'depth':>5} | {'maxXY':>6} {'maxZ':>6} | {'0.1mm press':>11} {'0.1mm slide':>11} | verdict")
for d, t in [(1.0, 0.5), (2.0, 1.0)]:
  for skin in [3.0, 4.0, 5.0, 6.0]:
    for off in [0.0, 2.5]:
      for depth in [1.0, 1.5]:
        top = CHIP_TOP + skin - depth; under = top - t - CHIP_TOP
        if under < 0.5: continue
        zc = top - t/2; press = 0.5*under
        xs = np.linspace(off-0.5, off+0.5, 41)
        f = B(d, t, xs, np.full_like(xs, zc-press))
        xy, z = np.abs(f[:, :2]).max(), np.abs(f[:, 2]).max()
        rest = B(d, t, off, zc)[0]
        touch = np.linalg.norm(B(d, t, off, zc-0.1)[0] - rest)
        slide = np.linalg.norm(B(d, t, off+0.1, zc)[0] - rest)
        if xy <= 40 and z <= 40: v = "ok"
        elif xy <= 50 and z <= 50: v = "tight"
        elif xy <= 50 and z <= 90: v = "ok only if Z reaches ~90 mT"
        else: v = "SATURATES"
        print(f"{d:>3}x{t:<3} {skin:>4} {off:>4} {depth:>5} | {xy:>6.1f} {z:>6.1f} | {touch:>11.2f} {slide:>11.2f} | {v}")
