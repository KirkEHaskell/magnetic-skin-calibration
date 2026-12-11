"""Variant sweep: thicker skin and magnets offset sideways from the chip. Prints only usable configs."""
import numpy as np, magpylib as magpy
POL, CHIP_TOP, MIN_UNDER, SAT, COMFORT = 1.45, 0.4, 0.5, 50.0, 40.0
def B(d, t, x, z):
    obs = np.column_stack([-np.atleast_1d(x), np.zeros(np.size(x)), -np.atleast_1d(z)]) * 1e-3
    return magpy.getB("Cylinder", obs, dimension=(d*1e-3, t*1e-3), polarization=(0,0,POL)).reshape(-1,3)*1e3
print(f"{'skin':>4} {'off':>4} {'dia':>4} {'thk':>4} {'depth':>5} | {'rest |B|':>8} {'worst':>6} | {'0.1mm press':>11} {'0.1mm slide':>11}  verdict")
for skin in [3.0, 4.0]:
  for off in [0.0, 2.5]:
    for d in [1.0, 1.5, 2.0, 3.0]:
      for t in [0.5, 1.0, 1.5]:
        for depth in [1.0, 1.5, 2.0]:
          top = CHIP_TOP + skin - depth; under = top - t - CHIP_TOP
          if under < MIN_UNDER: continue
          zc = top - t/2; press = 0.5*under
          rest = B(d, t, off, zc)[0]
          xs = np.linspace(off-0.5, off+0.5, 41)
          full = B(d, t, xs, np.full_like(xs, zc-press))
          worst = np.abs(full).max()
          touch = np.linalg.norm(B(d, t, off, zc-0.1)[0] - rest)
          slide = np.linalg.norm(B(d, t, off+0.1, zc)[0] - rest)
          v = "SATURATES" if worst > SAT else ("tight" if worst > COMFORT else "ok")
          if v != "SATURATES":
            print(f"{skin:>4} {off:>4} {d:>4} {t:>4} {depth:>5} | {np.linalg.norm(rest):>8.1f} {worst:>6.1f} | {touch:>11.2f} {slide:>11.2f}  {v}")
