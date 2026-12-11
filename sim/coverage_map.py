"""Coverage map: how strongly the five chips respond to a press anywhere on the skin,
for different magnet layouts. Answers "one magnet per chip, stacked pairs, or more magnets?"

Setup (mm): ReSkin layout, chips at (0,0), (+-7,0), (0,+-7); sensing point 0.36 mm below
the chip top (bench fit); 3 mm skin over the chips; 1 x 0.5 mm magnets at the measured
~0.95 T, top 1.5 mm below the surface. Stacked pairs are 1 x 1 mm with the same bottom.

Press model (a deliberate simplification, not FEA): a press at (px, py) pushes each magnet
down by PRESS_DEPTH * exp(-r^2 / (2 SIGMA^2)), r = distance from the press to the magnet.
Signal = length of the change across all 15 channels (5 chips x 3 axes), in mT.

Run: python coverage_map.py  -> prints a table, writes out/coverage_map.png
"""
from pathlib import Path

import numpy as np
import magpylib as magpy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

DEPTH = 0.36           # sensing point below chip top
SKIN = 3.0             # skin thickness above the chip tops
POL = 0.95             # measured 1 x 0.5 mm magnet strength (T)
MAG_TOP_DEPTH = 1.5    # single magnet's top below the skin surface
PRESS_DEPTH = 0.3      # magnet displacement directly under the press
SIGMA = 2.0            # how far the dent spreads sideways
WEAK = 0.05            # mT; below this a press is "barely seen"
LIMIT = 50.0           # mT; MLX90393 saturation onset

CHIPS = np.array([(0, 0), (7, 0), (-7, 0), (0, 7), (0, -7)], float)
z_top = DEPTH + SKIN - MAG_TOP_DEPTH
z_bottom = z_top - 0.5


def grid(pitch, n, alternate=False):
    c = (np.arange(n) - (n - 1) / 2) * pitch
    xy = np.array([(x, y) for x in c for y in c])
    sign = np.array([(-1) ** (i + j) for i in range(n) for j in range(n)]) if alternate else np.ones(len(xy))
    return xy, sign


LAYOUTS = {
    "1 magnet over each chip (5)": (CHIPS, np.ones(5), 0.5),
    "stacked pair over each chip (5)": (CHIPS, np.ones(5), 1.0),
    "2 per chip, side by side (10)": (
        np.vstack([CHIPS + (-1.5, 0), CHIPS + (1.5, 0)]), np.ones(10), 0.5),
    "5x5 grid, 3.5 mm pitch (25)": (*grid(3.5, 5), 0.5),
    "5x5 grid, alternating poles (25)": (*grid(3.5, 5, alternate=True), 0.5),
}


def chip_fields(mag_xy, sign, thick, dz):
    """Field (mT) at each chip for magnets displaced down by dz. dz: (P, M) -> (P, 5, 3)."""
    P, M, C = dz.shape[0], len(mag_xy), len(CHIPS)
    zc = z_bottom + thick / 2 - dz                                   # (P, M)
    pos = np.zeros((P, M, C, 3))
    pos[..., 0] = mag_xy[None, :, None, 0] - CHIPS[None, None, :, 0]  # magnet relative to chip
    pos[..., 1] = mag_xy[None, :, None, 1] - CHIPS[None, None, :, 1]
    pos[..., 2] = zc[:, :, None]
    pol = np.zeros((P, M, C, 3))
    pol[..., 2] = (POL * sign)[None, :, None]
    b = magpy.getB("Cylinder", np.zeros((P * M * C, 3)), position=pos.reshape(-1, 3) * 1e-3,
                   dimension=(1e-3, thick * 1e-3), polarization=pol.reshape(-1, 3))
    return b.reshape(P, M, C, 3).sum(axis=1) * 1e3


xs = np.arange(-9.5, 9.51, 0.5)
PX, PY = np.meshgrid(xs, xs)
presses = np.column_stack([PX.ravel(), PY.ravel()])
inside = (np.abs(presses[:, 0]) <= 8) & (np.abs(presses[:, 1]) <= 8)

maps = {}
print(f"{'layout':34} | {'rest max':>8} {'press max':>9} | {'weakest':>7} {'10th pct':>8} {'median':>7} | {'area < %.2f mT' % WEAK:>15}")
for name, (mag_xy, sign, thick) in LAYOUTS.items():
    rest = chip_fields(mag_xy, sign, thick, np.zeros((1, len(mag_xy))))[0]
    r2 = ((presses[:, None, :] - mag_xy[None, :, :]) ** 2).sum(-1)
    dz = PRESS_DEPTH * np.exp(-r2 / (2 * SIGMA ** 2))
    pressed = chip_fields(mag_xy, sign, thick, dz)
    signal = np.linalg.norm((pressed - rest[None]).reshape(len(presses), -1), axis=1)
    s_in = signal[inside]
    maps[name] = signal.reshape(PX.shape)
    print(f"{name:34} | {np.abs(rest).max():8.1f} {np.abs(pressed).max():9.1f} | "
          f"{s_in.min():7.3f} {np.percentile(s_in, 10):8.3f} {np.median(s_in):7.3f} | "
          f"{100 * (s_in < WEAK).mean():14.0f}%")

fig, axes = plt.subplots(1, len(maps), figsize=(4.2 * len(maps), 4.4))
norm = LogNorm(vmin=0.01, vmax=max(m.max() for m in maps.values()))
for ax, (name, m) in zip(axes, maps.items()):
    im = ax.pcolormesh(PX, PY, m, norm=norm, cmap="viridis", shading="auto")
    mag_xy = LAYOUTS[name][0]
    ax.scatter(mag_xy[:, 0], mag_xy[:, 1], s=12, c="white", edgecolors="k", linewidths=0.5)
    ax.scatter(CHIPS[:, 0], CHIPS[:, 1], s=60, marker="s", facecolors="none", edgecolors="red")
    ax.set_title(name, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xticks([-8, 0, 8]); ax.set_yticks([-8, 0, 8])
fig.colorbar(im, ax=axes, shrink=0.8, label="signal for a press there (mT, log scale)")
out = Path(__file__).parent / "out"
out.mkdir(exist_ok=True)
fig.savefig(out / "coverage_map.png", dpi=110, bbox_inches="tight")
print("\nwrote", out / "coverage_map.png", "(red squares = chips, dots = magnets)")
