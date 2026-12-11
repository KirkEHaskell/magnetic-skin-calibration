"""WHERE should presses go? (Dec 6 2026). Read-only on real data, no rig.

1. BASE SKIN (I75c-style long run): own model on I75b (75A), spheres d3/d8, depth <= 1.05.
   a) learning curve split by ring (0-4, 4-6, 6-7.5 mm): which region is still data-limited?
   b) same budget, different placement: 650 random presses vs 400 random + 250 edge (r > 5 mm),
      scored on a fixed, normally distributed test set (by ring).
2. TEST SKIN (I75d-style): does WHERE the 5 calibration presses land matter? Saved attention style
   models (ml/out/attn_J_s0.pt, attn_I75b_s0.pt via ft_test.get_model); context = 5 presses picked
   from a pool: random (20 draws) / one nearest each chip / 5 most central / 5 farthest out.
Run: python ml/where_test.py   (-> ml/out/where_test.txt)
"""
import os, sys
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(3)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_breakdown import load, xy, err, line, SITES  # noqa: E402
from loc_force import MLP, COLS, MIN_G, G_TO_N  # noqa: E402
from skin_sim import low_priority  # noqa: E402
import ft_test as ft, style_all as sa  # noqa: E402

RINGS = [0, 4, 6, 7.6]
OUT = Path(__file__).parent / "out" / "where_test.txt"


def rings(b, e, f, out, tag):
    parts = []
    for lo, hi in zip(RINGS[:-1], RINGS[1:]):
        k = ((b.r >= lo) & (b.r < hi)).to_numpy()
        parts.append(f"{lo:g}-{hi:g}: {np.sqrt((e[k]**2).mean()):.2f}")
    out.append(f"   {tag:28s} all {np.sqrt((e**2).mean()):.2f} mm | by ring {' | '.join(parts)} | force {np.sqrt((f**2).mean()):.0f} g")


def part1(out):
    d = load(("20261206_000322",))
    pr = d.groupby("press").r.first()
    rng = np.random.default_rng(0)
    perm = rng.permutation(pr.index.to_numpy())
    test = perm[:600]; pool = perm[600:]
    b = d[d.press.isin(test)]; Xb, Yb = xy(b)
    out.append("===== 1a. I75b own model, learning curve by ring (600 fixed test presses)")
    out.append(f"   test presses per ring: " + ", ".join(
        f"{lo:g}-{hi:g}: {((pr[test] >= lo) & (pr[test] < hi)).sum()}" for lo, hi in zip(RINGS[:-1], RINGS[1:])))
    for n in (100, 200, 400, 650, 1000):
        for seed in (0, 1):
            tr = np.random.default_rng(seed).choice(pool, n, replace=False)
            m = MLP().fit(*xy(d[d.press.isin(tr)])); e, f = err(m.predict(Xb), Yb)
            rings(b, e, f, out, f"train {n} (seed {seed})")
    out.append("===== 1b. same 650-press budget, placement (2 seeds each)")
    edge = pool[(pr[pool] > 5).to_numpy()]
    out.append(f"   pool: {len(pool)} presses, {len(edge)} with r > 5 mm")
    for seed in (0, 1):
        g = np.random.default_rng(seed)
        rnd = g.choice(pool, 650, replace=False)
        e1 = g.choice(edge, 250, replace=False)
        mix = np.r_[g.choice(np.setdiff1d(pool, e1), 400, replace=False), e1]
        for tag, tr in (("650 random", rnd), ("400 random + 250 edge", mix)):
            m = MLP().fit(*xy(d[d.press.isin(tr)])); e, f = err(m.predict(Xb), Yb)
            rings(b, e, f, out, f"{tag} (s{seed})")


def part2(out):
    for test, npool in (("J", 60), ("I75b", 300)):
        m, norm = ft.get_model(test)
        s, rest = sa.load_run(sa.SKINS[test][0]); s = s[s.F_g_est >= MIN_G]
        pr = sorted(s.press.unique())
        pool, tst = pr[:npool], pr[npool:]
        if len(tst) > 400:
            tst = list(np.random.default_rng(0).choice(tst, 400, replace=False))
        t = s[s.press.isin(tst)]
        Xt, Yt = t[COLS].to_numpy(), np.column_stack([t.off_x_mm, t.off_y_mm, t.F_g_est * G_TO_N])
        loc = s[s.press.isin(pool)].groupby("press")[["off_x_mm", "off_y_mm"]].first()
        cxy = np.c_[-loc.off_x_mm, loc.off_y_mm]  # chip coords
        r = np.hypot(*cxy.T)

        def score(sel):
            c = s[s.press.isin(sel)]
            Xc, Yc = c[COLS].to_numpy(), np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
            P = ft.predict(m, norm, Xt, Xc, Yc, rest)
            e = np.hypot(*(P[:, :2] - Yt[:, :2]).T); f = (P[:, 2] - Yt[:, 2]) / G_TO_N
            return np.sqrt((e**2).mean()), np.sqrt((f**2).mean())

        out.append(f"===== 2. {test}: where the 5 calibration presses land (pool = first {npool} presses, "
                   f"test {len(tst)} presses, attention model)")
        g = np.random.default_rng(1)
        R = np.array([score(g.choice(loc.index.to_numpy(), 5, replace=False)) for _ in range(20)])
        out.append(f"   {'random 5 (20 draws)':28s} loc {R[:,0].mean():.2f} mm (range {R[:,0].min():.2f}-{R[:,0].max():.2f}) | force {R[:,1].mean():.0f} g")
        near = []
        for sx, sy in SITES:
            dd = np.hypot(cxy[:, 0] - sx, cxy[:, 1] - sy); dd[np.isin(loc.index, near)] = 99
            near.append(loc.index[np.argmin(dd)])
        dn = [np.hypot(*(cxy[list(loc.index).index(p)] - SITES[i])) for i, p in enumerate(near)]
        for tag, sel in ((f"one on each chip (<= {max(dn):.1f} mm)", near),
                         ("5 most central", loc.index[np.argsort(r)[:5]]),
                         ("5 farthest out", loc.index[np.argsort(r)[-5:]])):
            a, f = score(list(sel)); out.append(f"   {tag:28s} loc {a:.2f} mm | force {f:.0f} g")


if __name__ == "__main__":
    low_priority()
    out = []
    part2(out); print("\n".join(out), flush=True)
    n0 = len(out); part1(out); print("\n".join(out[n0:]), flush=True)
    OUT.write_text("\n".join(out) + "\n")
