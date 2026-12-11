"""Physics check on real C and G data (read only).

Each press -> the 15 field changes (dX/dY/dZ on 5 chips) at a fixed force, taken from the
load curve. The press location (off_x, off_y) is known, so for each indenter class fit a
smooth surface: field = quadratic(off_x, off_y). Then compare:
  noise   : how far presses land from their own class surface (leave-one-out)
  gap     : how far the d3 surface is from the d8 surface (same location, same force)
  shift   : how far another sheet's presses land from this sheet's surface (same class)
All as % of the typical signal size at that force.
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(r"C:\cood\ZZZSchoolStudying\RoboticsSelfStudy\ElectronicSkinStudy\data\collect")
RUNS = {
    "C": {"V4": "20261128_214631", "V5": "20261128_225015"},
    "G": {"V3": "20261129_131220", "V4": "20261129_123044", "V5": "20261129_001204"},
}
CHIPS = ["ctr", "rgt", "lft", "far", "near"]
COLS = [f"d{a}_{c}_mT" for c in CHIPS for a in "XYZ"]
FORCES = [50, 100, 150, 200, 250, 300]


def load(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    rows = []
    for p, g in st.groupby("press"):
        ld = g[g.phase == "load"]
        if len(ld) < 3:
            continue
        F = np.maximum.accumulate(ld.F_g_est.to_numpy())
        V = ld[COLS].to_numpy()
        D = ld.depth_mm.to_numpy()
        r = dict(press=p, label=g.label.iloc[0], pos=g.pos.iloc[0],
                 ox=g.off_x_mm.iloc[0], oy=g.off_y_mm.iloc[0], peak=F.max())
        for f in FORCES:
            if F.max() < f:
                r[f] = None
                continue
            r[f] = np.array([np.interp(f, F, V[:, j]) for j in range(V.shape[1])])
            r[f"depth{f}"] = np.interp(f, F, D) - np.interp(10, F, D)
        rows.append(r)
    return rows


def basis(ox, oy):
    ox, oy = np.asarray(ox, float), np.asarray(oy, float)
    return np.stack([np.ones_like(ox), ox, oy, ox * ox, oy * oy, ox * oy], -1)


def fit(rows, f, lam=0.3):
    rows = [r for r in rows if r[f] is not None]
    A = basis([r["ox"] for r in rows], [r["oy"] for r in rows])
    Y = np.stack([r[f] for r in rows])
    R = lam * np.eye(A.shape[1]); R[0, 0] = 0
    return np.linalg.solve(A.T @ A + R, A.T @ Y)


def pred(W, r):
    return basis(r["ox"], r["oy"]) @ W


def loo_noise(rows, f):
    rows = [r for r in rows if r[f] is not None]
    errs = []
    for i, r in enumerate(rows):
        W = fit(rows[:i] + rows[i + 1:], f)
        errs.append(np.linalg.norm(r[f] - pred(W, r)))
    return np.array(errs)


def surface_gap(Wa, Wb, lim=2.5):
    g = np.linspace(-lim, lim, 11)
    gx, gy = np.meshgrid(g, g)
    A = basis(gx.ravel(), gy.ravel())
    return np.linalg.norm(A @ Wa - A @ Wb, axis=1).mean()


def classify(train, test, f, classes=("sphere_d3", "sphere_d8")):
    """Oracle-location classifier: knowing where it pressed, pick the nearer class surface."""
    Ws = {c: fit([r for r in train if r["label"] == c], f) for c in classes}
    ok = n = 0
    for r in test:
        if r["label"] not in classes or r[f] is None:
            continue
        d = {c: np.linalg.norm(r[f] - pred(W, r)) for c, W in Ws.items()}
        ok += min(d, key=d.get) == r["label"]
        n += 1
    return ok / max(n, 1), n


def classify_loo(rows, f, classes=("sphere_d3", "sphere_d8")):
    ok = n = 0
    for i, r in enumerate(rows):
        if r["label"] not in classes or r[f] is None:
            continue
        a, _ = classify(rows[:i] + rows[i + 1:], [r], f, classes)
        ok += a; n += 1
    return ok / max(n, 1), n


def scale(rows, f):
    return np.median([np.linalg.norm(r[f]) for r in rows if r[f] is not None])


data = {s: {sh: load(run) for sh, run in runs.items()} for s, runs in RUNS.items()}
classes = ["sphere_d3", "sphere_d8", "flat_d8", "edge_angle90"]

print("Typical signal size |field change| (mT), and skin squash (mm, from 10 g, includes rig bend)")
for s in data:
    for sh, rows in data[s].items():
        print(f"  {s} {sh}: " + "  ".join(f"{f}g {scale(rows, f):.3f}" for f in (100, 200, 300)),
              f"| depth@200g {np.nanmedian([r.get('depth200', np.nan) for r in rows]):.2f}")

for f in (100, 200, 300):
    print(f"\n===== at {f} g  (all numbers % of typical signal size) =====")
    for s in data:
        sh_all = data[s]
        print(f"-- skin {s}")
        for sh, rows in sh_all.items():
            sc = scale(rows, f)
            byc = {c: [r for r in rows if r["label"] == c] for c in classes}
            noise = {c: np.median(loo_noise(byc[c], f)) / sc * 100 for c in classes}
            gap = surface_gap(fit(byc["sphere_d3"], f), fit(byc["sphere_d8"], f)) / sc * 100
            gapfe = surface_gap(fit(byc["flat_d8"], f), fit(byc["sphere_d8"], f)) / sc * 100
            acc, n = classify_loo(rows, f)
            print(f"   {sh}: noise d3 {noise['sphere_d3']:.0f} d8 {noise['sphere_d8']:.0f} "
                  f"flat {noise['flat_d8']:.0f} edge {noise['edge_angle90']:.0f} | "
                  f"gap d3-d8 {gap:.0f}  flat-d8 {gapfe:.0f} | oracle d3/d8 same sheet {acc*100:.0f}% (n={n})")
        for a, b in permutations(sh_all, 2):
            A, B = sh_all[a], sh_all[b]
            sc = scale(A, f)
            sh_err = []
            for c in classes:
                W = fit([r for r in A if r["label"] == c], f)
                e = [np.linalg.norm(r[f] - pred(W, r)) for r in B if r["label"] == c and r[f] is not None]
                sh_err.append(np.median(e) / sc * 100)
            acc, n = classify(A, B, f)
            print(f"   {a}->{b}: other-sheet miss d3 {sh_err[0]:.0f} d8 {sh_err[1]:.0f} flat {sh_err[2]:.0f} "
                  f"edge {sh_err[3]:.0f} | oracle d3/d8 cross-sheet {acc*100:.0f}%")
        if len(sh_all) >= 2:
            pooled = sum(sh_all.values(), [])
            acc, n = classify_loo(pooled, f)
            print(f"   all sheets pooled, leave-one-out: oracle d3/d8 {acc*100:.0f}% (n={n})")
