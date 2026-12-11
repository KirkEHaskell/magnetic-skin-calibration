"""Is there a real d3-vs-d8 difference, once location is accounted for?

Per sheet: fit field = quadratic(location) + class_effect (a 15-number shift for class b vs a,
plus how that shift tilts with location). class_effect size vs the same number with the labels
shuffled (200 times). Then: does the class_effect point the same way on every sheet (cosine)?
Positive control: flat_d8 vs sphere_d8 (known to be easy).
"""
import numpy as np
from itertools import combinations

import physics_check as pc  # reuses load/data (prints its tables first; ignore those)

rng = np.random.default_rng(0)
FS = (100, 200, 300)


def X_of(rows):
    return np.stack([np.concatenate([r[f] for f in FS]) for r in rows])


def design(rows, ind):
    ox = np.array([r["ox"] for r in rows]); oy = np.array([r["oy"] for r in rows])
    B = pc.basis(ox, oy)
    return np.column_stack([B, ind, ind * ox, ind * oy])


def effect(rows, ind, sc):
    A = design(rows, ind); Y = X_of(rows) / sc
    R = 0.3 * np.eye(A.shape[1]); R[0, 0] = 0; R[6, 6] = 0
    W = np.linalg.solve(A.T @ A + R, A.T @ Y)
    return W[6]  # class shift at the center (per feature)


def run(skin, a, b):
    sheets = pc.data[skin]
    effs = {}
    print(f"\n-- skin {skin}: {b} minus {a} (features = 15 fields at 100/200/300 g, / typical signal)")
    for sh, rows in sheets.items():
        rows = [r for r in rows if r["label"] in (a, b) and all(r[f] is not None for f in FS)]
        sc = np.concatenate([np.full(15, pc.scale(sheets[sh], f)) for f in FS])
        ind = np.array([r["label"] == b for r in rows], float)
        e = effect(rows, ind, sc)
        null = [np.linalg.norm(effect(rows, rng.permutation(ind), sc)) for _ in range(200)]
        effs[sh] = e
        size = np.linalg.norm(e) / np.sqrt(3) * 100  # % of signal, per force level
        nul = np.percentile(null, 95) / np.sqrt(3) * 100
        print(f"   {sh}: effect {size:5.1f}%   shuffled-label 95th pct {nul:5.1f}%   "
              f"{'REAL' if size > nul else 'not above chance'}")
    for s1, s2 in combinations(effs, 2):
        e1, e2 = effs[s1], effs[s2]
        cos = e1 @ e2 / np.linalg.norm(e1) / np.linalg.norm(e2)
        print(f"   direction agreement {s1} vs {s2}: cos {cos:+.2f}")
    return effs


for skin in ("C", "G"):
    run(skin, "sphere_d8", "flat_d8")      # positive control
    run(skin, "sphere_d3", "sphere_d8")
