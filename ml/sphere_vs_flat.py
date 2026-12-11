"""Sphere vs flat cylinder of the same diameter, VARIETY 1. Location removed, matched force.
Effect = class difference (% of typical signal) vs shuffled labels; plus an oracle-location
nearest-surface classifier, leave-one-out."""
import io, contextlib, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import physics_check as pc
rng = np.random.default_rng(2)
FS = (100, 200)
RUNS = {"G old rig": "20261129_134959", "F": "20261129_173333", "I": "20261129_185405"}

def feats(R, sc):
    return np.stack([np.concatenate([r[f] for f in FS]) for r in R]) / sc

def eff(R, ind, sc):
    ox = np.array([r["ox"] for r in R]); oy = np.array([r["oy"] for r in R])
    A = np.column_stack([pc.basis(ox, oy), ind, ind * ox, ind * oy])
    Rg = 0.3 * np.eye(A.shape[1]); Rg[0, 0] = 0; Rg[6, 6] = 0
    return np.linalg.norm(np.linalg.solve(A.T @ A + Rg, A.T @ feats(R, sc))[6]) / np.sqrt(len(FS)) * 100

for name, run in RUNS.items():
    rows = [r for r in pc.load(run) if all(r[f] is not None for f in FS)]
    sc = np.concatenate([np.full(15, pc.scale(rows, f)) for f in FS])
    print(f"-- {name}")
    for d in (3, 5, 6, 8, 12):
        a, b = f"sphere_d{d}", f"flat_d{d}"
        R = [r for r in rows if r["label"] in (a, b)]
        ind = np.array([r["label"] == b for r in R], float)
        e = eff(R, ind, sc); null = np.percentile([eff(R, rng.permutation(ind), sc) for _ in range(300)], 95)
        acc, n = pc.classify_loo(R, 200, classes=(a, b))
        print(f"   d{d:<2}: sphere vs flat {e:5.1f}% (chance {null:4.1f}%) {'REAL' if e > null else '----'}  "
              f"| classifier {acc*100:3.0f}% (n={n})")
