"""Sphere size on skin I: do the two VARIETY 1 runs agree? Size effect vector per run (location
removed, matched force), cosine between runs, and pooled test with a per-run offset."""
import io, contextlib, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import physics_check as pc
rng = np.random.default_rng(3)
FS = (100, 200)
RUNS = sys.argv[1:] or ["20261129_185405", "20261129_201125"]

def prep(run):
    rows = [r for r in pc.load(run) if r["label"].startswith("sphere") and all(r[f] is not None for f in FS)]
    sc = np.concatenate([np.full(15, pc.scale(rows, f)) for f in FS])
    Y = np.stack([np.concatenate([r[f] for f in FS]) for r in rows]) / sc
    ox = np.array([r["ox"] for r in rows]); oy = np.array([r["oy"] for r in rows])
    s = np.array([float(r["label"].split("_d")[1]) for r in rows])
    return Y, ox, oy, s

def coef(Y, ox, oy, s, extra=None):
    sz = (s - 7.0) / 9.0  # 3..12 mm -> about -0.44..0.56, whole range = 1
    cols = [pc.basis(ox, oy), sz, sz * ox, sz * oy] + ([extra] if extra is not None else [])
    A = np.column_stack(cols)
    R = 0.3 * np.eye(A.shape[1]); R[0, 0] = 0; R[6, 6] = 0
    return np.linalg.solve(A.T @ A + R, A.T @ Y)[6]

data = [prep(r) for r in RUNS]
effs = []
for run, (Y, ox, oy, s) in zip(RUNS, data):
    e = coef(Y, ox, oy, s)
    null = np.percentile([np.linalg.norm(coef(Y, ox, oy, rng.permutation(s))) for _ in range(300)], 95)
    effs.append(e)
    print(f"{run}: size effect {np.linalg.norm(e)/np.sqrt(len(FS))*100:.1f}%  chance {null/np.sqrt(len(FS))*100:.1f}%")
for i in range(len(effs)):
    for j in range(i + 1, len(effs)):
        a, b = effs[i], effs[j]
        print(f"direction agreement run {i+1} vs {j+1}: cos {a @ b / np.linalg.norm(a) / np.linalg.norm(b):+.2f}")
Y = np.vstack([d[0] for d in data]); ox = np.concatenate([d[1] for d in data]); oy = np.concatenate([d[2] for d in data])
s = np.concatenate([d[3] for d in data]); run = np.concatenate([np.full(len(d[3]), k) for k, d in enumerate(data)]).astype(float)
e = coef(Y, ox, oy, s, run)
def shuf():
    t = s.copy()
    for k in np.unique(run):
        m = run == k; t[m] = rng.permutation(t[m])
    return np.linalg.norm(coef(Y, ox, oy, t, run))
null = np.percentile([shuf() for _ in range(300)], 95)
print(f"pooled: size effect {np.linalg.norm(e)/np.sqrt(len(FS))*100:.1f}%  chance {null/np.sqrt(len(FS))*100:.1f}%  "
      f"{'REAL' if np.linalg.norm(e) > null else 'not above chance'}")
