import sys
import numpy as np, physics_check as pc
rng = np.random.default_rng(1)
FS = tuple(int(f) for f in sys.argv[2].split(",")) if len(sys.argv) > 2 else (100, 200, 300)
import sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "20261129_134959"
rows = pc.load(RUN)
def size(r): return float(r["label"].split("_d")[1])
def test(fam, lo=None, hi=None):
    R = [r for r in rows if r["label"].startswith(fam) and all(r[f] is not None for f in FS)
         and (lo is None or size(r) in (lo, hi))]
    sc = np.concatenate([np.full(15, pc.scale(rows, f)) for f in FS])
    Y = np.stack([np.concatenate([r[f] for f in FS]) for r in R]) / sc
    ox = np.array([r["ox"] for r in R]); oy = np.array([r["oy"] for r in R])
    s = np.array([size(r) for r in R]); s = (s - s.mean()) / (s.max() - s.min())  # whole range = 1
    def eff(s):
        A = np.column_stack([pc.basis(ox, oy), s, s * ox, s * oy])
        Rg = 0.3 * np.eye(A.shape[1]); Rg[0, 0] = 0; Rg[6, 6] = 0
        return np.linalg.norm(np.linalg.solve(A.T @ A + Rg, A.T @ Y)[6]) / np.sqrt(3) * 100
    e = eff(s); null = np.percentile([eff(rng.permutation(s)) for _ in range(300)], 95)
    name = f"{fam} d{lo:g} vs d{hi:g}" if lo else f"{fam} all sizes"
    print(f"  {name:24s} n={len(R):2d}: size effect {e:5.1f}%  shuffled 95th {null:5.1f}%  {'REAL' if e > null else 'not above chance'}")
print(f"VARIETY 1 run {RUN}: change across the size range, % of typical signal (location removed)")
test("sphere"); test("sphere", 3, 12); test("sphere", 3, 8); test("sphere", 5, 10)
test("flat"); test("flat", 2, 12); test("flat", 3, 8); test("flat", 2, 5)
