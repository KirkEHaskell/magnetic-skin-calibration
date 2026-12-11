"""WHERE does a skin's own-model error come from? (Dec 6 2026). Read-only.

Own-skin model (loc_force.MLP: 15 readings -> x, y, force) on skin I (95A) and I75b (75A), on the SAME
footing: spheres d3 + d8 only, depth <= 1.0 mm, steps with force >= MIN_G, same number of training
presses. (Still different: I = stepped presses on the VARIETY sheets, Nov 29/30; I75b = sweep presses
on CORE 1, Dec 6.)
Reports, on held-out presses:
  A. 95A vs 75A floor, matched training size
  B. learning curve: error vs number of training presses (is the floor data-limited?)
  C. error split by force, depth, position (radius / distance to nearest magnet), indenter, load/unload
  D. whole-press estimate (force-weighted mean over a press's steps) vs single steps
  E. drift: train on early presses, test on late ones, vs a random split
Run: python ml/error_breakdown.py   (-> ml/out/error_breakdown.txt)
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402
from skin_sim import low_priority  # noqa: E402

SKINS = {"I (95A)": ("20261129_225853", "20261130_123719"), "I75b (75A)": ("20261206_000322",)}
LABS = ("sphere_d3", "sphere_d8")
DMAX = 1.05
N_TEST = 200
SITES = np.array([[0, 0], [7, 0], [-7, 0], [0, 7], [0, -7]], float)


def load(runs):
    out = []
    for i, r in enumerate(runs):
        st = pd.read_csv(DATA / r / "steps.csv")
        s = st[st.phase.isin(["load", "unload"]) & st.label.isin(LABS) & (st.depth_mm <= DMAX)
               & (st.F_g_est >= MIN_G)].copy()
        s["press"] += 10000 * i
        out.append(s)
    d = pd.concat(out).reset_index(drop=True)
    d["r"] = np.hypot(d.off_x_mm, d.off_y_mm)
    d["dmag"] = np.min(np.hypot(-d.off_x_mm.to_numpy()[:, None] - SITES[:, 0], d.off_y_mm.to_numpy()[:, None] - SITES[:, 1]), 1)
    return d


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def err(P, Y):
    return np.hypot(*(P[:, :2] - Y[:, :2]).T), (P[:, 2] - Y[:, 2]) / G_TO_N


def line(tag, e, f, n=None):
    return (f"   {tag:30s} loc RMS {np.sqrt((e**2).mean()):4.2f} mm (median {np.median(e):4.2f}) | force RMS "
            f"{np.sqrt((f**2).mean()):3.0f} g" + (f" | n={n}" if n is not None else ""))


def split(d, n_train, seed=0, temporal=False):
    pr = np.array(sorted(d.press.unique()))
    if temporal:
        return pr[:n_train], pr[-N_TEST:]
    p = np.random.default_rng(seed).permutation(pr)
    return p[N_TEST:N_TEST + n_train], p[:N_TEST]


def job(name):
    low_priority()
    d = load(SKINS[name])
    npr = d.press.nunique()
    out = [f"===== {name}: {npr} presses usable ({len(d)} steps), runs {SKINS[name]}"]
    # B. learning curve (random split, fixed test presses)
    sizes = [n for n in (100, 200, 400, 650, 1000, 2000, 3500) if n <= npr - N_TEST]
    out.append("B. learning curve (same 200 test presses):")
    for n in sizes:
        tr, te = split(d, n)
        a, b = d[d.press.isin(tr)], d[d.press.isin(te)]
        m = MLP().fit(*xy(a)); X, Y = xy(b); e, f = err(m.predict(X), Y)
        out.append(line(f"train on {n} presses", e, f))
    # matched size for A/C/D: 650 training presses (what I has)
    tr, te = split(d, 650)
    a, b = d[d.press.isin(tr)], d[d.press.isin(te)].copy()
    m = MLP().fit(*xy(a)); X, Y = xy(b); P = m.predict(X); e, f = err(P, Y)
    b["e"], b["f"] = e, f
    out.append("A. FLOOR at 650 training presses:")
    out.append(line("all held-out steps", e, f, len(b)))
    out.append("C. split by ...")
    def by(col, bins, lab):
        g = b.groupby(pd.cut(b[col], bins), observed=True)
        for k, s in g:
            out.append(line(f"{lab} {k}", s.e.to_numpy(), s.f.to_numpy(), len(s)))
    by("F_g_est", [20, 50, 100, 200, 400], "force g")
    by("depth_mm", [-1, 0.25, 0.5, 0.75, 1.1], "depth mm")
    by("r", [0, 2, 4, 6, 8, 11], "radius mm")
    by("dmag", [0, 1.5, 3, 4.5, 6], "to nearest magnet mm")
    for k, s in b.groupby("label"):
        out.append(line(f"indenter {k}", s.e.to_numpy(), s.f.to_numpy(), len(s)))
    for k, s in b.groupby("phase"):
        out.append(line(f"phase {k}", s.e.to_numpy(), s.f.to_numpy(), len(s)))
    # D. whole press: force-weighted mean of the step predictions over the press's LOAD steps
    b["px"], b["py"] = P[:, 0], P[:, 1]
    L = b[b.phase == "load"]
    rows = []
    for p, s in L.groupby("press"):
        w = s.F_g_est.to_numpy()
        rows.append((np.average(s.px, weights=w) - s.off_x_mm.iloc[0], np.average(s.py, weights=w) - s.off_y_mm.iloc[0]))
    ep = np.hypot(*np.array(rows).T)
    deep = L.sort_values("F_g_est").groupby("press").tail(1)
    out.append("D. whole press (location only):")
    out.append(f"   {'every load step':30s} loc RMS {np.sqrt((L.e**2).mean()):4.2f} mm")
    out.append(f"   {'deepest step of each press':30s} loc RMS {np.sqrt((deep.e**2).mean()):4.2f} mm")
    out.append(f"   {'force-weighted press mean':30s} loc RMS {np.sqrt((ep**2).mean()):4.2f} mm  ({len(ep)} presses)")
    # E. drift
    tr, te = split(d, min(650, npr - N_TEST), temporal=True)
    a2, b2 = d[d.press.isin(tr)], d[d.press.isin(te)]
    m2 = MLP().fit(*xy(a2)); X2, Y2 = xy(b2); e2, f2 = err(m2.predict(X2), Y2)
    out.append("E. drift:")
    out.append(line("random split (as A)", e, f))
    out.append(line(f"first {len(tr)} -> last {N_TEST} presses", e2, f2))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(len(SKINS)) as ex:
        for out in ex.map(job, SKINS):
            print("\n" + "\n".join(out), flush=True)
