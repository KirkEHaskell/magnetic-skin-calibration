"""Second batch of training tests (read-only), run in parallel processes.

  A. skin comparison  - C, F, G, I on the SAME test: spheres d3 + d8, center 3 mm, train on one
                        run, test on a different run (different sheet or session) of the same skin.
                        Plus signal (field change at 200 g) vs noise (field jitter before contact).
                        Caveat: C and G were run on the old bracket, F and I on the stiffer one.
  B. broken skin      - on I's overnight run: drop each chip in turn (a dead chip / missing magnet),
                        and Z-only (cheaper 1-axis sensors). "Built wrong but still works?"
  C. force detail     - error by force level, and loading vs unloading (hysteresis).

Run:  python ml/train_tests2.py          (all, in parallel)
      python ml/train_tests2.py A        (just A)
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402

NIGHT = "20261129_225853"
SKINS = {  # skin: {name: run}
    "C (old bracket)": {"V4": "20261128_214631", "V5": "20261128_225015"},
    "G (old bracket)": {"V5": "20261129_001204", "V4": "20261129_123044", "V3": "20261129_131220",
                        "V1": "20261129_134959"},
    "F (new bracket)": {"V3": "20261129_160700", "V1": "20261129_173333"},
    "I (new bracket)": {"V1a": "20261129_185405", "V1b": "20261129_201125", "V4": "20261129_213605"},
}
LABS = ("sphere_d3", "sphere_d8")
CHIPS = ["ctr", "rgt", "lft", "far", "near"]


def steps(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    return st[st.label.isin(LABS)]


def samples(st, rmax=99.0):
    s = st[st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G)
           & (np.hypot(st.off_x_mm, st.off_y_mm) <= rmax + 0.01)]
    return s


def xy(s, cols=COLS):
    return s[cols].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def score(Y, P):
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T)
    return (np.sqrt((e ** 2).mean()), (np.abs(P[:, :2] - Y[:, :2]) <= 1).all(1).mean() * 100,
            np.sqrt(((P[:, 2] - Y[:, 2]) ** 2).mean()) / G_TO_N)


def fmt(tag, Y, P):
    r, w, f = score(Y, P)
    return f"   {tag:38s} loc RMS {r:4.2f} mm | within 1 mm {w:3.0f}% | force RMS {f:3.0f} g | n={len(Y)}"


# ---------- A ----------
def snr(st):
    """signal: |15-field change| at ~200 g, presses within 3 mm; noise: RMS of the 15 fields on
    approach steps with no contact (F < 2 g), same window averaging as the data."""
    ld = st[(st.phase == "load") & (np.hypot(st.off_x_mm, st.off_y_mm) <= 3.01)]
    sig = ld.loc[(ld.F_g_est - 200).abs().groupby(ld.press).idxmin()][COLS]
    ap = st[(st.phase == "approach") & (st.F_g_est.abs() < 2)][COLS]
    return np.median(np.linalg.norm(sig.to_numpy(), axis=1)), np.sqrt((ap.to_numpy() ** 2).mean(0).sum())


def job_A(skin):
    runs = SKINS[skin]
    st = {k: steps(r) for k, r in runs.items()}
    out = [f"-- skin {skin}"]
    sigs = [snr(s) for s in st.values()]
    sig, noi = np.median([a for a, _ in sigs]), np.median([b for _, b in sigs])
    out.append(f"   signal at 200 g {sig:.2f} mT, noise {noi:.4f} mT -> signal/noise {sig / noi:.0f}")
    res = []
    for test in runs:
        tr = pd.concat([samples(s, 3) for k, s in st.items() if k != test])
        te = samples(st[test], 3)
        Xtr, Ytr = xy(tr); Xte, Yte = xy(te)
        P = MLP().fit(Xtr, Ytr).predict(Xte)
        res.append((Yte, P))
        out.append(fmt(f"test {test}, train the other {len(runs) - 1}", Yte, P))
    out.append(fmt("ALL folds", np.vstack([r[0] for r in res]), np.vstack([r[1] for r in res])))
    return "\n".join(out)


# ---------- B ----------
def cv5(cols):
    s = samples(steps(NIGHT))
    presses = np.random.default_rng(1).permutation(s.press.unique())
    Y = np.zeros((len(s), 3)); P = np.zeros_like(Y)
    for k in range(5):
        te = s.press.isin(presses[k::5]).values
        Xtr, Ytr = xy(s[~te], cols); Xte, Yte = xy(s[te], cols)
        Y[te], P[te] = Yte, MLP().fit(Xtr, Ytr).predict(Xte)
    return Y, P


def job_B(variant):
    if variant == "all 5 chips":
        cols = COLS
    elif variant == "Z only (5 chips)":
        cols = [c for c in COLS if c.startswith("dZ")]
    else:
        chip = variant.split()[1]
        cols = [c for c in COLS if f"_{chip}_" not in c]
    Y, P = cv5(cols)
    rad = np.hypot(Y[:, 0], Y[:, 1])
    a = fmt(variant + " | ALL", Y, P)
    b = fmt(variant + " | outer 5-7.5", Y[rad >= 5], P[rad >= 5])
    return a + "\n" + b


# ---------- C ----------
def job_C(_):
    s = samples(steps(NIGHT))
    Y, P = cv5(COLS)
    out = ["   by force (5-fold, all 5 chips):"]
    F = Y[:, 2] / G_TO_N
    for lo, hi in ((20, 50), (50, 100), (100, 200), (200, 350)):
        m = (F >= lo) & (F < hi)
        r, w, f = score(Y[m], P[m])
        out.append(f"   {lo:3d}-{hi:3d} g  loc RMS {r:4.2f} mm | force RMS {f:3.0f} g ({f / ((lo + hi) / 2) * 100:3.0f}% of load)"
                   f" | n={m.sum()}")
    ph = s.phase.values
    for name in ("load", "unload"):
        m = ph == name
        out.append(fmt(f"{name} steps only", Y[m], P[m]))
    return "\n".join(out)


JOBS = {"A": [(job_A, k) for k in SKINS],
        "B": [(job_B, v) for v in ["all 5 chips", "Z only (5 chips)"] + [f"drop {c} chip" for c in CHIPS]],
        "C": [(job_C, None)]}
TITLES = {"A": "A. SKIN COMPARISON (spheres d3+d8, center 3 mm, test on a run not trained on)",
          "B": "B. BROKEN SKIN (I overnight, random 5-fold by press)",
          "C": "C. FORCE DETAIL (I overnight)"}


def call(fa):
    return fa[0](fa[1])


if __name__ == "__main__":
    which = [a.upper() for a in sys.argv[1:]] or list(JOBS)
    todo = [(w, fa) for w in which for fa in JOBS[w]]
    with ProcessPoolExecutor(max_workers=min(8, len(todo))) as ex:
        outs = list(ex.map(call, [fa for _, fa in todo]))
    last = None
    for (w, _), o in zip(todo, outs):
        if w != last:
            print("\n" + TITLES[w]); last = w
        print(o)
