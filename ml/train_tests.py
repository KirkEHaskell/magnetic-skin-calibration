"""Training tests on the overnight whole-skin run, before committing to more data collection.
Read-only: loads data/collect/<run>/steps.csv, trains small models, prints numbers.

  1. learning curve  - fixed 120 held-out presses; train on 30/60/120/240/480. Still falling at 480?
                       -> more data helps. Flat -> more data won't fix it.
  2. random 5-fold   - by press, error by distance from center (the easy, optimistic number).
  3. time split      - train on the first 80% of the night, test on the last 20% (drift).
  4. copy split      - each sphere size has 3 printed copies on the sheet; train on 2, test on
                       the 3rd (closest thing to a new sheet we have without collecting more).
  5. other sessions  - train on the whole overnight run, test on earlier runs of skin I
                       (VARIETY 4 evening run; VARIETY 1 runs = a different sheet, center only).

Run:  python ml/train_tests.py            (all tests, ~5-10 min on CPU)
      python ml/train_tests.py 1 4        (just tests 1 and 4)
"""
import sys
import numpy as np, pandas as pd
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP, Poly

RUN = "20261129_225853"
OTHER = {"VARIETY 4, Nov 29 evening (60 presses, same sheet)": "20261129_213605",
         "VARIETY 1 #1 (different sheet, center 3 mm)": "20261129_185405",
         "VARIETY 1 #2 (different sheet, center 3 mm)": "20261129_201125"}
TESTS = {int(a) for a in sys.argv[1:]} or {1, 2, 3, 4, 5}
BANDS = ((0, 3, "center 0-3"), (3, 5, "middle 3-5"), (5, 8, "outer 5-7.5"), (0, 8, "ALL"))


def load(run, labels=("sphere_d3", "sphere_d8")):
    st = pd.read_csv(DATA / run / "steps.csv")
    st = st[st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G) & st.label.isin(labels)]
    return pd.DataFrame({"X": list(st[COLS].to_numpy()), "press": st.press.values, "pos": st.pos.values,
                         "round": st["round"].values, "label": st.label.values,
                         "ox": st.off_x_mm.values, "oy": st.off_y_mm.values, "F": st.F_g_est.values * G_TO_N})


def xy(d):
    return np.stack(d.X.values), d[["ox", "oy", "F"]].to_numpy()


def score(Y, P):
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T)
    return (np.sqrt((e ** 2).mean()), (np.abs(P[:, :2] - Y[:, :2]) <= 1).all(1).mean() * 100,
            np.sqrt(((P[:, 2] - Y[:, 2]) ** 2).mean()) / G_TO_N)


def line(tag, Y, P):
    r, w, f = score(Y, P)
    print(f"   {tag:34s} loc RMS {r:4.2f} mm | within 1 mm {w:3.0f}% | force RMS {f:3.0f} g | n={len(Y)}")


def bands(Y, P):
    rad = np.hypot(Y[:, 0], Y[:, 1])
    for lo, hi, name in BANDS:
        m = (rad >= lo) & (rad < hi)
        if m.sum():
            line(name + " mm", Y[m], P[m])


def fit(Xtr, Ytr, model=MLP):
    return model().fit(Xtr, Ytr)


D = load(RUN)
presses = np.unique(D.press)
print(f"run {RUN}: {len(presses)} presses, {len(D)} samples (load/unload steps >= {MIN_G} g), "
      f"spheres d3 + d8, offsets to {np.hypot(D.ox, D.oy).max():.1f} mm")

if 1 in TESTS:
    print("\n1. LEARNING CURVE (same 120 test presses every time, MLP)")
    rng = np.random.default_rng(0)
    perm = rng.permutation(presses)
    test, pool = perm[:120], perm[120:]
    Xte, Yte = xy(D[D.press.isin(test)])
    for n in (30, 60, 120, 240, 480):
        Xtr, Ytr = xy(D[D.press.isin(pool[:n])])
        line(f"train {n:3d} presses", Yte, fit(Xtr, Ytr).predict(Xte))

if 2 in TESTS:
    print("\n2. RANDOM 5-FOLD BY PRESS (optimistic; MLP vs poly)")
    for model in (MLP, Poly):
        Y = np.zeros((len(D), 3)); P = np.zeros_like(Y)
        perm = np.random.default_rng(1).permutation(presses)
        for k in range(5):
            te = D.press.isin(perm[k::5]).values
            Xtr, Ytr = xy(D[~te]); Xte, Yte = xy(D[te])
            Y[te], P[te] = Yte, fit(Xtr, Ytr, model).predict(Xte)
        print(f"  [{model.__name__}]")
        bands(Y, P)

if 3 in TESTS:
    print("\n3. TIME SPLIT (train rounds 0-79, test rounds 80-99 = the last ~70 min)")
    tr = D["round"] < 80
    Xtr, Ytr = xy(D[tr]); Xte, Yte = xy(D[~tr])
    bands(Yte, fit(Xtr, Ytr).predict(Xte))

if 4 in TESTS:
    print("\n4. COPY SPLIT (train on 2 printed copies of each sphere, test on the 3rd)")
    c3 = sorted(D[D.label == "sphere_d3"].pos.unique()); c8 = sorted(D[D.label == "sphere_d8"].pos.unique())
    Ys, Ps = [], []
    for k in range(3):
        te = D.pos.isin([c3[k], c8[k]]).values
        Xtr, Ytr = xy(D[~te]); Xte, Yte = xy(D[te])
        P = fit(Xtr, Ytr).predict(Xte)
        line(f"held out d3@pos{c3[k]} + d8@pos{c8[k]}", Yte, P)
        Ys.append(Yte); Ps.append(P)
    print("  all three folds together:")
    bands(np.vstack(Ys), np.vstack(Ps))

if 5 in TESTS:
    print("\n5. OTHER SESSIONS (train on the whole overnight run)")
    m = fit(*xy(D))
    for name, run in OTHER.items():
        print(f"  {name}  [{run}]")
        for labs, tag in ((("sphere_d3", "sphere_d8"), "d3 + d8 (seen sizes)"),
                          (("sphere_d5", "sphere_d6", "sphere_d10", "sphere_d12"), "d5/6/10/12 (unseen sizes)")):
            T = load(run, labs)
            if len(T):
                Xte, Yte = xy(T)
                rad = np.hypot(Yte[:, 0], Yte[:, 1]); inside = rad <= 3.01
                line(tag + (" , r<=3" if not inside.all() else ""), Yte[inside], m.predict(Xte[inside]))
                if not inside.all():
                    line(tag + " , all", Yte, m.predict(Xte))
