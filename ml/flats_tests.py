"""Skin I: overnight VARIETY 1 flats run (1888 presses, flat_d3/5/6/8/12) + VARIETY 1 spheres run (read-only).

  1. flats 5-fold by press                 how well the skin reads flats when it has seen flats
  2. spheres (V4+V3) -> flats / V1 spheres  zero-shot: new contact SHAPE / new sphere sizes
  3. flats -> spheres                      the other way
  4. drift                                 train on presses 1-500, test every later 250-press block
  5. spheres + flats -> V1 spheres         does adding flats help on unseen sphere sizes?
  6. learning curve                        fixed test = last 378 presses, train on the first N

Run: python ml/flats_tests.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch  # noqa: E402
torch.set_num_threads(4)
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402

FLATS, V4, V3, V1S = "20261201_013835", "20261129_225853", "20261130_123719", "20261130_180929"
BANDS = ((0, 3, "center 0-3"), (3, 5, "middle 3-5"), (5, 8, "outer 5-7.5"), (0, 8, "ALL"))


def load(run, labs=None):
    st = pd.read_csv(DATA / run / "steps.csv")
    m = st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G)
    if labs is not None:
        m &= st.label.isin(labs)
    return st[m].reset_index(drop=True)


def spheres():
    return pd.concat([load(V4, ("sphere_d3", "sphere_d8")), load(V3, ("sphere_d3", "sphere_d8"))])


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def fmt(tag, Y, P):
    if len(Y) == 0:
        return f"   {tag:30s} (none)"
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T)
    w = (np.abs(P[:, :2] - Y[:, :2]) <= 1).all(1).mean() * 100
    f = np.sqrt(((P[:, 2] - Y[:, 2]) ** 2).mean()) / G_TO_N
    fb = (P[:, 2] - Y[:, 2]).mean() / G_TO_N
    return (f"   {tag:30s} loc RMS {np.sqrt((e ** 2).mean()):4.2f} mm | within 1 mm {w:3.0f}% | "
            f"force RMS {f:3.0f} g (bias {fb:+4.0f}) | n={len(Y)}")


def bands(Y, P):
    rad = np.hypot(Y[:, 0], Y[:, 1])
    return [fmt(n + " mm", Y[(rad >= lo) & (rad < hi)], P[(rad >= lo) & (rad < hi)]) for lo, hi, n in BANDS]


def by_label(te, Y, P):
    labs = sorted(te.label.unique(), key=lambda l: (l.split("_")[0], int(l.split("d")[-1])))
    return [fmt(l, Y[(te.label == l).values], P[(te.label == l).values]) for l in labs]


def job(name):
    if name == "1":
        a = load(FLATS)
        ks = np.random.default_rng(1).permutation(a.press.unique())
        Y = np.zeros((len(a), 3)); P = np.zeros_like(Y)
        for k in range(5):
            te = a.press.isin(ks[k::5]).values
            Y[te], P[te] = xy(a[te])[1], MLP().fit(*xy(a[~te])).predict(xy(a[te])[0])
        return ["1. FLATS 5-FOLD BY PRESS (1888 presses)"] + bands(Y, P) + ["   per flat:"] + by_label(a, Y, P)
    if name == "2":
        m = MLP().fit(*xy(spheres()))
        out = ["2. TRAIN SPHERES d3+d8 (V4+V3, 900 presses) -> ZERO-SHOT"]
        for tag, t in (("flats (new SHAPE)", load(FLATS)), ("V1 spheres d3-d12 (new sizes/sheet)", load(V1S))):
            X, Y = xy(t); P = m.predict(X)
            out += [f"  -> {tag}"] + bands(Y, P) + by_label(t, Y, P)
        return out
    if name == "3":
        m = MLP().fit(*xy(load(FLATS)))
        out = ["3. TRAIN FLATS (1888 presses) -> SPHERES"]
        for tag, t in (("V4 d3+d8", load(V4)), ("V3 d3+d8", load(V3)), ("V1 spheres d3-d12", load(V1S))):
            X, Y = xy(t); P = m.predict(X)
            out += [f"  -> {tag}"] + bands(Y, P)[-1:] + by_label(t, Y, P)
        return out
    if name == "4":
        a = load(FLATS)
        tr = a.press <= 500
        m = MLP().fit(*xy(a[tr]))
        out = ["4. DRIFT: train flats presses 1-500, test later blocks (does the model go stale?)"]
        for lo in range(501, 1889, 250):
            t = a[(a.press >= lo) & (a.press < lo + 250)]
            X, Y = xy(t)
            out.append(fmt(f"presses {lo}-{min(lo + 249, 1888)}", Y, m.predict(X)))
        return out
    if name == "5":
        m = MLP().fit(*xy(pd.concat([spheres(), load(FLATS)])))
        t = load(V1S); X, Y = xy(t); P = m.predict(X)
        return ["5. TRAIN SPHERES (V4+V3) + FLATS -> V1 spheres d3-d12 (compare with 2)"] + bands(Y, P) + by_label(t, Y, P)
    if name == "6":
        a = load(FLATS)
        te = a.press > 1510
        X, Y = xy(a[te])
        out = ["6. LEARNING CURVE on flats (test = last 378 presses, train = the first N)"]
        for n in (60, 120, 240, 480, 960, 1510):
            P = MLP().fit(*xy(a[a.press <= n])).predict(X)
            out.append(fmt(f"train {n:4d} presses", Y, P))
        return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        for out in ex.map(job, ["1", "2", "3", "4", "5", "6"]):
            print("\n" + "\n".join(out), flush=True)
