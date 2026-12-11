"""Cross-sheet tests for skin I (read-only): VARIETY 4 overnight (600 presses) vs VARIETY 3 (300).

  1. train V4 -> test V3         the honest whole-skin number (new sheet, new session)
  2. train V3 -> test V4         same, the other way (half the training data)
  3. train V4 + V3 -> other runs  V4 evening + both VARIETY 1 runs (center only)
  4. per-position bias           for test 1: mean location error (x, y) and force error at each
                                 indenter copy. A constant shift = the rig's idea of where that
                                 indenter is (sheet print / calibration), not the skin.
  5. 5-fold on V4 + V3 pooled     (optimistic, for comparison with the 0.48 mm of V4 alone)

Run: python ml/cross_sheet.py
"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch  # noqa: E402
torch.set_num_threads(4)
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402

V4, V3 = "20261129_225853", "20261130_123719"
OTHER = {"V4 evening": "20261129_213605", "V1 #1": "20261129_185405", "V1 #2": "20261129_201125"}
LABS = ("sphere_d3", "sphere_d8")
BANDS = ((0, 3, "center 0-3"), (3, 5, "middle 3-5"), (5, 8, "outer 5-7.5"), (0, 8, "ALL"))


def load(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    return st[st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G) & st.label.isin(LABS)].reset_index(drop=True)


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def fmt(tag, Y, P):
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T)
    w = (np.abs(P[:, :2] - Y[:, :2]) <= 1).all(1).mean() * 100
    f = np.sqrt(((P[:, 2] - Y[:, 2]) ** 2).mean()) / G_TO_N
    return f"   {tag:30s} loc RMS {np.sqrt((e ** 2).mean()):4.2f} mm | within 1 mm {w:3.0f}% | force RMS {f:3.0f} g | n={len(Y)}"


def bands(Y, P):
    rad = np.hypot(Y[:, 0], Y[:, 1])
    return [fmt(n + " mm", Y[(rad >= lo) & (rad < hi)], P[(rad >= lo) & (rad < hi)]) for lo, hi, n in BANDS]


def per_pos(te, Y, P):
    out = ["   pos  label      mean err x   mean err y  (mm)   loc RMS   loc RMS after removing   mean force err"]
    out[0] = "   pos label       bias x  bias y (mm) | loc RMS | RMS w/o bias | force bias  force RMS (g)"
    for pos in sorted(te.pos.unique()):
        m = (te.pos == pos).values
        d = P[m, :2] - Y[m, :2]
        b = d.mean(0)
        fb = (P[m, 2] - Y[m, 2]).mean() / G_TO_N
        fr = np.sqrt(((P[m, 2] - Y[m, 2]) ** 2).mean()) / G_TO_N
        out.append(f"   {pos:3d} {te.label[m].iloc[0]:10s} {b[0]:+6.2f} {b[1]:+6.2f}      | "
                   f"{np.sqrt((np.hypot(*d.T) ** 2).mean()):5.2f}   | {np.sqrt((np.hypot(*(d - b).T) ** 2).mean()):5.2f}"
                   f"        | {fb:+5.0f}       {fr:4.0f}")
    return out


def job(name):
    a, b = load(V4), load(V3)
    if name == "1":
        P = MLP().fit(*xy(a)).predict(xy(b)[0]); Y = xy(b)[1]
        return ["1. TRAIN V4 (600 presses) -> TEST V3 (new sheet, new session)"] + bands(Y, P) + \
               ["\n4. PER-POSITION ON V3 (from test 1)"] + per_pos(b, Y, P)
    if name == "2":
        P = MLP().fit(*xy(b)).predict(xy(a)[0]); Y = xy(a)[1]
        return ["2. TRAIN V3 (300 presses) -> TEST V4"] + bands(Y, P) + \
               ["   per position on V4:"] + per_pos(a, Y, P)
    if name == "3":
        both = pd.concat([a, b])
        m = MLP().fit(*xy(both))
        out = ["3. TRAIN V4 + V3 -> OTHER RUNS"]
        for k, r in OTHER.items():
            t = load(r)
            X, Y = xy(t)
            rad = np.hypot(Y[:, 0], Y[:, 1])
            out.append(fmt(f"{k} [{r}]", Y, m.predict(X)) + ("" if rad.max() < 3.1 else "  (whole skin)"))
        return out
    if name == "5":
        both = pd.concat([a.assign(run=4), b.assign(run=3)]).reset_index(drop=True)
        key = both.run * 10000 + both.press
        ks = np.random.default_rng(1).permutation(key.unique())
        Y = np.zeros((len(both), 3)); P = np.zeros_like(Y)
        for k in range(5):
            te = key.isin(ks[k::5]).values
            Xtr, Ytr = xy(both[~te]); Xte, Yte = xy(both[te])
            Y[te], P[te] = Yte, MLP().fit(Xtr, Ytr).predict(Xte)
        return ["5. RANDOM 5-FOLD ON V4 + V3 POOLED (optimistic)"] + bands(Y, P)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for out in ex.map(job, ["1", "2", "3", "5"]):
            print("\n" + "\n".join(out))
