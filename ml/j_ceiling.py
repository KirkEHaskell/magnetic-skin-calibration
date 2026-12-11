"""Skin J's own ceiling (model trained only on J) vs I's, same protocol. Read-only.

  5-fold by press, spheres d3/d8, all J runs
  learning curve: train on J's first N presses (time order), test on the last 150
  I's model zero-shot on the same last 150 (the transfer gap)
Run: python ml/j_ceiling.py 20261201_182255 20261201_192429 20261201_200500
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
from loc_force import MLP  # noqa: E402
from transfer_test import load, xy, fmt, I_RUNS  # noqa: E402

RUNS = sys.argv[1:] or ["20261201_182255", "20261201_192429", "20261201_200500"]


def cat(runs):
    return pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(runs)])


def job(cfg):
    J = cat(RUNS); pr = np.array(sorted(J.press.unique()))
    if cfg[0] == "fold":
        f = cfg[1]; te = pr[f::5]
        tr, ts = J[~J.press.isin(te)], J[J.press.isin(te)]
        X, Y = xy(tr); Xt, Yt = xy(ts)
        return (f, Yt, MLP().fit(X, Y).predict(Xt))
    test = J[J.press.isin(pr[-150:])]; Xt, Yt = xy(test)
    if cfg[0] == "I":
        return [fmt("I's model, zero-shot", Yt, MLP().fit(*xy(cat(I_RUNS))).predict(Xt))]
    n = cfg[1]; X, Y = xy(J[J.press.isin(pr[:n])])
    return [fmt(f"J only, first {n} presses", Yt, MLP().fit(X, Y).predict(Xt))]


if __name__ == "__main__":
    J = cat(RUNS); n = J.press.nunique()
    print(f"skin J, {n} sphere presses from {RUNS}")
    ns = [k for k in (60, 120, 240, 480) if k < n - 150] + [n - 150]
    with ProcessPoolExecutor(6) as ex:
        folds = list(ex.map(job, [("fold", f) for f in range(5)]))
        Y = np.vstack([f[1] for f in folds]); P = np.vstack([f[2] for f in folds])
        print("-- 5-fold, J only (compare I: 0.46-0.5 mm)\n" + fmt("J 5-fold", Y, P))
        print("-- learning curve, test = J's last 150 presses")
        for out in ex.map(job, [("I",)] + [("lc", k) for k in ns]):
            print("\n".join(out), flush=True)
