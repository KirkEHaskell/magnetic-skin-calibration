"""Train I's model to expect magnet-to-magnet differences ("domain randomization"), then test on J.

Every training copy of I's data gets, per chip, a random gain (strength) and a small random rotation
of its (dX, dY, dZ) signal = a magnet a bit stronger/weaker or sitting a bit off-center/tilted.
The model can't learn "lft is weak so it's left of center" from one skin any more.

Run: python ml/augment_test.py J 20261201_182255 [...]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch  # noqa: E402
torch.set_num_threads(4)
from loc_force import MLP  # noqa: E402
from transfer_test import load, xy, fmt, finetune, I_RUNS, CAL_MAX  # noqa: E402


def rot(rng, deg):
    a = rng.normal(0, np.radians(deg), 3)
    cx, cy, cz, sx, sy, sz = *np.cos(a), *np.sin(a)
    return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))


def augment(X, Y, press, copies, gain_sd, deg, seed=0):
    """Same distortion for a whole press (a skin doesn't change mid-press), new one per press+copy."""
    rng = np.random.default_rng(seed)
    Xs, Ys = [X], [Y]
    up = np.unique(press)
    for _ in range(copies):
        Xa = X.copy()
        for p in up:
            m = press == p
            for c in range(5):  # COLS order: chip-major, X Y Z per chip
                M = rot(rng, deg) * np.exp(rng.normal(0, gain_sd))
                Xa[m, 3 * c:3 * c + 3] = X[m, 3 * c:3 * c + 3] @ M.T
        Xs.append(Xa); Ys.append(Y)
    return np.vstack(Xs), np.vstack(Ys)


def job(cfg):
    tag, copies, gain_sd, deg = cfg
    i_data = pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(I_RUNS)])
    X, Y = xy(i_data)
    if copies:
        X, Y = augment(X, Y, i_data.press.to_numpy(), copies, gain_sd, deg)
    base = MLP().fit(X, Y)
    new = pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(RUNS)])
    presses = sorted(new.press.unique())
    Xt, Yt = xy(new[new.press.isin(presses[CAL_MAX:])])
    out = [f"-- {tag}", fmt("zero-shot", Yt, base.predict(Xt))]
    for k in (10, 20, 60):
        Xc, Yc = xy(new[new.press.isin(presses[:k])])
        off = (base.predict(Xc) - Yc).mean(0)
        out.append(fmt(f"offset, {k} presses", Yt, base.predict(Xt) - off))
        out.append(fmt(f"fine-tune, {k} presses", Yt, finetune(base, Xc, Yc).predict(Xt)))
    return out


SKIN, RUNS = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else ("J", ["20261201_182255"])
CFGS = [("I's model, no augmentation", 0, 0, 0),
        ("augmented: gain +-15%, tilt 5 deg", 3, 0.15, 5),
        ("augmented: gain +-25%, tilt 10 deg", 3, 0.25, 10),
        ("augmented: gain +-35%, tilt 15 deg", 3, 0.35, 15)]

if __name__ == "__main__":
    print(f"skin {SKIN}, runs {RUNS}; test on presses after {CAL_MAX}")
    with ProcessPoolExecutor(len(CFGS)) as ex:
        for out in ex.map(job, CFGS):
            print("\n" + "\n".join(out), flush=True)
