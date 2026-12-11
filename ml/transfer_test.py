"""Skin I -> a new copy (J, K, ...): how well I's model reads the new skin, and how many presses of
the new skin it takes to recalibrate. Read-only.

Base model: skin I, spheres d3+d8, VARIETY 4 overnight + VARIETY 3 (900 presses, old timing).
New skin: calibrate on its FIRST k presses (in time order, like a user would), test on the
presses after CAL_MAX (never used for calibration). Methods:
  zero-shot      I's model as is
  offset         + subtract the mean error on the k presses (x, y, force)
  input gain     I's model frozen; learn a scale + offset per magnet channel (30 numbers)
                 = "this skin's magnets are a bit stronger/weaker/shifted"
  fine-tune      all of I's model retrained a little on the k presses
  new only       a model trained only on the k presses (no I)

Run: python ml/transfer_test.py J 20261201_182255 [more runs of the same skin...]
"""
import copy
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402

I_RUNS = ("20261129_225853", "20261130_123719")
LABS = ("sphere_d3", "sphere_d8")
KS = (5, 10, 20, 40, 60)
CAL_MAX = 60


def load(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    s = st[st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G) & st.label.isin(LABS)]
    return s.reset_index(drop=True)


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def fmt(tag, Y, P):
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T)
    w = (np.abs(P[:, :2] - Y[:, :2]) <= 1).all(1).mean() * 100
    f = np.sqrt(((P[:, 2] - Y[:, 2]) ** 2).mean()) / G_TO_N
    fb = (P[:, 2] - Y[:, 2]).mean() / G_TO_N
    b = (P[:, :2] - Y[:, :2]).mean(0)
    return (f"   {tag:26s} loc RMS {np.sqrt((e ** 2).mean()):4.2f} mm | within 1 mm {w:3.0f}% | "
            f"force RMS {f:3.0f} g (bias {fb:+4.0f}) | loc bias ({b[0]:+.2f}, {b[1]:+.2f})")


def finetune(m, X, Y, epochs=300):
    m = copy.deepcopy(m)
    x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
    y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
    opt = torch.optim.Adam(m.net.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); ((m.net(x) - y) ** 2).mean().backward(); opt.step()
    return m


class InputGain:
    """I's net frozen; x' = x * g + b per channel (g starts at 1, b at 0), small L2 pull to identity."""
    def __init__(self, m, X, Y, epochs=600):
        self.m = m
        x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
        y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
        self.g = torch.ones(X.shape[1], requires_grad=True)
        self.b = torch.zeros(X.shape[1], requires_grad=True)
        for p in m.net.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam([self.g, self.b], lr=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((m.net(x * self.g + self.b) - y) ** 2).mean() \
                + 1e-2 * (((self.g - 1) ** 2).sum() + (self.b ** 2).sum())
            loss.backward(); opt.step()

    def predict(self, X):
        with torch.no_grad():
            x = torch.tensor((X - self.m.mx) / self.m.sx, dtype=torch.float32)
            return self.m.net(x * self.g + self.b).numpy() * self.m.sy + self.m.my


def job(k):
    base = MLP().fit(*xy(pd.concat([load(r) for r in I_RUNS])))
    new = pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(RUNS)])
    presses = sorted(new.press.unique())
    test = new[new.press.isin(presses[CAL_MAX:])]
    Xt, Yt = xy(test)
    if k == 0:
        out = [f"zero-shot (I's model, no {SKIN} presses)", fmt("zero-shot", Yt, base.predict(Xt))]
        rad = np.hypot(Yt[:, 0], Yt[:, 1])
        P = base.predict(Xt)
        for lo, hi in ((0, 3), (3, 5), (5, 8)):
            m = (rad >= lo) & (rad < hi)
            out.append(fmt(f"  zero-shot r {lo}-{hi} mm", Yt[m], P[m]))
        return out
    cal = new[new.press.isin(presses[:k])]
    Xc, Yc = xy(cal)
    out = [f"{k} {SKIN} presses to calibrate"]
    off = (base.predict(Xc) - Yc).mean(0)
    out.append(fmt("offset", Yt, base.predict(Xt) - off))
    out.append(fmt("input gain (30 numbers)", Yt, InputGain(copy.deepcopy(base), Xc, Yc).predict(Xt)))
    out.append(fmt("fine-tune I's model", Yt, finetune(base, Xc, Yc).predict(Xt)))
    out.append(fmt(f"{SKIN} only", Yt, MLP().fit(Xc, Yc).predict(Xt)))
    return out


SKIN, RUNS = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else ("J", ["20261201_182255"])

if __name__ == "__main__":
    print(f"skin {SKIN}, runs {RUNS}; calibrate on the first k presses, test on presses after {CAL_MAX}")
    with ProcessPoolExecutor(len(KS) + 1) as ex:
        for out in ex.map(job, (0,) + KS):
            print("\n" + "\n".join(out), flush=True)
