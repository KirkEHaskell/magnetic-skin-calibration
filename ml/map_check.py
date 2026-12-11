"""Can a simple mapping of J's signals into "I's signals" fix the transfer? (upper bound check)

I's model frozen. Fit a map on J's signals so I's model reads them right:
  diag      per channel scale + offset           (30 numbers)
  chip3x3   per chip 3x3 matrix + offset         (60 numbers)  = magnet stronger/tilted/off-center
  full      15x15 matrix + offset                (240 numbers) = chips also see neighbours' magnets
Fit on J presses 1-60, test on 61-120; and fit on all, test on all (best case, "oracle").
If chip3x3/full get close to I's own accuracy (~0.5 mm), random maps of that kind are the right
way to make synthetic skins for a style-vector model.

Run: python ml/map_check.py 20261201_182255
"""
import copy, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch  # noqa: E402
torch.set_num_threads(4)
from loc_force import MLP  # noqa: E402
from transfer_test import load, xy, fmt, I_RUNS  # noqa: E402


class Map:
    def __init__(self, m, kind, X, Y, epochs=1500, reg=1e-3):
        self.m, self.kind = m, kind
        for p in m.net.parameters():
            p.requires_grad_(False)
        x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
        y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
        n = X.shape[1]
        self.W = torch.zeros(n, n, requires_grad=True)  # residual: x' = x (I + W) + b
        self.b = torch.zeros(n, requires_grad=True)
        mask = torch.zeros(n, n)
        if kind == "diag":
            mask = torch.eye(n)
        elif kind == "chip3x3":
            for c in range(n // 3):
                mask[3 * c:3 * c + 3, 3 * c:3 * c + 3] = 1
        else:
            mask[:] = 1
        self.mask = mask
        opt = torch.optim.Adam([self.W, self.b], lr=3e-3)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((self.f(x) - y) ** 2).mean() + reg * ((self.W * mask) ** 2).sum() + reg * (self.b ** 2).sum()
            loss.backward(); opt.step()

    def f(self, x):
        return self.m.net(x + x @ (self.W * self.mask) + self.b)

    def predict(self, X):
        with torch.no_grad():
            return self.f(torch.tensor((X - self.m.mx) / self.m.sx, dtype=torch.float32)).numpy() * self.m.sy + self.m.my


def job(kind):
    base = MLP().fit(*xy(pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i)
                                    for i, r in enumerate(I_RUNS)])))
    new = load(RUN)
    pr = sorted(new.press.unique())
    Xc, Yc = xy(new[new.press.isin(pr[:60])]); Xt, Yt = xy(new[new.press.isin(pr[60:])]); Xa, Ya = xy(new)
    if kind == "none":
        return [fmt("I's model as is (test 61-120)", Yt, base.predict(Xt))]
    return [fmt(f"{kind}: fit 1-60, test 61-120", Yt, Map(copy.deepcopy(base), kind, Xc, Yc).predict(Xt)),
            fmt(f"{kind}: fit all, test all", Ya, Map(copy.deepcopy(base), kind, Xa, Ya).predict(Xa))]


RUN = sys.argv[1] if len(sys.argv) > 1 else "20261201_182255"
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for out in ex.map(job, ["none", "diag", "chip3x3", "full"]):
            print("\n".join(out), flush=True)
