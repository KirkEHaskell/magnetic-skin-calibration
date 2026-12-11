"""Two-model "style vector" calibration (a conditional neural process).

  encoder:  a few presses of a skin  ->  style vector z (what this skin's magnets are like)
  decoder:  (signal, z)              ->  (x, y, force)

Training uses SYNTHETIC skins: skin I's data with a random per-chip 3x3 map (+ small offset and a
little cross-talk) applied to every signal, the kind of map that turns J into I (ml/map_check.py:
a per-chip 3x3 map fitted on J reads J at 0.62 mm / 23 g through I's model). Each training episode
makes a new random skin, shows the encoder k of its presses, and scores the decoder on other presses
of that skin. The encoder never sees J (or K) while training.

Two encoders:
  labeled    context = presses with their true x, y, force (a calibration rig / known pokes)
  unlabeled  context = only the signals (any presses, no rig) -> self-calibration

Test: real skin J. Context = J's first k presses, scored on J's presses after 60.
Run: python ml/style_model.py J 20261201_182255 [...]
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
from torch import nn  # noqa: E402
torch.set_num_threads(3)
from transfer_test import load, xy, fmt, I_RUNS  # noqa: E402

KS = (5, 10, 20, 60)
CAL = int(os.environ.get("CAL", 60))  # real skin: context from the first k <= CAL presses, test after CAL
I_HOLD = 100           # I presses held out to check the model still reads I itself


def i_data():
    d = pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(I_RUNS)])
    X, Y = xy(d)
    return X, Y, d.press.to_numpy()


class Style(nn.Module):
    def __init__(self, labeled, zdim=32, h=128):
        super().__init__()
        self.labeled = labeled
        self.enc = nn.Sequential(nn.Linear(15 + 3 * labeled, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.post = nn.Sequential(nn.SiLU(), nn.Linear(2 * h, zdim))
        self.dec = nn.Sequential(nn.Linear(15 + zdim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))

    def z(self, xc, yc):
        e = self.enc(torch.cat([xc, yc], 1) if self.labeled else xc)
        return self.post(torch.cat([e.mean(0), e.max(0).values]))   # set summary

    def forward(self, xq, xc, yc):
        z = self.z(xc, yc)
        return self.dec(torch.cat([xq, z.expand(len(xq), -1)], 1))


def random_map(rng, s_chip, s_off, s_cross):
    A = np.eye(15) + rng.normal(0, s_cross, (15, 15))
    for c in range(5):
        A[3 * c:3 * c + 3, 3 * c:3 * c + 3] = np.eye(3) * np.exp(rng.normal(0, s_chip)) + rng.normal(0, s_chip, (3, 3))
    return A, rng.normal(0, s_off, 15)


def train(labeled, s_chip, steps=int(os.environ.get("STEPS", 5000)), seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    X, Y, P = i_data()
    ups = np.unique(P); hold = rng.permutation(ups)[:I_HOLD]
    tr = ~np.isin(P, hold)
    X, Y, P = X[tr], Y[tr], P[tr]
    mx, sx = X.mean(0), X.std(0) + 1e-9          # fixed normalisation (I's raw scale)
    my, sy = Y.mean(0), Y.std(0)
    rows = {p: np.flatnonzero(P == p) for p in np.unique(P)}
    keys = np.array(list(rows))
    sig = X.std(0)
    m = Style(labeled)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        opt.zero_grad(); loss = 0
        for _ in range(8):  # 8 synthetic skins per step
            A, b = random_map(rng, s_chip, 0.05, 0.03) if rng.random() > 0.1 else (np.eye(15), np.zeros(15))
            k = int(rng.choice(KS))
            ks = rng.permutation(keys)
            ci = np.concatenate([rows[p] for p in ks[:k]])
            qi = np.concatenate([rows[p] for p in ks[k:k + 30]])
            f = lambda i: torch.tensor(((X[i] @ A.T + b * sig) - mx) / sx, dtype=torch.float32)
            g = lambda i: torch.tensor((Y[i] - my) / sy, dtype=torch.float32)
            loss = loss + ((m(f(qi), f(ci), g(ci)) - g(qi)) ** 2).mean() / 8
        loss.backward(); opt.step(); sched.step()
    m.norm = (mx, sx, my, sy); m.hold = hold
    return m


def predict(m, Xq, Xc, Yc):
    mx, sx, my, sy = m.norm
    t = lambda a, mu, s: torch.tensor((a - mu) / s, dtype=torch.float32)
    with torch.no_grad():
        return m(t(Xq, mx, sx), t(Xc, mx, sx), t(Yc, my, sy)).numpy() * sy + my


def job(cfg):
    labeled, s_chip = cfg
    m = train(labeled, s_chip)
    tag = f"{'labeled' if labeled else 'UNLABELED'} context, synthetic spread {s_chip}"
    out = [f"-- {tag}"]
    X, Y, P = i_data()
    h = np.isin(P, m.hold); hp = np.unique(P[h])
    c = np.isin(P, hp[:20]); q = h & ~c
    out.append(fmt("I itself (held out), 20 ctx", Y[q], predict(m, X[q], X[c], Y[c])))
    new = pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(RUNS)])
    pr = sorted(new.press.unique())
    Xt, Yt = xy(new[new.press.isin(pr[CAL:])])
    for k in [k for k in KS if k <= CAL]:
        Xc, Yc = xy(new[new.press.isin(pr[:k])])
        out.append(fmt(f"{SKIN}, {k} presses as context", Yt, predict(m, Xt, Xc, Yc)))
    return out


SKIN, RUNS = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else ("J", ["20261201_182255"])
CFGS = ([(c[0] == "L", float(c[1:])) for c in os.environ["CFGS"].split(",")] if os.environ.get("CFGS")
        else [(True, 0.15), (True, 0.3), (False, 0.15), (False, 0.3)])

if __name__ == "__main__":
    print(f"style model; real test skin {SKIN} {RUNS}, scored on presses after {CAL}")
    with ProcessPoolExecutor(len(CFGS)) as ex:
        for out in ex.map(job, CFGS):
            print("\n" + "\n".join(out), flush=True)
