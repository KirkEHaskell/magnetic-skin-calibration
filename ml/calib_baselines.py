"""Few-press calibration of a NEW skin copy: every simple method side by side (Dec 6 2026).

The question reviewers will ask first: "your style model is trained on random per-chip linear maps,
so why not just FIT a per-chip linear correction from the k presses directly?" This script answers it.

Base skin: a model trained on all of its data. New skin: k presses (its FIRST k, in time order) are
the calibration; scored on ALL its presses after CAL (same test set for every method).
Methods
  zero-shot        base model as is
  offset           + subtract the mean (x, y, F) error on the k presses
  input gain       base model frozen; scale+offset per channel learned through it (30 numbers)
  chip LS          PER-CHIP 3x3 + offset (60 numbers) by least squares: map the new skin's readings
                   onto what the BASE skin reads at the same press (a forward model of the base skin
                   predicts that from indenter, x, y, depth), ridge pull toward identity
  chip fit         the same 60 numbers learned end-to-end through the frozen base model on (x, y, F)
  fine-tune        whole base model retrained a little on the k presses
  style            meta-learned style model (style_model.py), trained on base data + random per-chip maps
  ceilings         own-skin model (2-fold over the test presses); chip LS fitted on all test presses

Pairs: I -> J (spheres d3/d8, the standard test), I75a -> I75b and I75b -> I75a (75A copies with
DIFFERENT magnet pole patterns; all 4 indenters; probes-era 1.0 mm depth). K is never touched.
Run: python ml/calib_baselines.py [PAIRS=I-J,I75a-I75b,I75b-I75a] [STYLE_STEPS=5000]
"""
import copy, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loc_force import DATA, COLS, MIN_G, G_TO_N, MLP  # noqa: E402
from transfer_test import fmt, finetune, InputGain  # noqa: E402
from style_model import Style, random_map  # noqa: E402
from response_model import features, fit as fit_net, predict as net_predict  # noqa: E402
from skin_sim import low_priority  # noqa: E402

CAL = 60
KS = (5, 10, 20, 60)
SPH = ("sphere_d3", "sphere_d8")
ALL4 = ("sphere_d3", "sphere_d5", "sphere_d8", "flat_d8")
PAIRS = {  # name: (base runs, max base presses, target runs, labels)
    "I-J": (("20261129_225853", "20261130_123719"), None, ("20261201_182255",), SPH),
    "I75a-I75b": (("20261205_192137",), None, ("20261206_000322",), ALL4),
    "I75b-I75a": (("20261206_000322",), 1200, ("20261205_192137",), ALL4),
}


def load(runs, labs, first=None):
    out = []
    for i, r in enumerate(runs):
        st = pd.read_csv(DATA / r / "steps.csv")
        if first:
            st = st[st.press <= first]
        s = st[st.phase.isin(["load", "unload"]) & st.label.isin(labs)].copy()
        s["press"] += 10000 * i
        out.append(s)
    return pd.concat(out).reset_index(drop=True)


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def fwd_feats(s):
    return features(s.label.to_numpy(), s.off_x_mm.to_numpy(), s.off_y_mm.to_numpy(), s.depth_mm.to_numpy(),
                    (s.phase == "unload").to_numpy(float))


def chip_ls(Xn, Yb, lam=0.1, lam_b=1.0):
    """per-chip affine map M (15x15 block diag) + b with Xn @ M.T + b ~ Yb; ridge toward identity and
    zero offset (a FREE offset overfits badly from 5 presses: J 5 presses 2.08 mm vs 0.96 with lam_b 1;
    lam/lam_b picked on J, Dec 6)."""
    M = np.zeros((15, 15)); b = np.zeros(15)
    for c in range(5):
        sl = slice(3 * c, 3 * c + 3)
        Xa = np.c_[Xn[:, sl], np.ones(len(Xn))]
        L = np.diag([lam * (Xn[:, sl] ** 2).sum() / 3] * 3 + [lam_b * len(Xn)])
        W0 = np.r_[np.eye(3), np.zeros((1, 3))]
        W = np.linalg.solve(Xa.T @ Xa + L, Xa.T @ Yb[:, sl] + L @ W0)
        M[sl, sl] = W[:3].T; b[sl] = W[3]
    return M, b


class ChipFit:
    """base model frozen; per-chip 3x3 + offset (60 numbers) learned on (x, y, F), L2 pull to identity."""
    def __init__(self, m, X, Y, epochs=800, reg=1e-2):
        self.m = m
        x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
        y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
        self.A = torch.zeros(5, 3, 3, requires_grad=True); self.b = torch.zeros(15, requires_grad=True)
        for p in m.net.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam([self.A, self.b], lr=1e-2)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((m.net(self.map(x)) - y) ** 2).mean() + reg * ((self.A ** 2).sum() + (self.b ** 2).sum())
            loss.backward(); opt.step()

    def map(self, x):
        v = x.view(-1, 5, 3)
        return (v + torch.einsum("cij,ncj->nci", self.A, v)).reshape(-1, 15) + self.b

    def predict(self, X):
        with torch.no_grad():
            x = torch.tensor((X - self.m.mx) / self.m.sx, dtype=torch.float32)
            return self.m.net(self.map(x)).numpy() * self.m.sy + self.m.my


def train_style(X, Y, P, steps, s_chip=0.15, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mx, sx = X.mean(0), X.std(0) + 1e-9; my, sy = Y.mean(0), Y.std(0); sig = X.std(0)
    rows = {p: np.flatnonzero(P == p) for p in np.unique(P)}; keys = np.array(list(rows))
    m = Style(True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad(); loss = 0
        for _ in range(8):
            A, b = random_map(rng, s_chip, 0.05, 0.03) if rng.random() > 0.1 else (np.eye(15), np.zeros(15))
            k = int(rng.choice((5, 10, 20, 60))); ks = rng.permutation(keys)
            ci = np.concatenate([rows[p] for p in ks[:k]]); qi = np.concatenate([rows[p] for p in ks[k:k + 30]])
            f = lambda i: torch.tensor(((X[i] @ A.T + b * sig) - mx) / sx, dtype=torch.float32)
            g = lambda i: torch.tensor((Y[i] - my) / sy, dtype=torch.float32)
            loss = loss + ((m(f(qi), f(ci), g(ci)) - g(qi)) ** 2).mean() / 8
        loss.backward(); opt.step(); sch.step()
    def pred(Xq, Xc, Yc):
        t = lambda a, mu, s: torch.tensor((a - mu) / s, dtype=torch.float32)
        with torch.no_grad():
            return m(t(Xq, mx, sx), t(Xc, mx, sx), t(Yc, my, sy)).numpy() * sy + my
    return pred


def job(name):
    low_priority()
    base_runs, first, tgt_runs, labs = PAIRS[name]
    B = load(base_runs, labs, first)
    Bf = B[B.F_g_est >= MIN_G]
    Xb, Yb = xy(Bf)
    base = MLP().fit(Xb, Yb)
    fwd = fit_net(fwd_feats(B), B[COLS].to_numpy(np.float32), steps=8000, glob=True)   # base skin: press -> 15 readings
    T = load(tgt_runs, labs); T = T[T.F_g_est >= MIN_G]
    pr = np.array(sorted(T.press.unique()))
    after = pr[CAL:]
    test = T[T.press.isin(after)]
    Xt, Yt = xy(test)
    # own-skin ceiling: 2-fold over the test presses (train on even, predict odd, and the reverse)
    ev = test.press.isin(after[0::2]).to_numpy(); Po = np.zeros_like(Yt)
    for a in (ev, ~ev):
        Po[~a] = MLP().fit(Xt[a], Yt[a]).predict(Xt[~a])
    lsfull = chip_ls(Xt, net_predict(fwd, fwd_feats(test)), 0.0, 0.0)
    out = [f"===== {name}: base {base_runs}{' first ' + str(first) if first else ''} -> new {tgt_runs},"
           f" {len(after)} test presses",
           fmt("own skin, 2-fold (ceiling)", Yt, Po),
           fmt("chip LS on ALL test (ceil.)", Yt, base.predict(Xt @ lsfull[0].T + lsfull[1])),
           fmt("zero-shot", Yt, base.predict(Xt))]
    sty = train_style(Xb, Yb, Bf.press.to_numpy(), int(os.environ.get("STYLE_STEPS", 5000)))
    for k in KS:
        C = T[T.press.isin(pr[:k])]; Xc, Yc = xy(C)
        out.append(f"-- {k} presses")
        out.append(fmt("offset", Yt, base.predict(Xt) - (base.predict(Xc) - Yc).mean(0)))
        out.append(fmt("input gain (30)", Yt, InputGain(copy.deepcopy(base), Xc, Yc).predict(Xt)))
        Yhat = net_predict(fwd, fwd_feats(C))
        M, b = chip_ls(Xc, Yhat)
        out.append(fmt("chip LS (60)", Yt, base.predict(Xt @ M.T + b)))
        out.append(fmt("chip fit (60)", Yt, ChipFit(copy.deepcopy(base), Xc, Yc).predict(Xt)))
        out.append(fmt("fine-tune", Yt, finetune(base, Xc, Yc).predict(Xt)))
        out.append(fmt("style model", Yt, sty(Xt, Xc, Yc)))
    return out


if __name__ == "__main__":
    names = os.environ.get("PAIRS", ",".join(PAIRS)).split(",")
    with ProcessPoolExecutor(len(names)) as ex:
        for out in ex.map(job, names):
            print("\n" + "\n".join(out), flush=True)
