"""Style model trained on PHYSICS-SIMULATED skins (ml/skin_sim.py) vs the random-map skins (Dec 5 2026).

Same model and test as ml/style_model.py (labeled context: k presses of the new skin with their true
x, y, force; test skin J, context = J's first k presses, scored on J's presses after 60).
Training skins:
  map      skin I's real data through a random per-chip 3x3 map (style_model.py, the current method)
  sim      random simulated skins only (no real skin data at all in training)
  sim+map  half and half
The probes only pressed to 1.0 mm, so everything here (training and the J test) uses steps with
depth <= 1.05 mm; the map baseline is rerun on the same steps for a fair comparison.
K is never touched.

Run: python ml/style_sim.py            (KINDS=map,sim,sim+map  STEPS=5000)
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch  # noqa: E402
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_test import fmt, I_RUNS  # noqa: E402
from loc_force import DATA, COLS, MIN_G, G_TO_N  # noqa: E402
from style_model import Style, random_map, predict, KS  # noqa: E402
from skin_sim import SkinSim, low_priority  # noqa: E402

DMAX = 1.05
SIM_LABS = ("sphere_d3", "sphere_d8")
J_RUNS = ["20261201_182255"]
CAL = 60


def load(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    return st[st.phase.isin(["load", "unload"]) & st.label.isin(SIM_LABS) & (st.depth_mm <= DMAX)].reset_index(drop=True)


def xy(s):
    return s[COLS].to_numpy(), np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est * G_TO_N])


def runs(rs):
    return pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i) for i, r in enumerate(rs)])


def train(kind, steps, seed=0):
    low_priority()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sim = SkinSim.load()
    I = runs(I_RUNS)
    Ireal = I[I.F_g_est >= MIN_G]
    X, Y = xy(Ireal); P = Ireal.press.to_numpy()
    mx, sx = X.mean(0), X.std(0) + 1e-9          # I's raw scale, as style_model.py
    my, sy = Y.mean(0), Y.std(0)
    sig = X.std(0)
    rows = {p: np.flatnonzero(P == p) for p in np.unique(P)}
    keys = np.array(list(rows))
    # press SCHEDULE for simulated skins: I's presses (where, which indenter, depth steps), any force
    sched = {p: g for p, g in I.groupby("press")}
    skeys = np.array(list(sched))
    m = Style(True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    nx = lambda a: torch.tensor((a - mx) / sx, dtype=torch.float32)
    ny = lambda a: torch.tensor((a - my) / sy, dtype=torch.float32)
    for step in range(steps):
        opt.zero_grad(); loss = 0
        for _ in range(8):
            k = int(rng.choice(KS))
            use_sim = kind == "sim" or (kind == "sim+map" and rng.random() < 0.5)
            if use_sim:
                sk = sim.skin(rng)
                ks = rng.permutation(skeys)[:k + 30]
                g = pd.concat([sched[p] for p in ks])
                dB, F = sim.press(sk, g.label.to_numpy(), g.off_x_mm.to_numpy(), g.off_y_mm.to_numpy(),
                                  g.depth_mm.to_numpy(), (g.phase == "unload").to_numpy(float), rng=rng)
                A, b = random_map(rng, 0.05, 0.02, 0.01)        # small chip-to-chip sensor differences
                Xs = dB @ A.T + b * sig
                Ys = np.column_stack([g.off_x_mm, g.off_y_mm, F * G_TO_N])
                ok = F >= MIN_G
                isc = g.press.isin(ks[:k]).to_numpy()
                c, q = ok & isc, ok & ~isc
                if c.sum() < 2 or q.sum() < 2:
                    continue
                loss = loss + ((m(nx(Xs[q]), nx(Xs[c]), ny(Ys[c])) - ny(Ys[q])) ** 2).mean() / 8
            else:
                A, b = random_map(rng, 0.15, 0.05, 0.03) if rng.random() > 0.1 else (np.eye(15), np.zeros(15))
                ks = rng.permutation(keys)
                ci = np.concatenate([rows[p] for p in ks[:k]]); qi = np.concatenate([rows[p] for p in ks[k:k + 30]])
                f = lambda i: nx(X[i] @ A.T + b * sig)
                loss = loss + ((m(f(qi), f(ci), ny(Y[ci])) - ny(Y[qi])) ** 2).mean() / 8
        loss.backward(); opt.step(); lr.step()
    m.norm = (mx, sx, my, sy)
    return m


def job(kind):
    kind, seed = (kind.split(":") + ["0"])[:2]
    m = train(kind, int(os.environ.get("STEPS", 5000)), seed=int(seed))
    torch.save(m.state_dict(), Path(__file__).parent / "out" / f"style_{kind}_s{seed}.pt")
    J = runs(J_RUNS); J = J[J.F_g_est >= MIN_G]
    pr = sorted(J.press.unique())
    Xt, Yt = xy(J[J.press.isin(pr[CAL:])])
    out = [f"-- trained on {kind} skins, seed {seed}"]
    for k in [k for k in KS if k <= CAL]:
        Xc, Yc = xy(J[J.press.isin(pr[:k])])
        out.append(fmt(f"J, {k} presses as context", Yt, predict(m, Xt, Xc, Yc)))
    return out


if __name__ == "__main__":
    kinds = os.environ.get("KINDS", "map,sim,sim+map").split(",")
    print(f"style model, train on {kinds}; test J {J_RUNS} (depth <= {DMAX}), presses after {CAL}")
    with ProcessPoolExecutor(len(kinds)) as ex:
        for out in ex.map(job, kinds):
            print("\n" + "\n".join(out), flush=True)
