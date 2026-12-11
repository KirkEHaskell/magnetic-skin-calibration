"""Single-magnet RESPONSE MODELS from the probe skins (Dec 5 2026), for synthetic-skin generation.

A response model answers: a press (indenter, contact point RELATIVE TO THE MAGNET, depth, load or
unload) -> the field change on all 15 channels, for a magnet of unit strength.

  site models:  one per magnet site (C, R, L, F, N), each from its own probe. (Pooling the four
                edge probes by 90-degree rotation was tried first and failed: the lattice is not
                90-degree symmetric and copies differ, see the CROSS-SITE check.)
  force model:  force vs (indenter, contact point in the SKIN frame, depth, phase), all probes
                pooled (same printed structure; stiffness depends on where you press the skin).

Frames (verified Dec 5): chip coords rgt=+x, far=+y. Contact point in chip coords = (-off_x, +off_y).
The streamed field X/Y/Z are in the same chip frame (P_R gives X_ctr < 0, P_F gives Y_ctr < 0).
Strength: each probe's dB is divided by its own rest |Bz| on its own chip, divided by the mean
over probes, so the models are for an "average" magnet; the generator multiplies a strength back on.

Checks printed:
  held-out presses of each probe (15%): relative error (kNN on the same center split: 8.7%)
  cross-site: each edge probe predicted by another site's model moved onto it, after one fitted
  gain: how much sites/copies differ beyond overall gain

Run:  python ml/response_model.py            (trains, checks, saves ml/out/response_models.pt)
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "6")
import torch  # noqa: E402
from torch import nn  # noqa: E402
torch.set_num_threads(6)

DATA = Path(__file__).resolve().parents[1] / "data" / "collect"
OUT = Path(__file__).resolve().parent / "out"
CH = ["ctr", "rgt", "lft", "far", "near"]
CHIP_XY = {"ctr": (0, 0), "rgt": (7, 0), "lft": (-7, 0), "far": (0, 7), "near": (0, -7)}
COLS = [f"{a}_{c}_mT" for c in CH for a in "XYZ"]
DC = ["d" + c for c in COLS]
LABS = ["sphere_d3", "sphere_d5", "sphere_d8", "flat_d8"]
PROBES = {  # site: (run, max press used)   P_C: first 2380 presses, before the late-morning drift
    "ctr": ("20261205_010440", 2380), "rgt": ("20261204_210429", None), "lft": ("20261204_181120", None),
    "far": ("20261204_225647", None), "near": ("20261205_153812", None)}
DROP = {"20261204_181120": [233]}
ANGLE = {"ctr": 0, "rgt": 0, "far": 90, "lft": 180, "near": 270}   # site angle, degrees CCW from +x


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def chip_perm(deg):
    """perm[j] = index of the ORIGINAL chip that lands on canonical chip j after rotating by deg."""
    R = rot(deg); out = []
    for c in CH:
        for o in CH:
            if np.allclose(R @ np.array(CHIP_XY[o]), CHIP_XY[c], atol=1e-6):
                out.append(CH.index(o))
    return out


def rotate_fields(dB, deg):
    """dB (n, 15) in board frame -> the same physical situation rotated by deg about z."""
    R = rot(deg); perm = chip_perm(deg)
    v = dB.reshape(-1, 5, 3)
    xy = v[:, :, :2] @ R.T
    v2 = np.concatenate([xy, v[:, :, 2:]], 2)
    return v2[:, perm, :].reshape(-1, 15)


def load_probe(site):
    run, first = PROBES[site]
    st = pd.read_csv(DATA / run / "steps.csv")
    st = st[~st.press.isin(DROP.get(run, []))]
    if first:
        st = st[st.press <= first]
    rest = st[st.phase == "baseline"][f"Z_{site}_mT"].mean()
    s = st[st.phase.isin(["load", "unload"]) & st.label.isin(LABS)].copy()
    s["cx"], s["cy"] = -s.off_x_mm, s.off_y_mm          # contact point, chip coords
    s["unl"] = (s.phase == "unload").astype(float)
    return s, rest


def features(lab, x, y, depth, unl):
    oh = np.stack([(lab == l).astype(float) for l in LABS], 1)
    return np.column_stack([x / 7.0, y / 7.0, depth, unl, oh]).astype(np.float32)


class Net(nn.Module):
    def __init__(self, nin, nout, h=192):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nin, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                               nn.Linear(h, h), nn.SiLU(), nn.Linear(h, nout))

    def forward(self, x):
        return self.f(x)


def fit(X, Y, steps=6000, seed=0, lr=2e-3, glob=False):
    torch.manual_seed(seed)
    X, Y = torch.tensor(X), torch.tensor(Y, dtype=torch.float32)
    sc = Y.std() if glob else Y.std(0).clamp_min(1e-3)
    m = Net(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(X), (1024,))
        loss = (((m(X[i]) - Y[i]) / sc) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


def predict(m, X):
    with torch.no_grad():
        return m(torch.tensor(X)).numpy()


def rel_err(P, Q):
    return np.sqrt(((P - Q) ** 2).mean()) / np.sqrt((Q ** 2).mean())


def canon(s, site, strength):
    """rotate a probe's presses into the canonical frame (edge magnet at +x)."""
    R = rot(-ANGLE[site])
    p = np.column_stack([s.cx, s.cy]) @ R.T
    dB = rotate_fields(s[DC].to_numpy(), -ANGLE[site]) / strength
    return features(s.label.to_numpy(), p[:, 0], p[:, 1], s.depth_mm.to_numpy(), s.unl.to_numpy()), dB


def split(s, frac=0.15, seed=1):
    pr = s.press.unique(); rng = np.random.default_rng(seed)
    test = set(rng.choice(pr, int(len(pr) * frac), replace=False))
    t = s.press.isin(test).to_numpy()
    return ~t, t


def score_mask(s):
    return ((s.phase == "load") & (s.depth_mm >= 0.3)).to_numpy()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = {c: load_probe(c) for c in CH}
    rests = {c: abs(r) for c, (_, r) in data.items()}
    mean_rest = np.mean(list(rests.values()))
    strength = {c: rests[c] / mean_rest for c in CH}
    print("probe strength (own-chip rest |Bz| / mean):", {c: round(v, 3) for c, v in strength.items()})
    print("chip permutations:", {d: [CH[i] for i in chip_perm(d)] for d in (90, 180, 270)})

    # ---- one model per magnet site (Dec 5: 90-degree pooling FAILED. Center model with rotation
    # augmentation 23% vs 6.9% without; edge leave-one-out gains 0.66..1.80. The lattice is not
    # 90-degree symmetric and copies differ a lot, so every site keeps its own model.)
    models, held = {}, {}
    for c in CH:
        s, _ = data[c]; tr, te = split(s)
        X, Y = canon(s, "rgt", strength[c])          # angle 0: no rotation, just features + strength
        models[c] = fit(X[tr], Y[tr], steps=20000, glob=True)
        k = te & score_mask(s)
        held[c] = rel_err(predict(models[c], X[k]), Y[k])
        print(f"   site {c:4s} model: {tr.sum():6d} train steps, held-out presses rel.err {held[c]*100:5.1f}%")
    # how different are the sites? predict each probe with every other site's model, moved onto its
    # site (rotation for the outer ones; only the best overall gain is fitted)
    print("CROSS-SITE (site model rotated onto another site; best gain, rel.err after gain):")
    for c in ["rgt", "far", "lft", "near"]:
        s, _ = data[c]; k = score_mask(s)
        Xc, Yc = canon(s, c, strength[c])
        row = []
        for o in ["rgt", "far", "lft", "near"]:
            if o == c:
                continue
            # bring c's presses into o's frame, predict with o's model, rotate the answer back
            R = rot(ANGLE[o] - ANGLE[c]); p = np.column_stack([s.cx, s.cy]) @ R.T
            Xo = features(s.label.to_numpy(), p[:, 0], p[:, 1], s.depth_mm.to_numpy(), s.unl.to_numpy())
            P = rotate_fields(predict(models[o], Xo[k]), ANGLE[c] - ANGLE[o])
            Q = s[DC].to_numpy()[k] / strength[c]
            g = (P * Q).sum() / (P * P).sum()
            row.append(f"{o}: gain {g:.2f} err {rel_err(g * P, Q) * 100:3.0f}%")
        print(f"   {c:4s} from " + ", ".join(row))

    # ---- force model in the skin frame, all probes pooled
    Fx, Fy = [], []
    for c in CH:
        s, _ = data[c]
        Fx.append(features(s.label.to_numpy(), s.cx.to_numpy(), s.cy.to_numpy(), s.depth_mm.to_numpy(), s.unl.to_numpy()))
        Fy.append(s.F_g_est.to_numpy()[:, None].astype(np.float32))
    allX, allF = np.vstack(Fx), np.vstack(Fy)
    rng = np.random.default_rng(2); te = rng.random(len(allX)) < 0.15
    mF = fit(allX[~te], allF[~te], steps=4000)
    e = predict(mF, allX[te])[:, 0] - allF[te, 0]
    print(f"\nFORCE model (skin frame, 5 probes pooled): held-out RMS {np.sqrt((e**2).mean()):.1f} g"
          f" (force spread {allF[te].std():.0f} g; includes copy-to-copy stiffness differences)")

    torch.save(dict(sites={c: m.state_dict() for c, m in models.items()}, held_out=held, force=mF.state_dict(), labs=LABS,
                    strength=strength, mean_rest=mean_rest, nin=allX.shape[1]), OUT / "response_models.pt")
    print("saved", OUT / "response_models.pt")
