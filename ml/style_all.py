"""Style model v2: REST FIELD as free context, POLE FLIPS, and training on EVERYTHING (Dec 6 2026).

Same idea as style_model.py (a few labeled presses of a new skin -> style vector z -> read the skin),
plus:
  rest    the skin's resting field (15 readings before any press) goes to the encoder and decoder.
          It costs no presses and shows every magnet's pole and roughly where it sits, so k = 0
          ("rest only, no presses") is also scored.
  flips   synthetic skins get flipped magnets: real data -> random per-chip sign flips (approximate:
          a chip mostly sees its own magnet); simulated skins -> exact per-magnet pole flips.
  sim     physics-simulated skins (ml/skin_sim.py): 95A, and "75A" = motion x2.7, force x0.37
          (measured Dec 6: at the same depth 75A gives ~2.6x the signal and ~0.38x the force).
  all     every real skin except the test one (leave-one-skin-out) + sim.
Training skins always also get a random per-chip 3x3 map (style_model.py's synthetic skins).
Common footing: spheres d3 + d8, depth <= 1.05 mm, force >= MIN_G. K is NEVER used.

Test: context = the test skin's first k presses (time order), scored on its presses after 60.
Run:  python ml/style_all.py                    RUNS="map:J,rest:J,..." STEPS=5000
      config = <kind>:<test skin>, kinds: map rest flip sim all
      ENC=attn   attention encoder (AttnStyle) instead of the averaging one (Style)
      SHIFT=0.3  random x/y label shift per training skin (rig alignment differs run to run)
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch  # noqa: E402
from torch import nn  # noqa: E402
torch.set_num_threads(2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loc_force import DATA, COLS, MIN_G, G_TO_N  # noqa: E402
from transfer_test import fmt  # noqa: E402
from style_model import random_map  # noqa: E402
from skin_sim import SkinSim, low_priority  # noqa: E402

RAW = [c[1:] for c in COLS]                    # X_ctr_mT ... (resting field columns)
LABS = ("sphere_d3", "sphere_d8")
DMAX, CAL = 1.05, 60
KS = (0, 5, 10, 20, 60)
# Dec 10: KS_ALL=1 trains with every k (fixes the k = 1-3 blind spot); evaluation loops still use KS
KS_TRAIN = (0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30, 40, 60) if os.environ.get("KS_ALL") else KS
SKINS = {  # name: runs (test context/scoring uses the FIRST run listed)
    "I": ("20261129_225853", "20261130_123719"),
    "J": ("20261201_182255", "20261201_200500", "20261201_192429", "20261201_232737"),
    "I75a": ("20261205_192137",),
    "I75b": ("20261206_000322",),
}
BASE = {"J": ["I"], "I": ["J"], "I75b": ["I75a"], "I75a": ["I75b"]}   # single base skin for map/rest/flip/sim
MAX_PRESSES = 1500           # per real training skin (I75b has 4208)
STIFF_75A = 0.37
R_SCALE = 6.0                # mT, rest field normalisation
SHIFT = float(os.environ.get("SHIFT", 0))   # mm sd of a random label shift per training skin (alignment)


def load_run(run):
    st = pd.read_csv(DATA / run / "steps.csv")
    rest = st[st.phase == "baseline"][RAW].mean().to_numpy()
    s = st[st.phase.isin(["load", "unload"]) & st.label.isin(LABS) & (st.depth_mm <= DMAX)].reset_index(drop=True)
    return s, rest


class Real:
    """one real skin: steps (F >= MIN_G) with per-step rest field (of its run)."""
    def __init__(self, name, max_presses=None, drop_pos=None):
        parts = []
        for i, r in enumerate(SKINS[name]):
            s, rest = load_run(r)
            s = s[s.F_g_est >= MIN_G].copy(); s["press"] += 10000 * i
            if drop_pos and json.load(open(DATA / r / "session.json")).get("sheet") == "CORE 1":
                s = s[~s.pos.isin(drop_pos)]      # e.g. CORE 1 copy #11 (~0.5 mm off, Dec 7)
            s[[f"r{j}" for j in range(15)]] = rest
            parts.append(s)
        d = pd.concat(parts)
        if max_presses:
            keep = np.random.default_rng(0).permutation(d.press.unique())[:max_presses]
            d = d[d.press.isin(keep)]
        self.d = d.reset_index(drop=True)
        self.X = self.d[COLS].to_numpy(); self.R = self.d[[f"r{j}" for j in range(15)]].to_numpy()
        self.Y = np.column_stack([self.d.off_x_mm, self.d.off_y_mm, self.d.F_g_est * G_TO_N])
        P = self.d.press.to_numpy()
        self.rows = {p: np.flatnonzero(P == p) for p in np.unique(P)}
        self.keys = np.array(list(self.rows))


class Style(nn.Module):
    def __init__(self, use_rest, zdim=32, h=160):
        super().__init__()
        self.use_rest = use_rest; r = 15 * use_rest
        self.enc = nn.Sequential(nn.Linear(18 + r, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.post = nn.Sequential(nn.SiLU(), nn.Linear(2 * h, zdim))
        self.dec = nn.Sequential(nn.Linear(15 + zdim + r, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))
        self.h = h

    def forward(self, xq, xc, yc, rest):
        if len(xc):
            inp = torch.cat([xc, yc] + ([rest.expand(len(xc), -1)] if self.use_rest else []), 1)
            e = self.enc(inp); z = self.post(torch.cat([e.mean(0), e.max(0).values]))
        else:
            z = self.post(torch.zeros(2 * self.h))
        parts = [xq, z.expand(len(xq), -1)] + ([rest.expand(len(xq), -1)] if self.use_rest else [])
        return self.dec(torch.cat(parts, 1))


MAX_TOK = 320   # context steps given to the attention encoder (evenly subsampled if more)


class AttnStyle(nn.Module):
    """Attentive version (Dec 6): context steps are TOKENS that attend to each other (2 transformer
    layers), so presses are compared with each other instead of only averaged; every query step then
    cross-attends to the context (look up the calibration presses most like it) and also gets a
    pooled global style vector. k = 0 (rest only): no tokens, zeros."""
    def __init__(self, use_rest, d=128, zdim=32, h=160):
        super().__init__()
        self.use_rest = use_rest; r = 15 * use_rest; self.d = d; self.zdim = zdim
        self.tok = nn.Sequential(nn.Linear(18 + r, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.sa = nn.TransformerEncoder(layer, 2)
        self.glob = nn.Linear(d, zdim)
        self.qe = nn.Sequential(nn.Linear(15 + r, d), nn.SiLU(), nn.Linear(d, d))
        self.ca = nn.MultiheadAttention(d, 4, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(15 + zdim + d + r, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                 nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3))

    def forward(self, xq, xc, yc, rest):
        R = [rest.expand(len(xq), -1)] if self.use_rest else []
        if len(xc):
            if len(xc) > MAX_TOK:
                i = torch.linspace(0, len(xc) - 1, MAX_TOK).long(); xc, yc = xc[i], yc[i]
            t = self.tok(torch.cat([xc, yc] + ([rest.expand(len(xc), -1)] if self.use_rest else []), 1))
            e = self.sa(t[None])                                   # (1, n, d)
            z = self.glob(e[0].mean(0))
            q = self.qe(torch.cat([xq] + R, 1))[None]
            c = self.ca(q, e, e, need_weights=False)[0][0]
        else:
            z = torch.zeros(self.zdim); c = torch.zeros(len(xq), self.d)
        return self.dec(torch.cat([xq, z.expand(len(xq), -1), c] + R, 1))


def chip_flip(rng, p):
    s = np.where(rng.random(5) < p, -1.0, 1.0)
    return np.repeat(s, 3)


def ctx_label_mask(Yc, my, ctx_labels):
    """unlabeled calibration (Dec 7): 'none' hides x, y, F of the context presses (set to the mean),
    'force' hides x, y only. The model then sees only the readings (and force)."""
    if ctx_labels == "all" or not len(Yc):
        return Yc
    Yc = Yc.copy(); Yc[:, :2] = my[:2]
    if ctx_labels == "none":
        Yc[:, 2] = my[2]
    return Yc


def train(kind, test, steps, seed=0, names=None, use_sim=None, p_flip=None, use_rest=None, enc=None,
          width=128, sim_frac=0.5, sim_kw=None, ctx_labels="all", loss_kind="mse", drop_pos=None):
    """kind sets the defaults; the keyword overrides (Dec 6, ml/bench.py ablations / scaling curve) replace
    single parts: names = real training skins ([] = simulated skins only), use_sim, p_flip, use_rest,
    enc ('attn' or 'mean'; default from the ENC env). Dec 7 overnight: width (attention d), sim_frac (share
    of simulated episodes), sim_kw (SkinSim.skin randomization ranges), ctx_labels (all/force/none),
    loss_kind (mse/huber), drop_pos (CORE 1 sheet positions left out of the real training data)."""
    low_priority()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if names is None:
        names = [n for n in SKINS if n != test] if kind == "all" else BASE[test]
    reals = [Real(n, MAX_PRESSES, drop_pos) for n in names]
    norm_src = reals or [Real("I75b", MAX_PRESSES), Real("I", MAX_PRESSES)]   # sim-only: scale from real skins
    allX = np.vstack([r.X for r in norm_src]); allY = np.vstack([r.Y for r in norm_src])
    mx, sx = np.zeros(15), allX.std(0) + 1e-9          # zero-centred: a sign flip stays a sign flip
    my, sy = allY.mean(0), allY.std(0)
    use_rest = (kind != "map") if use_rest is None else use_rest
    p_flip = (0.3 if kind in ("flip", "sim", "all") else 0.0) if p_flip is None else p_flip
    use_sim = kind in ("sim", "all") if use_sim is None else use_sim
    if not reals and not use_sim:
        raise ValueError("no real skins and no sim: nothing to train on")
    enc = enc or ("attn" if os.environ.get("ENC") == "attn" else "mean")
    sim = SkinSim.load() if use_sim else None
    sched = pd.concat([load_run(r)[0].assign(press=lambda d, i=i: d.press + 10000 * i)
                       for i, r in enumerate(SKINS["I75b"][:1] + SKINS["I"][:1])]) if use_sim else None
    if use_sim:
        sp = {p: g for p, g in sched.groupby("press")}; skeys = np.array(list(sp))
    m = AttnStyle(use_rest, d=width) if enc == "attn" else Style(use_rest)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad(); loss = 0
        for _ in range(8):
            k = int(rng.choice(KS_TRAIN))
            if use_sim and (not reals or rng.random() < sim_frac):
                sk = sim.skin(rng, p_flip=p_flip, **(sim_kw or {}))
                if rng.random() < 0.5:
                    sk["stiff"] *= STIFF_75A
                ks = rng.permutation(skeys)[:k + 30]
                g = pd.concat([sp[p] for p in ks])
                dB, F = sim.press(sk, g.label.to_numpy(), g.off_x_mm.to_numpy(), g.off_y_mm.to_numpy(),
                                  g.depth_mm.to_numpy(), (g.phase == "unload").to_numpy(float), rng=rng)
                A, b = random_map(rng, 0.05, 0.02, 0.01)
                X = dB @ A.T + b * sx; R = sim.rest(sk) @ A.T + rng.normal(0, 0.03, 15)
                Y = np.column_stack([g.off_x_mm, g.off_y_mm, F * G_TO_N])
                ok = F >= MIN_G; isc = g.press.isin(ks[:k]).to_numpy()
                ci, qi = np.flatnonzero(ok & isc), np.flatnonzero(ok & ~isc)
                Xc, Yc, Xq, Yq = X[ci], Y[ci], X[qi], Y[qi]
            else:
                r = reals[rng.integers(len(reals))]
                A, b = random_map(rng, 0.15, 0.05, 0.03) if rng.random() > 0.1 else (np.eye(15), np.zeros(15))
                fl = chip_flip(rng, p_flip / 2)
                ks = rng.permutation(r.keys)
                k = min(k, len(ks) - 10)      # small skins (36-72 presses): keep >= 10 query presses
                ci = np.concatenate([r.rows[p] for p in ks[:k]]) if k else np.array([], int)
                qi = np.concatenate([r.rows[p] for p in ks[k:k + 30]])
                f = lambda i: (r.X[i] @ A.T + b * sx) * fl
                Xc, Yc, Xq, Yq = f(ci), r.Y[ci], f(qi), r.Y[qi]
                R = (r.R[qi[0]] @ A.T) * fl
            if SHIFT > 0:    # rig alignment differs run to run: same random x/y shift on context + query labels
                sh = np.r_[rng.normal(0, SHIFT, 2), 0.0]
                Yc, Yq = Yc + sh, Yq + sh
            if len(qi) < 2:
                continue
            Yc = ctx_label_mask(Yc, my, ctx_labels)
            out = m(T((Xq - mx) / sx), T((Xc - mx) / sx), T((Yc - my) / sy), T(R / R_SCALE)[None])
            if loss_kind == "huber":
                loss = loss + nn.functional.huber_loss(out, T((Yq - my) / sy), delta=0.3) / 8
            else:
                loss = loss + ((out - T((Yq - my) / sy)) ** 2).mean() / 8
        loss.backward(); opt.step(); sch.step()
    m.eval()
    def pred(Xq, Xc, Yc, R):
        with torch.no_grad():
            return m(T((Xq - mx) / sx), T((Xc - mx) / sx), T((Yc - my) / sy), T(R / R_SCALE)[None]).numpy() * sy + my
    pred.m, pred.norm = m, (mx, sx, my, sy)
    return pred


def job(cfg):
    kind, test = cfg.split(":")
    pred = train(kind, test, int(os.environ.get("STEPS", 5000)), seed=int(os.environ.get("SEED", 0)))
    s, rest = load_run(SKINS[test][0]); s = s[s.F_g_est >= MIN_G]
    pr = sorted(s.press.unique())
    t = s[s.press.isin(pr[CAL:])]
    Xt = t[COLS].to_numpy(); Yt = np.column_stack([t.off_x_mm, t.off_y_mm, t.F_g_est * G_TO_N])
    out = [f"-- {kind:5s} [{os.environ.get('ENC', 'mean')} seed {os.environ.get('SEED', 0)}] -> test {test} ({SKINS[test][0]}, {len(pr) - CAL} test presses)"]
    for k in KS:
        if k == 0 and kind == "map":
            continue
        c = s[s.press.isin(pr[:k])]
        Xc = c[COLS].to_numpy(); Yc = np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
        out.append(fmt(f"{test}, {k} presses{' (rest only)' if k == 0 else ''}", Yt, pred(Xt, Xc, Yc, rest)))
    return out


if __name__ == "__main__":
    cfgs = os.environ.get("RUNS", "map:J,rest:J,flip:J,sim:J,map:I75b,rest:I75b,flip:I75b,sim:I75b").split(",")
    print(f"style v2; configs {cfgs}; spheres d3/d8, depth <= {DMAX}; test presses after {CAL}")
    with ProcessPoolExecutor(min(len(cfgs), int(os.environ.get("PAR", 4)))) as ex:
        for out in ex.map(job, cfgs):
            print("\n" + "\n".join(out), flush=True)
