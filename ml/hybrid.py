"""HYBRID calibration (Dec 6 2026): attention style model + refinement fitted on the same k presses.

The style model gives a good answer from few presses but does not improve with more; the simple
per-chip correction keeps improving. Try combining them (style model = ml/style_all.py, ENC=attn):
  style         attention style model alone
  + out fix     ridge affine correction of the model's OUTPUT (x, y, F), fitted on its errors on the
                k calibration presses (pulled toward identity, so 5 presses mostly fix an offset)
  + chip LS     per-chip 3x3 + offset on the INPUT first (calib_baselines.chip_ls: map the new skin's
                readings onto what the base skin reads at the same presses), then the style model
  + fine-tune   the style model's reader (decoder) retrained briefly on the k presses
Tests: J (base skin I, kind map) and I75b (base I75a, kind flip). Same scoring as style_all.py.
Run: python ml/hybrid.py            (SEED, STEPS env as style_all)
"""
import copy, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ["ENC"] = "attn"
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_all as sa  # noqa: E402
from calib_baselines import load as cb_load, fwd_feats, chip_ls, SPH  # noqa: E402
from response_model import fit as fit_net, predict as net_predict  # noqa: E402
from transfer_test import fmt  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

TESTS = {"J": ("map", sa.SKINS["I"]), "I75b": ("flip", sa.SKINS["I75a"])}


def out_fix(Pc, Yc, lam=1.0):
    """per output: y ~ a*p + b, ridge pulls a -> 1 (strength lam * n), b free."""
    P = np.zeros_like(Pc); W = []
    for j in range(3):
        A = np.c_[Pc[:, j], np.ones(len(Pc))]
        L = np.diag([lam * len(Pc) * Pc[:, j].var() + 1e-9, 1e-9])
        w = np.linalg.solve(A.T @ A + L, A.T @ Yc[:, j] + L @ np.r_[1.0, 0.0])
        W.append(w)
    return lambda Q: np.column_stack([Q[:, j] * W[j][0] + W[j][1] for j in range(3)])


def finetune(pred, Xc, Yc, R, steps=80, lr=3e-4):
    m = copy.deepcopy(pred.m); mx, sx, my, sy = pred.norm
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    xc, yc, r = T((Xc - mx) / sx), T((Yc - my) / sy), T(R / sa.R_SCALE)[None]
    opt = torch.optim.Adam(m.dec.parameters(), lr)
    m.train()
    for _ in range(steps):
        opt.zero_grad(); ((m(xc, xc, yc, r) - yc) ** 2).mean().backward(); opt.step()
    m.eval()
    def p(Xq, Xc2, Yc2, R2):
        with torch.no_grad():
            return m(T((Xq - mx) / sx), T((Xc2 - mx) / sx), T((Yc2 - my) / sy), T(R2 / sa.R_SCALE)[None]).numpy() * sy + my
    return p


def job(test):
    kind, base_runs = TESTS[test]
    pred = sa.train(kind, test, int(os.environ.get("STEPS", 5000)), seed=int(os.environ.get("SEED", 0)))
    B = cb_load(base_runs, SPH)
    fwd = fit_net(fwd_feats(B), B[COLS].to_numpy(np.float32), steps=8000, glob=True)
    s, rest = sa.load_run(sa.SKINS[test][0]); s = s[s.F_g_est >= MIN_G]
    pr = sorted(s.press.unique()); t = s[s.press.isin(pr[sa.CAL:])]
    xy = lambda d: (d[COLS].to_numpy(), np.column_stack([d.off_x_mm, d.off_y_mm, d.F_g_est * G_TO_N]))
    Xt, Yt = xy(t)
    out = [f"===== hybrid, test {test} (base {kind} model, attention, seed {os.environ.get('SEED', 0)})"]
    for k in (5, 10, 20, 60):
        c = s[s.press.isin(pr[:k])]; Xc, Yc = xy(c)
        out.append(f"-- {k} presses")
        P = pred(Xt, Xc, Yc, rest)
        out.append(fmt("style", Yt, P))
        fx = out_fix(pred(Xc, Xc, Yc, rest), Yc)
        out.append(fmt("style + out fix", Yt, fx(P)))
        M, b = chip_ls(Xc, net_predict(fwd, fwd_feats(c)))
        Xc2, Xt2 = Xc @ M.T + b, Xt @ M.T + b
        out.append(fmt("chip LS + style", Yt, pred(Xt2, Xc2, Yc, rest @ M.T)))
        out.append(fmt("style + fine-tune", Yt, finetune(pred, Xc, Yc, rest)(Xt, Xc, Yc, rest)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(job, list(TESTS)):
            print("\n" + "\n".join(o), flush=True)
