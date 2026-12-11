"""How much (and how) to fine-tune the attention style model on the k calibration presses (Dec 6 2026).

ml/hybrid.py: a full decoder fine-tune (80 steps, lr 3e-4) overfits at 5 presses (J 0.62 -> 1.09 mm,
I75b 1.30 -> 1.70) but helps a very different copy with many presses (I75b 60 presses 1.27 -> 0.71).
Here: gentler variants.
  none            the style model alone
  light           decoder, 20 steps, lr 1e-4, L2 pull to the original weights
  medium          decoder, 60 steps, lr 2e-4, L2 pull
  last layer      only the decoder's last layer, 80 steps, lr 3e-4
  scaled          decoder, steps = 3 x presses (15 / 30 / 60 / 180), lr 2e-4, L2 pull
Trained style models are saved to ml/out/attn_<test>_s<seed>.pt and reused.
Run: python ml/ft_test.py
"""
import copy, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ["ENC"] = "attn"
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_all as sa  # noqa: E402
from transfer_test import fmt  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

TESTS = {"J": "map", "I75b": "flip"}
OUT = Path(__file__).parent / "out"
T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731


def get_model(test, seed=0):
    kind = TESTS[test]; f = OUT / f"attn_{test}_s{seed}.pt"
    if f.exists():
        d = torch.load(f, weights_only=False)
        m = sa.AttnStyle(d["kind"] != "map"); m.load_state_dict(d["state"]); m.eval()
        return m, d["norm"]
    pred = sa.train(kind, test, int(os.environ.get("STEPS", 5000)), seed=seed)
    torch.save(dict(state=pred.m.state_dict(), norm=pred.norm, kind=kind), f)
    return pred.m, pred.norm


def predict(m, norm, Xq, Xc, Yc, R):
    mx, sx, my, sy = norm
    with torch.no_grad():
        return m(T((Xq - mx) / sx), T((Xc - mx) / sx), T((Yc - my) / sy), T(R / sa.R_SCALE)[None]).numpy() * sy + my


def finetune(m0, norm, Xc, Yc, R, steps, lr, l2=0.0, last_only=False):
    m = copy.deepcopy(m0); mx, sx, my, sy = norm
    xc, yc, r = T((Xc - mx) / sx), T((Yc - my) / sy), T(R / sa.R_SCALE)[None]
    params = list(m.dec[-1].parameters()) if last_only else list(m.dec.parameters())
    ref = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((m(xc, xc, yc, r) - yc) ** 2).mean()
        if l2:
            loss = loss + l2 * sum(((p - q) ** 2).sum() for p, q in zip(params, ref))
        loss.backward(); opt.step()
    m.eval()
    return m


def job(test):
    sa.low_priority()
    m, norm = get_model(test)
    s, rest = sa.load_run(sa.SKINS[test][0]); s = s[s.F_g_est >= MIN_G]
    pr = sorted(s.press.unique()); t = s[s.press.isin(pr[sa.CAL:])]
    xy = lambda d: (d[COLS].to_numpy(), np.column_stack([d.off_x_mm, d.off_y_mm, d.F_g_est * G_TO_N]))
    Xt, Yt = xy(t)
    out = [f"===== fine-tune test, {test} ({TESTS[test]} model, attention, seed 0)"]
    for k in (5, 10, 20, 60):
        c = s[s.press.isin(pr[:k])]; Xc, Yc = xy(c)
        out.append(f"-- {k} presses")
        variants = {"none": None,
                    "light (20 steps, 1e-4, pull)": dict(steps=20, lr=1e-4, l2=1e-3),
                    "medium (60 steps, 2e-4, pull)": dict(steps=60, lr=2e-4, l2=1e-3),
                    "last layer (80, 3e-4)": dict(steps=80, lr=3e-4, last_only=True),
                    f"scaled ({3 * k} steps, 2e-4, pull)": dict(steps=3 * k, lr=2e-4, l2=1e-3)}
        for name, v in variants.items():
            mm = m if v is None else finetune(m, norm, Xc, Yc, rest, **v)
            out.append(fmt(name, Yt, predict(mm, norm, Xt, Xc, Yc, rest)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(job, list(TESTS)):
            print("\n" + "\n".join(o), flush=True)
