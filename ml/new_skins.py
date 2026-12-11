"""First look at the new 75A copies (Dec 6 2026): I75c (all poles like I) and I75e (same, rgt flipped).
Neither skin is used for training. Read-only.

Models (attention style model, ml/style_all.py train(), seed 0), trained once each, saved to
ml/out/attn_<kind>_new_s0.pt:
  flip   trained on I75a + I75b (the two older 75A skins), random chip pole flips
  all    trained on I, J, I75a, I75b + simulated skins (95A and 75A), pole flips
FIXED PROTOCOL (Dec 6 where_test: which 5 presses you pick moves J 0.60-0.85 mm): for k calibration
presses, 20 random draws of k presses; each draw is scored on ALL the skin's other presses; report
mean and range over draws. Spheres d3/d8, depth <= 1.05 (as style_all).
Extra training skins (Dec 6): KINDS env, e.g. KINDS=all+I75c,all+I75c+I75e adds those runs to the
'all' training set (model attn_all+I75c_new_s0.pt ...); a model is never scored on a skin it trained on.
I75d is scored too once its run has steps.csv.
Run: python ml/new_skins.py   (-> ml/out/new_skins.txt, or new_skins_<KINDS>.txt)
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ["ENC"] = "attn"
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_all as sa  # noqa: E402
import ft_test as ft  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

NEW = {"I75c": "20261206_202713", "I75e": "20261206_193232", "I75d": "20261206_212838",
       "I75d_boardB": "20261207_001737"}
OUT = Path(__file__).parent / "out"
KS, DRAWS = (0, 5, 10, 20), 20


def get(kind):
    f = OUT / f"attn_{kind}_new_s0.pt"
    base, *extra = kind.split("+")
    for n in extra:
        sa.SKINS[n] = (NEW[n],)
    if f.exists():
        d = torch.load(f, weights_only=False)
        m = sa.AttnStyle(True); m.load_state_dict(d["state"]); m.eval(); return m, d["norm"]
    sa.BASE["NEW"] = ["I75a", "I75b"]          # 'flip' trains on these; 'all' on every skin in sa.SKINS
    pred = sa.train(base, "NEW", int(os.environ.get("STEPS", 5000)), seed=0)
    torch.save(dict(state=pred.m.state_dict(), norm=pred.norm, kind=kind), f)
    return pred.m, pred.norm


def job(kind):
    sa.low_priority()
    m, norm = get(kind)
    out = []
    extra = kind.split("+")[1:]
    for name, run in NEW.items():
        if name in extra or not (sa.DATA / run / "steps.csv").exists():
            continue
        if json.load(open(sa.DATA / run / "session.json")).get("ended") is None:   # run still going
            out.append(f"-- {kind} model -> {name}: run {run} not finished, skipped"); continue
        s, rest = sa.load_run(run); s = s[s.F_g_est >= MIN_G]
        pr = np.array(sorted(s.press.unique()))
        out.append(f"-- {kind} model -> {name} ({run}, {len(pr)} sphere presses)")
        g = np.random.default_rng(0)
        for k in KS:
            res = []
            for _ in range(DRAWS if k else 1):
                c_ids = g.choice(pr, k, replace=False) if k else np.array([], int)
                c, t = s[s.press.isin(c_ids)], s[~s.press.isin(c_ids)]
                Xc, Yc = c[COLS].to_numpy(), np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
                Xt, Yt = t[COLS].to_numpy(), np.column_stack([t.off_x_mm, t.off_y_mm, t.F_g_est * G_TO_N])
                P = ft.predict(m, norm, Xt, Xc, Yc, rest)
                e = np.hypot(*(P[:, :2] - Yt[:, :2]).T); f = (P[:, 2] - Yt[:, 2]) / G_TO_N
                res.append((np.sqrt((e**2).mean()), (e < 1).mean() * 100, np.sqrt((f**2).mean()),
                            *(P[:, :2] - Yt[:, :2]).mean(0)))
            R = np.array(res)
            out.append(f"   {k:2d} presses{' (rest only)' if not k else ''}: loc {R[:,0].mean():.2f} mm "
                       f"(range {R[:,0].min():.2f}-{R[:,0].max():.2f}) | within 1 mm {R[:,1].mean():.0f}% | "
                       f"force {R[:,2].mean():.0f} g | loc bias ({R[:,3].mean():+.2f}, {R[:,4].mean():+.2f})")
    return out


if __name__ == "__main__":
    kinds = os.environ.get("KINDS", "flip,all").split(",")
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(job, kinds))
    txt = "\n\n".join("\n".join(o) for o in res)
    tag = "" if kinds == ["flip", "all"] else "_" + "_".join(kinds)
    print(txt); (OUT / f"new_skins{tag}.txt").write_text(txt + "\n")
