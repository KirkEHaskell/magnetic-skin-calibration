"""Report v2 experiments (Dec 7 2026 afternoon). Read-only on data; K never used; I75g never trained on.
  python ml/report2.py train   scaling v2: pool I,J,I75a,I75b,I75c,I75e,I75f; n real copies 0,1,2,3,5,7,
                               with/without sim (2 subsets or seeds each), 5000 steps -> ml/out/scale2/
  python ml/report2.py score   -> ml/out/report2.pkl + report2.txt
     kcurve   dense k (0..40) for no_sim / base / head / long / headlong on I75c-g (I75g = 300 random sphere presses)
     region   per-row (radius, error) for base/headlong at k 0/5/20
     shapes   unseen indenters (sphere d5, flat d8) at k=5, context from d3/d8 presses only
     core2    I75g on CORE 2 sheet (snapshot of the live run) vs I75g CORE 1
     ft       light / scaled decoder fine-tuning of headlong at k 5/10/20/40
     scale    scaling v2 models on I75d (board A) + I75g (board B)
"""
import os, sys, pickle, shutil, traceback, itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as ov  # noqa: E402
sa = ov.sa
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

O = Path(__file__).parent / "out"; S2 = O / "scale2"; NIGHT = O / "night"; BENCH = O / "bench"
RUNS = dict(ov.NEW, I75g="20261207_014136")
CORE2 = "20261207_115711"
POOL = ["I", "J", "I75a", "I75b", "I75c", "I75e", "I75f"]
SCALE_TEST = ["I75d", "I75g"]
KCURVE = (0, 1, 2, 3, 5, 8, 10, 13, 20, 30, 40)
SPH = ("sphere_d3", "sphere_d8")
ALL = ("sphere_d3", "sphere_d8", "sphere_d5", "flat_d8")


def scale_jobs():
    g = np.random.default_rng(7); J = []
    for n in (0, 1, 2, 3, 5, 7):
        if n in (0, 7):
            picks = [(tuple(POOL[:n]), s) for s in (0, 1)]
        else:
            combos = list(itertools.combinations(POOL, n))
            picks = [(combos[i], 0) for i in g.permutation(len(combos))[:2]]
        for i, (c, seed) in enumerate(picks):
            for sim in (True, False):
                if n == 0 and not sim:
                    continue
                J.append(dict(job=f"n{n}_{'sim' if sim else 'real'}_{i}", names=list(c), seed=seed, use_sim=sim))
    return J


def train_job(j):
    f = S2 / f"{j['job']}.pt"
    if f.exists():
        return f"{j['job']}: exists"
    try:
        for n, r in ov.NEW.items():
            sa.SKINS.setdefault(n, (r,))
        o = {k: v for k, v in j.items() if k not in ("job", "seed")}
        pred = sa.train("all", "NONE", 5000, seed=j["seed"], enc="attn", **o)
        torch.save(dict(state=pred.m.state_dict(), norm=pred.norm, enc="attn", use_rest=pred.m.use_rest,
                        width=128, spec=j), f)
        return f"{j['job']}: trained"
    except Exception:
        return f"{j['job']}: FAILED\n{traceback.format_exc()}"


# ------------------------------------------------------------------ data
def load(src, labels):
    st = pd.read_csv(src)
    rest = st[st.phase == "baseline"][sa.RAW].mean().to_numpy()   # first baseline mean (as sa.load_run)
    s = st[st.phase.isin(["load", "unload"]) & st.label.isin(labels) & (st.depth_mm <= sa.DMAX)]
    s = s[s.F_g_est >= MIN_G].reset_index(drop=True)
    return s, rest


def get(skin, labels=SPH):
    if skin == "I75g_core2":
        snap = O / "snap_core2_steps.csv"
        s, rest = load(snap, labels)
        s = s[s.press < s.press.max()]                     # drop the possibly unfinished last press
    else:
        s, rest = load(sa.DATA / RUNS[skin.replace("_core1", "")] / "steps.csv", labels)
    if skin.startswith("I75g"):                            # long runs: 300 random sphere presses (+ others)
        sp = np.sort(s[s.label.isin(SPH)].press.unique())
        keep = np.random.default_rng(0).permutation(sp)[:300]
        oth = s[~s.label.isin(SPH)].press.unique()
        oth = np.random.default_rng(1).permutation(oth)[:300]
        s = s[s.press.isin(np.r_[keep, oth])].reset_index(drop=True)
    return s, rest


def files(group, skin):
    base = skin.split("_")[0]
    v = base if base in ov.CAREFUL else "I75c"             # I75g: the variant that saw I75d/e/f
    return sorted({"no_sim": BENCH.glob("abl_no_sim_s*.pt"), "base": BENCH.glob("abl_full_s*.pt"),
                   "head": NIGHT.glob(f"head_{v}_s*.pt"), "long": NIGHT.glob("long_s*.pt"),
                   "headlong": NIGHT.glob(f"headlong_{v}_s*.pt")}[group])


# ------------------------------------------------------------------ scoring
def run(task):
    """task: (key, model files, skin, ks, draws, query labels, finetune mode or None)."""
    key, fl, skin, ks, draws, qlab, ft = task
    sa.low_priority(); torch.set_num_threads(3)
    try:
        M = [ov.load_model(f) for f in fl]
        s, rest = get(skin, ALL if qlab != SPH else SPH)
        ctxpool = np.sort(s[s.label.isin(SPH)].press.unique())
        g = np.random.default_rng(0); out = {}
        Y = lambda d: np.column_stack([d.off_x_mm, d.off_y_mm, d.F_g_est * G_TO_N])  # noqa: E731
        for k in ks:
            if k and len(ctxpool) - k < 10:
                continue
            rows = []
            for d in range(draws if k else 1):
                cid = g.choice(ctxpool, k, replace=False) if k else np.array([], int)
                c, t = s[s.press.isin(cid)], s[~s.press.isin(cid)]
                Xc, Yc, Xq = c[COLS].to_numpy(), Y(c), t[COLS].to_numpy()
                P = []
                for m, norm, spec in M:
                    if ft and k:
                        from ft_test import finetune
                        m = finetune(m, norm, Xc, Yc, rest, *(ft if ft != "scaled" else (3 * k, 2e-4, 1e-3)))
                    P.append(ov.predict(m, norm, Xq, Xc, sa.ctx_label_mask(Yc, norm[2], spec["ctx_labels"]), rest))
                P = np.array(P); Yt = Y(t)
                for mi in range(len(P) + 1):                      # members, then ensemble (index = len)
                    p = P[mi] if mi < len(P) else P.mean(0)
                    e = np.hypot(*(p[:, :2] - Yt[:, :2]).T); fe = (p[:, 2] - Yt[:, 2]) / G_TO_N
                    rows.append(pd.DataFrame(dict(draw=d, member=mi, press=t.press.to_numpy(), label=t.label.to_numpy(),
                                                  r=np.hypot(Yt[:, 0], Yt[:, 1]), F=t.F_g_est.to_numpy(),
                                                  phase=t.phase.to_numpy(), e=e, fe=fe,
                                                  dx=p[:, 0] - Yt[:, 0], dy=p[:, 1] - Yt[:, 1])))
            out[k] = pd.concat(rows).astype({"dx": "float32", "dy": "float32", "e": "float32", "fe": "float32", "r": "float32", "F": "float32"})
        return key, out, len(M)
    except Exception:
        return key, traceback.format_exc(), 0


def summarize(k_df, nm):
    """per-step RMS loc, % <1 mm, RMS force: mean over members, and ensemble."""
    def m(d):
        return np.array([np.sqrt((d.e**2).mean()), (d.e < 1).mean() * 100, np.sqrt((d.fe**2).mean())])
    mem = np.mean([np.mean([m(dd) for _, dd in d.groupby("draw")], 0) for i, d in k_df.groupby("member") if i < nm], 0)
    ens = np.mean([m(dd) for _, dd in k_df[k_df.member == nm].groupby("draw")], 0)
    return mem, ens


def tasks():
    T = []; tests = ov.CAREFUL + ["I75g"]
    for grp in ("no_sim", "base", "head", "long", "headlong"):
        for sk in tests:
            T.append((("kcurve", grp, sk), files(grp, sk), sk, KCURVE, 20, SPH, None))
    for grp in ("base", "headlong"):
        for sk in tests:
            T.append((("shapes", grp, sk), files(grp, sk), sk, (0, 5, 20), 10, ALL, None))
    for grp in ("no_sim", "base", "headlong"):
        for sk in ("I75g_core1", "I75g_core2"):
            T.append((("core2", grp, sk), files(grp, sk), sk, (0, 5, 20), 20, ALL, None))
    for name, ft in (("light", (20, 1e-4, 1e-3)), ("scaled", "scaled")):
        for sk in tests:
            T.append((("ft", name, sk), files("headlong", sk), sk, (5, 10, 20, 40), 8, SPH, ft))
    for grp in ("no_sim", "base", "headlong"):                 # ReSkin-style +-1 mm box metric
        for sk in tests:
            T.append((("box", grp, sk), files(grp, sk), sk, (0, 5, 20), 20, SPH, None))
    for f in sorted(S2.glob("*.pt")):
        for sk in SCALE_TEST:
            T.append((("scale", f.stem, sk), [f], sk, (0, 5, 20), 20, SPH, None))
    return T


def score():
    shutil.copyfile(sa.DATA / CORE2 / "steps.csv", O / "snap_core2_steps.csv")
    only = os.environ.get("ONLY"); tag = os.environ.get("TAG", "")
    T = [t for t in tasks() if not only or t[0][0] in only.split(",")]; res = {}; L = []
    T.sort(key=lambda t: -len(t[3]) * len(t[1]))
    with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
        for key, out, nm in ex.map(run, T):
            if isinstance(out, str):
                L.append(f"{key} FAILED {out}"); print(key, "FAILED", out, flush=True); continue
            res[key] = (out, nm)
            line = f"{key}: " + " | ".join(
                f"k{k} {'/'.join(f'{x:.2f}' for x in summarize(d[d.label.isin(SPH)], nm)[0][[0]])}"
                for k, d in out.items())
            L.append(line); print(line, flush=True)
    pickle.dump(res, open(O / f"report2{tag}.pkl", "wb"))
    (O / f"report2{tag}.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    S2.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "train":
        J = scale_jobs(); print(f"{len(J)} jobs", flush=True)
        with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
            for msg in ex.map(train_job, J):
                print(msg, flush=True)
    elif sys.argv[1] == "smoke":
        t = [x for x in tasks() if x[0] == ("kcurve", "headlong", "I75c")][0]
        t = (t[0], t[1], t[2], (0, 5), 2, SPH, None)
        k, out, nm = run(t); print(k, {kk: summarize(v, nm) for kk, v in out.items()} if not isinstance(out, str) else out)
        t = (("ft",), files("headlong", "I75g"), "I75g_core1", (5,), 1, ALL, (20, 1e-4, 1e-3))
        k, out, nm = run(t); print(k, {kk: summarize(v[v.label.isin(SPH)], nm) for kk, v in out.items()} if not isinstance(out, str) else out)
    else:
        score()
