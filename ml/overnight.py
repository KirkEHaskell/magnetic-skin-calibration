"""Overnight experiments (Dec 7 2026). Read-only on data; K never used. Models -> ml/out/night/<job>.pt.

TRAINING (style_all.train, attention, 5000 steps unless noted; base = trained on I, J, I75a, I75b + sim)
  head_<h>_s<k>   HEADLINE: base + every careful new copy except h (h in I75c/d/e/f), seeds 0-2.
                  Compare with bench abl_full (base only, no new copies).
  long_s<k>       base, 15000 steps                       (is the model undertrained?)
  wide_s<k>       base, attention width 256 instead of 128 (is it too small?)
  unlab_s<k>      base, calibration presses WITHOUT labels (no x, y, F): "press it a few times"
  unlabF_s0       base, calibration presses with force only (no x, y)
  simfrac25/75_s<k>  share of simulated training episodes 25% / 75% (default 50%)
  simmeas_s<k>    sim randomization = the MEASURED rest-pose spread (z sd .25, tilt 16, |m| sd .15)
  simwide_s<k>    sim randomization wider than measured
  huber_s<k>      Huber loss (less sensitive to label errors)
  drop11_s<k>     base without CORE 1 indenter copy #11 (~0.5 mm misplaced) in the training data
SCORING (fixed protocol: 20 random draws of k calibration presses, scored on all other presses; test copies
  I75c/d/e on board A, I75f on board B; spheres d3/d8, depth <= 1.05)
  per step (as before) and PER PRESS (force-weighted mean of a press's load-step predictions)
  ENSEMBLE (mean prediction of the seeds), POLARITY ROUTER (rest field all poles like I -> no-flip model,
  else full model), and scores without CORE 1 copy #11 in the TEST presses.
Run: python ml/overnight.py train      (PAR env, default 6)
     python ml/overnight.py score      (-> ml/out/overnight.txt)
"""
import json, os, sys, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_all as sa  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

OUT = Path(os.environ.get("NIGHT_OUT", Path(__file__).parent / "out" / "night"))
BENCH = Path(__file__).parent / "out" / "bench"
STEPS = int(os.environ.get("STEPS", 5000))
NEW = {"I75c": "20261206_202713", "I75d": "20261206_212838", "I75e": "20261206_193232",
       "I75f": "20261207_005238"}            # I75f: board B
BASE = ["I", "J", "I75a", "I75b"]
CAREFUL = ["I75c", "I75d", "I75e", "I75f"]
KS, DRAWS = (0, 5, 20), int(os.environ.get("DRAWS", 20))
MEAS = dict(z_sd=0.25, tilt_max_deg=16.0, mag_sd=0.15)
WIDE = dict(pos_sd=0.4, z_sd=0.35, tilt_max_deg=22.0, mag_sd=0.22, stiff_sd=0.25)


def jobs():
    J = []
    for h in CAREFUL:
        for s in (0, 1, 2):
            J.append(dict(job=f"head_{h}_s{s}", names=BASE + [c for c in CAREFUL if c != h], seed=s))
    for s in (0, 1):
        J.append(dict(job=f"long_s{s}", names=BASE, seed=s, steps=3 * STEPS))
        J.append(dict(job=f"wide_s{s}", names=BASE, seed=s, width=256))
        J.append(dict(job=f"unlab_s{s}", names=BASE, seed=s, ctx_labels="none"))
        J.append(dict(job=f"simfrac25_s{s}", names=BASE, seed=s, sim_frac=0.25))
        J.append(dict(job=f"simfrac75_s{s}", names=BASE, seed=s, sim_frac=0.75))
        J.append(dict(job=f"simmeas_s{s}", names=BASE, seed=s, sim_kw=MEAS))
        J.append(dict(job=f"simwide_s{s}", names=BASE, seed=s, sim_kw=WIDE))
        J.append(dict(job=f"huber_s{s}", names=BASE, seed=s, loss_kind="huber"))
        J.append(dict(job=f"drop11_s{s}", names=BASE, seed=s, drop_pos=[11]))
    J.append(dict(job="unlabF_s0", names=BASE, seed=0, ctx_labels="force"))
    J.sort(key=lambda j: -j.get("steps", STEPS))          # long jobs first
    return J


def train_job(j):
    f = OUT / f"{j['job']}.pt"
    if f.exists():
        return f"{j['job']}: exists"
    try:
        for n, r in NEW.items():
            sa.SKINS.setdefault(n, (r,))
        o = {k: v for k, v in j.items() if k not in ("job", "seed", "steps")}
        pred = sa.train("all", "NONE", j.get("steps", STEPS), seed=j["seed"], enc="attn", **o)
        torch.save(dict(state=pred.m.state_dict(), norm=pred.norm, enc="attn", use_rest=pred.m.use_rest,
                        width=j.get("width", 128), spec=j), f)
        return f"{j['job']}: trained"
    except Exception:
        return f"{j['job']}: FAILED\n{traceback.format_exc()}"


# ------------------------------------------------------------------ scoring
def load_model(f):
    d = torch.load(f, weights_only=False)
    if d["enc"] == "attn":
        m = sa.AttnStyle(d["use_rest"], d=d.get("width", 128))
    else:
        m = sa.Style(d["use_rest"])
    m.load_state_dict(d["state"]); m.eval()
    spec = d["spec"]; spec.setdefault("ctx_labels", "all")
    return m, d["norm"], spec


def predict(m, norm, Xq, Xc, Yc, R):
    mx, sx, my, sy = norm; T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        return m(T((Xq - mx) / sx), T((Xc - mx) / sx), T((Yc - my) / sy), T(R / sa.R_SCALE)[None]).numpy() * sy + my


def tests():
    out = {}
    for n, run in NEW.items():
        s, rest = sa.load_run(run); s = s[s.F_g_est >= MIN_G].reset_index(drop=True)
        out[n] = (s, rest)
    return out


def metrics(P, t):
    """per step + per press (force-weighted mean of load steps)."""
    Y = np.column_stack([t.off_x_mm, t.off_y_mm, t.F_g_est * G_TO_N])
    e = np.hypot(*(P[:, :2] - Y[:, :2]).T); fe = (P[:, 2] - Y[:, 2]) / G_TO_N
    L = (t.phase == "load").to_numpy(); w = t.F_g_est.to_numpy()
    pe = []
    for p in np.unique(t.press.to_numpy()[L]):
        k = L & (t.press.to_numpy() == p)
        px, py = np.average(P[k, 0], weights=w[k]), np.average(P[k, 1], weights=w[k])
        pe.append(np.hypot(px - Y[k, 0][0], py - Y[k, 1][0]))
    pe = np.array(pe)
    return np.array([np.sqrt((e**2).mean()), (e < 1).mean() * 100, np.sqrt((fe**2).mean()),
                     np.sqrt((pe**2).mean()) if len(pe) else np.nan, (pe < 1).mean() * 100 if len(pe) else np.nan])


def score_group(args):
    """members: list of model files (seeds). Same context draws for every member, so the ensemble is
    the mean prediction. chooser: optional fn(rest) -> index into members (polarity router).
    Returns {(skin, k, drop11): (member-mean metrics, ensemble metrics)}."""
    name, members, chooser, skins = args
    sa.low_priority()
    M = [load_model(f) for f in members]
    T = tests(); res = {}
    for sk in skins:
        s, rest = T[sk]
        if any(sk in spec["names"] for _, _, spec in M):
            continue
        pr = np.array(sorted(s.press.unique())); g = np.random.default_rng(0)
        for k in KS:
            acc = {False: [], True: []}
            for _ in range(DRAWS if k else 1):
                cid = g.choice(pr, k, replace=False) if k else np.array([], int)
                c, t = s[s.press.isin(cid)], s[~s.press.isin(cid)]
                Yc = np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
                preds = []
                for m, norm, spec in M:
                    Ycm = sa.ctx_label_mask(Yc, norm[2], spec["ctx_labels"])
                    preds.append(predict(m, norm, t[COLS].to_numpy(), c[COLS].to_numpy(), Ycm, rest))
                if chooser is not None:
                    preds = [preds[chooser(rest)]]
                for drop in (False, True):
                    keep = ~t.pos.isin([11]).to_numpy() if drop else np.ones(len(t), bool)
                    tt = t[keep]
                    mm = np.mean([metrics(p[keep], tt) for p in preds], 0)
                    en = metrics(np.mean(preds, 0)[keep], tt)
                    acc[drop].append((mm, en))
            for drop in (False, True):
                a = np.array(acc[drop])
                res[(sk, k, drop)] = (a[:, 0].mean(0), a[:, 1].mean(0))
    return name, res


def all_poles_like_I(rest):
    return int(not all(rest[3 * i + 2] < 0 for i in range(5)))   # 0 -> no-flip model, 1 -> full


def score():
    groups = []
    for h in CAREFUL:
        groups.append((f"headline (base + other careful copies) -> {h}", sorted(OUT.glob(f"head_{h}_s*.pt")), None, [h]))
    groups.append(("base only (= ablation full)", sorted(BENCH.glob("abl_full_s*.pt")), None, CAREFUL))
    for v in ("long", "wide", "unlab", "unlabF", "simfrac25", "simfrac75", "simmeas", "simwide", "huber", "drop11"):
        fs = sorted(OUT.glob(f"{v}_s*.pt"))
        if fs:
            groups.append((v, fs, None, CAREFUL))
    for sd in (0, 1, 2):
        groups.append((f"router s{sd}", [BENCH / f"abl_no_flip_s{sd}.pt", BENCH / f"abl_full_s{sd}.pt"],
                       all_poles_like_I, CAREFUL))
    groups.append(("no_flip (ablation)", sorted(BENCH.glob("abl_no_flip_s*.pt")), None, CAREFUL))
    groups = [g for g in groups if g[1] and all(Path(f).exists() for f in g[1])]
    nmem = {g[0]: len(g[1]) for g in groups}
    with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
        R = dict(ex.map(score_group, groups))
    L = ["OVERNIGHT RESULTS (Dec 7). Test copies never trained on. Protocol: 20 random draws of k calibration",
         "presses, scored on all other presses. Columns per skin: loc RMS per step / per press (mm), force RMS (g).",
         "'ens' = mean prediction of the seeds. Router: rest-field poles all like I -> no-flip model else full.", ""]
    def cell(v):
        return f"{v[0]:.2f}/{v[3]:.2f} {v[2]:3.0f}g"
    for drop in (False, True):
        L.append(("=" * 20) + (" WITHOUT CORE 1 copy #11 in the test presses " if drop else " all test presses ") + "=" * 20)
        for k in KS:
            L.append(f"-- k = {k} calibration presses        " + "   ".join(f"{s:>20s}" for s in CAREFUL))
            for name, res in R.items():
                row_m = [res.get((s, k, drop)) for s in CAREFUL]
                if not any(r is not None for r in row_m):
                    continue
                L.append(f"   {name[:34]:34s} " + "   ".join(f"{cell(r[0]):>20s}" if r is not None else f"{'-':>20s}" for r in row_m))
                if "router" not in name and nmem[name] > 1:
                    L.append(f"   {'  ensemble':34s} " + "   ".join(f"{cell(r[1]):>20s}" if r is not None else f"{'-':>20s}" for r in row_m))
        L.append("")
    txt = "\n".join(L)
    print(txt); (OUT.parent / "overnight.txt").write_text(txt + "\n")
    import pickle
    pickle.dump(R, open(OUT.parent / "overnight_results.pkl", "wb"))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "train":
        J = jobs()
        print(f"{len(J)} jobs: " + ", ".join(j["job"] for j in J), flush=True)
        with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
            for msg in ex.map(train_job, J):
                print(msg, flush=True)
    else:
        score()
