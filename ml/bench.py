"""Paper benchmark (Dec 6 2026): ABLATION table + SKIN-COUNT SCALING curve. Read-only on data.

All models: style_all.train() (attention unless the ablation says otherwise), STEPS 5000, saved to
ml/out/bench/<job>.pt; training and scoring are separate, so new test skins can be scored later.
K is never used.

ABLATION   train on I, J, I75a, I75b (+ sim); 3 seeds; test on the careful new 75A copies (never trained on)
  full      attention + rest field + pole flips + simulated skins
  no_sim    without simulated skins
  no_flip   without pole flips (real or simulated)
  no_rest   without the resting field as input
  meanpool  averaging encoder instead of attention
SCALING    error on held-out careful copies vs number of REAL training skins n (0-5, pool I, J, I75a, I75b,
           I75e; 2 random subsets per n), with and without simulated skins. n = 0 = simulated skins only.
SCORING    (fixed protocol) k calibration presses: 20 random draws, each scored on all the skin's other
           presses; spheres d3/d8, depth <= 1.05. Runs that have not ended are skipped.
Run: python ml/bench.py train [ablation|scaling]   (PAR env, default 6 jobs)
     python ml/bench.py score                       (-> ml/out/bench.txt)
"""
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_all as sa  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N  # noqa: E402

OUT = Path(os.environ.get("BENCH_OUT", Path(__file__).parent / "out" / "bench"))
STEPS = int(os.environ.get("STEPS", 5000))
NEWRUNS = {"I75c": "20261206_202713", "I75d": "20261206_212838", "I75e": "20261206_193232",
           "I75f": "20261207_005238"}   # I75f = board B (all others board A)
# later copies (I75f-i) go here once collected:  "I75f": "<run>", ...
ABL_TRAIN = ["I", "J", "I75a", "I75b"]
ABL_TEST = ["I75c", "I75d", "I75e", "I75f"]
POOL = ["I", "J", "I75a", "I75b", "I75e"]
SCALE_TEST = ["I75c", "I75d"]    # careful copies on board A (board-B copies reported per model)
ABL = {"full": {}, "no_sim": dict(use_sim=False), "no_flip": dict(p_flip=0.0),
       "no_rest": dict(use_rest=False), "meanpool": dict(enc="mean")}
KS, DRAWS = (0, 5, 10, 20), 20


def jobs(which):
    J = []
    if which in ("all", "ablation"):
        for v, o in ABL.items():
            for seed in (0, 1, 2):
                J.append(dict(job=f"abl_{v}_s{seed}", names=ABL_TRAIN, seed=seed, **o))
    if which in ("all", "scaling"):
        g = np.random.default_rng(0)
        for n in range(len(POOL) + 1):
            combos = list(itertools.combinations(POOL, n))
            picks = [combos[i] for i in g.permutation(len(combos))[:2]] if 0 < n < len(POOL) else combos
            for i, c in enumerate(picks):
                for sim in (True, False):
                    if n == 0 and not sim:
                        continue
                    J.append(dict(job=f"scale_n{n}_{'sim' if sim else 'real'}_{i}", names=list(c), seed=0, use_sim=sim))
    return J


def train_job(j):
    f = OUT / f"{j['job']}.pt"
    if f.exists():
        return f"{j['job']}: exists"
    for n in NEWRUNS:                                   # make the new skins loadable as training skins
        sa.SKINS.setdefault(n, (NEWRUNS[n],))
    o = {k: v for k, v in j.items() if k not in ("job", "seed")}
    o.setdefault("enc", "attn")
    pred = sa.train("all", "NONE", STEPS, seed=j["seed"], **o)
    m = pred.m
    torch.save(dict(state=m.state_dict(), norm=pred.norm, enc=o["enc"], use_rest=m.use_rest, spec=j), f)
    return f"{j['job']}: trained"


def load_model(f):
    d = torch.load(f, weights_only=False)
    m = (sa.AttnStyle if d["enc"] == "attn" else sa.Style)(d["use_rest"])
    m.load_state_dict(d["state"]); m.eval()
    return m, d["norm"], d["spec"]


def predict(m, norm, Xq, Xc, Yc, R):
    mx, sx, my, sy = norm; T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        return m(T((Xq - mx) / sx), T((Xc - mx) / sx), T((Yc - my) / sy), T(R / sa.R_SCALE)[None]).numpy() * sy + my


def test_sets():
    out = {}
    for n, run in NEWRUNS.items():
        p = sa.DATA / run
        if not (p / "steps.csv").exists() or json.load(open(p / "session.json")).get("ended") is None:
            continue
        s, rest = sa.load_run(run); s = s[s.F_g_est >= MIN_G]
        out[n] = (s, rest)
    return out


def score_model(f, tests):
    m, norm, spec = load_model(f)
    res = {}
    for name, (s, rest) in tests.items():
        if name in spec["names"]:
            continue
        pr = np.array(sorted(s.press.unique())); g = np.random.default_rng(0)
        for k in KS:
            e_all = []
            for _ in range(DRAWS if k else 1):
                c_ids = g.choice(pr, k, replace=False) if k else np.array([], int)
                c, t = s[s.press.isin(c_ids)], s[~s.press.isin(c_ids)]
                Yc = np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
                Yt = np.column_stack([t.off_x_mm, t.off_y_mm, t.F_g_est * G_TO_N])
                P = predict(m, norm, t[COLS].to_numpy(), c[COLS].to_numpy(), Yc, rest)
                e = np.hypot(*(P[:, :2] - Yt[:, :2]).T); fe = (P[:, 2] - Yt[:, 2]) / G_TO_N
                e_all.append((np.sqrt((e**2).mean()), (e < 1).mean() * 100, np.sqrt((fe**2).mean())))
            res[(name, k)] = np.mean(e_all, 0)
    return spec, res


def score():
    sa.low_priority()
    tests = test_sets()
    files = sorted(OUT.glob("*.pt"))
    with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
        scored = list(ex.map(score_model, files, [tests] * len(files)))
    by = {s["job"]: r for s, r in scored}
    L = [f"bench (Dec 6 protocol: {DRAWS} random draws of k calibration presses, scored on all other presses)",
         f"test skins available: {', '.join(tests)}", ""]
    # ablation: mean over seeds, per test skin
    L.append("ABLATION (train I, J, I75a, I75b; mean of seeds; loc RMS mm / within 1 mm % / force RMS g)")
    for k in (0, 5, 20):
        L.append(f"-- {k} calibration presses")
        for v in ABL:
            rows = [by[j] for j in by if j.startswith(f"abl_{v}_s")]
            if not rows:
                continue
            cells = []
            for t in ABL_TEST:
                v3 = [r[(t, k)] for r in rows if (t, k) in r]
                if v3:
                    a = np.array(v3)
                    cells.append(f"{t} {a[:,0].mean():.2f} (sd {a[:,0].std():.2f}) {a[:,1].mean():3.0f}% {a[:,2].mean():3.0f} g")
            L.append(f"   {v:9s} [{len(rows)} seeds] " + " | ".join(cells))
    L.append("")
    L.append(f"SCALING (test {', '.join(t for t in SCALE_TEST if t in tests)}; loc RMS mm averaged over test skins and subsets)")
    for sim in ("sim", "real"):
        for k in (0, 5, 20):
            parts = []
            for n in range(len(POOL) + 1):
                rows = [by[j] for j in by if j.startswith(f"scale_n{n}_{sim}_")]
                v = [r[(t, k)][0] for r in rows for t in SCALE_TEST if (t, k) in r]
                parts.append(f"n={n}: {np.mean(v):.2f}" if v else f"n={n}: -")
            L.append(f"   {'with sim' if sim == 'sim' else 'real only':9s} k={k:2d}  " + " | ".join(parts))
    L.append("")
    L.append("per model (k=5 loc mm per test skin):")
    for j in sorted(by):
        r = by[j]
        L.append(f"   {j:24s} " + " ".join(f"{t} {r[(t, 5)][0]:.2f}" for t in tests if (t, 5) in r))
    txt = "\n".join(L)
    print(txt); (OUT.parent / "bench.txt").write_text(txt + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "train":
        J = jobs(sys.argv[2] if len(sys.argv) > 2 else "all")
        print(f"{len(J)} jobs: " + ", ".join(j["job"] for j in J), flush=True)
        with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
            for msg in ex.map(train_job, J):
                print(msg, flush=True)
    else:
        score()
