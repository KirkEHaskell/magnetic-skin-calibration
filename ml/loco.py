"""Leave-copies-out test (Dec 7): are the models memorizing the CORE 1 indenters?
All 75A data (train I75a/I75b and test I75c-f) is pressed with the same 6 CORE 1 indenters
(sphere d3 = positions 1/6/11, sphere d8 = 2/7/10). Each fold removes one d3 + one d8 copy from the
real CORE 1 training data (I and J are VARIETY-sheet data and are kept), then scores the unseen
test copies separately on presses from the REMOVED indenters vs the KEPT ones. Calibration presses
are drawn from kept indenters only. The base model (bench abl_full, trained on all 6) gets the same
split. If the models memorize indenters, the removed-minus-kept gap grows for the fold models.
K never used. Run: python ml/loco.py train ; python ml/loco.py score  (-> ml/out/loco.txt)
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as ov  # noqa: E402
from loc_force import COLS, G_TO_N  # noqa: E402

FOLDS = {"top": [1, 2], "mid": [6, 7], "bot": [10, 11]}
SEEDS = (0, 1)
K = (0, 5)


def jobs():
    return [dict(job=f"loco_{f}_s{s}", names=ov.BASE, seed=s, drop_pos=p) for f, p in FOLDS.items() for s in SEEDS]


def score_fold(args):
    """members (model files) scored with held-out positions `held`. Returns {(skin,k,'held'|'kept'): metrics}."""
    name, members, held = args
    ov.sa.low_priority()
    M = [ov.load_model(f) for f in members]
    T = ov.tests(); res = {}
    for sk in ov.CAREFUL:
        s, rest = T[sk]
        kept_pr = np.array(sorted(s[~s.pos.isin(held)].press.unique())); g = np.random.default_rng(0)
        for k in K:
            acc = {"held": [], "kept": []}
            for _ in range(ov.DRAWS if k else 1):
                cid = g.choice(kept_pr, k, replace=False) if k else np.array([], int)
                c, t = s[s.press.isin(cid)], s[~s.press.isin(cid)]
                Yc = np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
                P = np.mean([ov.predict(m, norm, t[COLS].to_numpy(), c[COLS].to_numpy(),
                                        ov.sa.ctx_label_mask(Yc, norm[2], spec["ctx_labels"]), rest)
                             for m, norm, spec in M], 0)          # ensemble of the seeds
                h = t.pos.isin(held).to_numpy()
                acc["held"].append(ov.metrics(P[h], t[h])); acc["kept"].append(ov.metrics(P[~h], t[~h]))
            for w in acc:
                res[(sk, k, w)] = np.mean(acc[w], 0)
    return name, held, res


def score():
    O = ov.OUT
    base = sorted(ov.BENCH.glob("abl_full_s*.pt"))[:len(SEEDS)]
    G = []
    for f, p in FOLDS.items():
        G.append((f"fold {f} (no {p[0]},{p[1]})", sorted(O.glob(f"loco_{f}_s*.pt")), p))
        G.append((f"base, same split", base, p))
    with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
        R = list(ex.map(score_fold, G))
    L = ["LEAVE-COPIES-OUT (Dec 7). Ensemble of 2 seeds. Cells: per-press loc RMS (mm) / force RMS (g) on test",
         "presses from HELD-OUT indenters vs KEPT indenters; gap = held - kept. 'base' saw all 6 indenters.",
         "Memorization shows up as the fold gap being larger than the base gap.", ""]
    for k in K:
        L.append(f"-- k = {k}")
        for name, held, res in R:
            row = []
            for sk in ov.CAREFUL:
                a, b = res[(sk, k, "held")], res[(sk, k, "kept")]
                row.append(f"{a[3]:.2f}/{b[3]:.2f} gap {a[3]-b[3]:+.2f}")
            gm = np.mean([res[(sk, k, "held")][3] - res[(sk, k, "kept")][3] for sk in ov.CAREFUL])
            gf = np.mean([res[(sk, k, "held")][2] - res[(sk, k, "kept")][2] for sk in ov.CAREFUL])
            L.append(f"   {name:24s}" + "".join(f"{c:>24s}" for c in row) + f"   mean gap {gm:+.2f} mm, force {gf:+.0f} g")
        L.append("")
    txt = "\n".join(L); print(txt); (O.parent / "loco.txt").write_text(txt + "\n")
    import pickle
    pickle.dump(R, open(O.parent / "loco_results.pkl", "wb"))


if __name__ == "__main__":
    ov.OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "train":
        J = jobs(); print(f"{len(J)} jobs: " + ", ".join(j["job"] for j in J), flush=True)
        with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
            for msg in ex.map(ov.train_job, J):
                print(msg, flush=True)
    else:
        score()
