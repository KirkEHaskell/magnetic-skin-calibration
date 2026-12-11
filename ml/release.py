"""Dec 10 release jobs.
  train   headlong with EVERY k in training (KS_ALL; fixes the k = 1-3 blind spot)
          -> out/night/allk_<h>_s<seed>.pt  (h = held-out careful copy, seeds 0-1, 15000 steps)
  k       the ONE evaluation of the locked hold-out K (CORE 1 run 20261203_001047; a copy of I with
          recycled magnets, never trained on, never used for any decision) -> out/release_k.pkl/.txt
  allk    score the allk models: dense k-curve on I75c-g (same protocol as report2) + K
          -> out/release_allk.pkl/.txt
Run: python ml/release.py train | k | allk
"""
import os, sys, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as ov  # noqa: E402
import report2 as r2  # noqa: E402

K_RUN = "20261203_001047"
NIGHT = ov.OUT
TESTS = ov.CAREFUL + ["I75g"]


def run(task):
    r2.RUNS["K"] = K_RUN
    return r2.run(task)


def allk_files(sk):
    v = sk if sk in ov.CAREFUL else None             # I75g / K: every variant (none saw them)
    return sorted(NIGHT.glob(f"allk_{v}_s*.pt" if v else "allk_*_s*.pt"))


def score(T, tag):
    res, L = {}, []
    with ProcessPoolExecutor(int(os.environ.get("PAR", 6))) as ex:
        for key, out, nm in ex.map(run, T):
            if isinstance(out, str):
                L.append(f"{key} FAILED {out}"); print(key, "FAILED", out, flush=True); continue
            res[key] = (out, nm)
            line = f"{key}: " + " | ".join(
                f"k{k} " + "/".join(f"{x:.2f}" for x in r2.summarize(d[d.label.isin(r2.SPH)], nm)[1])
                for k, d in out.items())
            L.append(line); print(line, flush=True)
    pickle.dump(res, open(r2.O / f"release_{tag}.pkl", "wb"))
    (r2.O / f"release_{tag}.txt").write_text("cells: ensemble loc RMS mm / % <1 mm / force RMS g\n" + "\n".join(L) + "\n")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "train":
        os.environ["KS_ALL"] = "1"                     # inherited by the spawned workers
        J = [dict(job=f"allk_{h}_s{s}", names=ov.BASE + [c for c in ov.CAREFUL if c != h], seed=s, steps=3 * ov.STEPS)
             for h in ov.CAREFUL for s in (0, 1)]
        with ProcessPoolExecutor(int(os.environ.get("PAR", 8))) as ex:
            for msg in ex.map(ov.train_job, J):
                print(msg, flush=True)
    elif what == "k":
        G = {"no_sim": sorted(ov.BENCH.glob("abl_no_sim_s*.pt")), "base": sorted(ov.BENCH.glob("abl_full_s*.pt")),
             "headlong": sorted(NIGHT.glob("headlong_*_s*.pt"))}
        T = [(("K", g, "K"), fl, "K", r2.KCURVE, 20, r2.SPH, None) for g, fl in G.items()]
        T += [(("K_shapes", "headlong", "K"), G["headlong"], "K", (0, 5, 20), 10, r2.ALL, None)]
        score(T, "k")
    elif what == "allk":
        T = [(("kcurve", "allk", sk), allk_files(sk), sk, r2.KCURVE, 20, r2.SPH, None) for sk in TESTS + ["K"]]
        score(T, "allk")
