"""Follow-up to overnight.py (Dec 7 morning). Overnight showed 'long' (3x steps) was the biggest single win
and 'headline' (adding the other careful copies) the second. This combines them. K never used.
  headlong_<h>_s<k>  base + other careful copies (h held out), 15000 steps, seeds 0-1
  longhuber_s<k>     base, 15000 steps, Huber loss
  xlong_s0           base, 30000 steps (does it keep improving?)
Run: python ml/morning.py train ; python ml/morning.py score  (-> ml/out/morning.txt)
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as ov  # noqa: E402

S = ov.STEPS


def jobs():
    J = [dict(job="xlong_s0", names=ov.BASE, seed=0, steps=6 * S)]
    for h in ov.CAREFUL:
        for s in (0, 1):
            J.append(dict(job=f"headlong_{h}_s{s}", names=ov.BASE + [c for c in ov.CAREFUL if c != h], seed=s, steps=3 * S))
    for s in (0, 1):
        J.append(dict(job=f"longhuber_s{s}", names=ov.BASE, seed=s, steps=3 * S, loss_kind="huber"))
    return J


def score():
    O = ov.OUT
    G = []
    for h in ov.CAREFUL:
        G.append((f"headline -> {h}", sorted(O.glob(f"head_{h}_s*.pt")), None, [h]))
        G.append((f"headlong -> {h}", sorted(O.glob(f"headlong_{h}_s*.pt")), None, [h]))
    G.append(("base", sorted(ov.BENCH.glob("abl_full_s*.pt")), None, ov.CAREFUL))
    for v in ("long", "longhuber", "xlong"):
        G.append((v, sorted(O.glob(f"{v}_s*.pt")), None, ov.CAREFUL))
    G = [g for g in G if g[1]]
    with ProcessPoolExecutor(int(os.environ.get("PAR", 8))) as ex:
        R = dict(ex.map(ov.score_group, G))
    L = ["MORNING FOLLOW-UP (Dec 7). Same protocol as overnight.txt. cells: loc per step/per press (mm), force (g);",
         "each row: seed mean | ensemble.", ""]
    for drop in (False, True):
        L.append("=" * 20 + (" WITHOUT copy #11 in test " if drop else " all test presses ") + "=" * 20)
        for k in ov.KS:
            L.append(f"-- k = {k}".ljust(26) + "".join(f"{s:>34s}" for s in ov.CAREFUL))
            for name, res in R.items():
                cells = []
                for s in ov.CAREFUL:
                    r = res.get((s, k, drop))
                    cells.append("-" if r is None else
                                 f"{r[0][0]:.2f}/{r[0][3]:.2f} {r[0][2]:2.0f}g | {r[1][0]:.2f}/{r[1][3]:.2f} {r[1][2]:2.0f}g")
                L.append(f"   {name[:22]:22s}" + "".join(f"{c:>34s}" for c in cells))
        L.append("")
    txt = "\n".join(L)
    print(txt); (O.parent / "morning.txt").write_text(txt + "\n")
    import pickle
    pickle.dump(R, open(O.parent / "morning_results.pkl", "wb"))


if __name__ == "__main__":
    ov.OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "train":
        J = jobs()
        print(f"{len(J)} jobs: " + ", ".join(j["job"] for j in J), flush=True)
        with ProcessPoolExecutor(int(os.environ.get("PAR", 11))) as ex:
            for msg in ex.map(ov.train_job, J):
                print(msg, flush=True)
    else:
        score()
