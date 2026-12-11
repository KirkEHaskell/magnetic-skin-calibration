"""Does a sloppy mount break I's model? Skin I remounted with one corner bolt a turn loose (I_loose).
I's model (original mount, V4+V3 spheres) read zero-shot, then recalibrated on the first k presses
of the loose mount; tested on presses after CAL. Read-only.
Run: python ml/loose_test.py 20261202_011059 [CAL]
"""
import copy, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "3")
import torch  # noqa: E402
torch.set_num_threads(3)
from loc_force import MLP  # noqa: E402
from transfer_test import load, xy, fmt, finetune, I_RUNS  # noqa: E402
from map_check import Map  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "20261202_011059"
CAL = int(sys.argv[2]) if len(sys.argv) > 2 else 30


def job(k):
    base = MLP().fit(*xy(pd.concat([load(r).assign(press=lambda d, i=i: d.press + 10000 * i)
                                    for i, r in enumerate(I_RUNS)])))
    new = load(RUN); pr = sorted(new.press.unique())
    Xt, Yt = xy(new[new.press.isin(pr[CAL:])])
    if k == 0:
        return [f"-- test = {len(pr) - CAL} presses after {CAL}",
                fmt("I's model, zero-shot", Yt, base.predict(Xt))]
    Xc, Yc = xy(new[new.press.isin(pr[:k])])
    off = (Yc - base.predict(Xc)).mean(0)
    return [f"-- recalibrate on first {k} presses",
            fmt("offset", Yt, base.predict(Xt) + off),
            fmt("per-chip 3x3 map", Yt, Map(copy.deepcopy(base), "chip3x3", Xc, Yc).predict(Xt)),
            fmt("fine-tune", Yt, finetune(base, Xc, Yc).predict(Xt))]


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        for out in ex.map(job, [0, 5, 10, 20, CAL]):
            print("\n".join(out), flush=True)
