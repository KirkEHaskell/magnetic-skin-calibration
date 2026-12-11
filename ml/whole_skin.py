"""Whole-skin location + force on one run: 5-fold split by PRESS (a press's steps never sit in both
train and test), errors by how far the press was from the skin center. Optionally adds extra runs
to training only."""
import sys
import numpy as np
from loc_force import load, MLP, G_TO_N

RUN = sys.argv[1]
EXTRA = [a for a in sys.argv[2:]]
X, Y, P = load(RUN, ["sphere"])
Xe = [load(r, ["sphere"])[:2] for r in EXTRA]
rad = np.hypot(Y[:, 0], Y[:, 1])
pred = np.zeros_like(Y)
presses = np.random.default_rng(0).permutation(np.unique(P))
for k in range(5):
    te = np.isin(P, presses[k::5])
    Xtr = np.vstack([X[~te]] + [e[0] for e in Xe]); Ytr = np.vstack([Y[~te]] + [e[1] for e in Xe])
    pred[te] = MLP().fit(Xtr, Ytr).predict(X[te])
err = np.hypot(*(pred[:, :2] - Y[:, :2]).T)
ferr = np.abs(pred[:, 2] - Y[:, 2])
w1 = (np.abs(pred[:, :2] - Y[:, :2]) <= 1).all(1)
print(f"{RUN}" + (f" (+ {len(EXTRA)} run(s) in training)" if EXTRA else ""))
for lo, hi, name in ((0, 3, "center (0-3 mm)"), (3, 5, "middle (3-5 mm)"), (5, 8, "outer (5-7.5 mm)"), (0, 8, "ALL")):
    m = (rad >= lo) & (rad < hi)
    print(f"   {name:18s} loc RMS {np.sqrt((err[m]**2).mean()):.2f} mm (median {np.median(err[m]):.2f}), "
          f"within +-1 mm {w1[m].mean()*100:3.0f}% | force RMS {np.sqrt((ferr[m]**2).mean()):.3f} N "
          f"(~{np.sqrt((ferr[m]**2).mean())/G_TO_N:.0f} g), n={m.sum()}")
