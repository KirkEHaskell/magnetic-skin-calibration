"""Skin copy B -> C on SPHERES (point contacts), location + force.
Train on B (VARIETY 3). Test on C VARIETY 5 (never seen). Recalibrate with k presses of C taken
from a DIFFERENT sheet (VARIETY 4), so the recal data can't share sheet quirks with the test."""
import copy
import numpy as np, torch
from loc_force import load, MLP, report
S = ["sphere"]
Xb, Yb, _ = load("20261127_214251", S)          # B, VARIETY 3
Xr, Yr, pr = load("20261128_214631", S)         # C, VARIETY 4 (recal pool)
Xt, Yt, _ = load("20261128_225015", S)          # C, VARIETY 5 (test)

def finetune(model, X, Y, epochs=300):
    m = copy.deepcopy(model)
    x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
    y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
    opt = torch.optim.Adam(m.net.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); ((m.net(x) - y) ** 2).mean().backward(); opt.step()
    return m

base = MLP().fit(Xb, Yb)
print("trained on skin B, tested on skin C (VARIETY 5, spheres):")
report("zero-shot", Yt, base.predict(Xt))
order = np.random.default_rng(0).permutation(np.unique(pr))
for k in (5, 10, 20, 30):
    tr = np.isin(pr, order[:k])
    report(f"B + recal, {k} C presses", Yt, finetune(base, Xr[tr], Yr[tr]).predict(Xt))
    report(f"C only, {k} presses", Yt, MLP().fit(Xr[tr], Yr[tr]).predict(Xt))
report("C only, all 30 V4 presses", Yt, MLP().fit(Xr, Yr).predict(Xt))
