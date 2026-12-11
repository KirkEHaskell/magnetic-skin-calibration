"""Skin copy B -> C (same design, two prints), ORIENT 1 (edge indenters, off-center presses).
Location + force from the 15 fields. Train on B; test on C held-out presses:
  zero-shot, then after fine-tuning on k C presses (recalibration), vs a C-only model on the same k."""
import numpy as np, torch
from loc_force import load, MLP, report
B, C = "20261128_125820", "20261128_182801"
Xb, Yb, _ = load(B)
Xc, Yc, pc = load(C)
presses = np.unique(pc)
rng = np.random.default_rng(0)
order = rng.permutation(presses)
test_p = order[:30]                  # 30 C presses always held out
pool = order[30:]
te = np.isin(pc, test_p)

base = MLP().fit(Xb, Yb)
print("train on B, test on C (30 held-out presses):")
report("zero-shot (no recalibration)", Yc[te], base.predict(Xc[te]))

def finetune(model, X, Y, epochs=300):
    import copy
    m = copy.deepcopy(model)
    x = torch.tensor((X - m.mx) / m.sx, dtype=torch.float32)
    y = torch.tensor((Y - m.my) / m.sy, dtype=torch.float32)
    opt = torch.optim.Adam(m.net.parameters(), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad(); ((m.net(x) - y) ** 2).mean().backward(); opt.step()
    return m

for k in (5, 10, 20, 30):
    tr = np.isin(pc, pool[:k])
    report(f"B + recal on {k} C presses", Yc[te], finetune(base, Xc[tr], Yc[tr]).predict(Xc[te]))
    report(f"C only, {k} presses", Yc[te], MLP().fit(Xc[tr], Yc[tr]).predict(Xc[te]))
