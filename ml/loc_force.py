"""Location + force from the 15 field readings, ReSkin-style numbers (RMS error in mm and N).
Samples = every load/unload step with force >= MIN_G (one press gives many samples).
Cross-sheet: train on the other sheets of the same skin, test on one sheet.
Ground truth: press location = commanded offset (off_x, off_y) from the indenter, force = load cell."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import torch
from torch import nn
from itertools import combinations_with_replacement

DATA = Path(r"C:\cood\ZZZSchoolStudying\RoboticsSelfStudy\ElectronicSkinStudy\data\collect")
COLS = [f"d{a}_{c}_mT" for c in ["ctr", "rgt", "lft", "far", "near"] for a in "XYZ"]
MIN_G = 20
G_TO_N = 9.81e-3

def load(run, families=None):
    st = pd.read_csv(DATA / run / "steps.csv")
    st = st[st.phase.isin(["load", "unload"]) & (st.F_g_est >= MIN_G)]
    if families:
        st = st[st.label.str.split("_").str[0].isin(families)]
    X = st[COLS].to_numpy()
    Y = np.column_stack([st.off_x_mm, st.off_y_mm, st.F_g_est * G_TO_N])
    return X, Y, st.press.to_numpy()

class Poly:
    """Ridge regression on degree-2 polynomial features (simple, no tuning)."""
    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        A = self._f(X)
        self.W = np.linalg.solve(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ Y)
        return self
    def _f(self, X):
        Z = (X - self.mu) / self.sd
        q = [Z[:, i] * Z[:, j] for i, j in combinations_with_replacement(range(Z.shape[1]), 2)]
        return np.column_stack([np.ones(len(Z)), Z] + q)
    def predict(self, X):
        return self._f(X) @ self.W

class MLP:
    def fit(self, X, Y, epochs=1500):
        torch.manual_seed(0)
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-9
        self.my, self.sy = Y.mean(0), Y.std(0) + 1e-9
        x = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        y = torch.tensor((Y - self.my) / self.sy, dtype=torch.float32)
        self.net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                                 nn.Linear(128, Y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            opt.zero_grad(); loss = ((self.net(x) - y) ** 2).mean(); loss.backward(); opt.step(); sched.step()
        return self
    def predict(self, X):
        with torch.no_grad():
            p = self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy()
        return p * self.sy + self.my

def models():
    return {"poly": Poly(), "mlp": MLP()}

def report(tag, Yt, P):
    loc = np.sqrt(((P[:, :2] - Yt[:, :2]) ** 2).sum(1))
    f = np.abs(P[:, 2] - Yt[:, 2])
    within1 = (np.abs(P[:, :2] - Yt[:, :2]) <= 1).all(1).mean()
    print(f"   {tag:28s} loc RMS {np.sqrt((loc**2).mean()):.2f} mm (median {np.median(loc):.2f}), "
          f"within +-1 mm {within1*100:3.0f}% | force RMS {np.sqrt(((P[:,2]-Yt[:,2])**2).mean()):.3f} N "
          f"(~{np.sqrt(((P[:,2]-Yt[:,2])**2).mean())/G_TO_N:.0f} g), n={len(Yt)}")

if __name__ == "__main__":
    SETS = {
        "G (old rig)": {"V3": "20261129_131220", "V4": "20261129_123044", "V5": "20261129_001204"},
        "C (old rig)": {"V4": "20261128_214631", "V5": "20261128_225015"},
    }
    for fams, ftag in ((["sphere"], "spheres only"), (None, "all indenters")):
        print(f"\n=== {ftag}, cross-sheet ===")
        for skin, runs in SETS.items():
            print(f"-- skin {skin}")
            for test in runs:
                Xtr = np.vstack([load(r, fams)[0] for s, r in runs.items() if s != test])
                Ytr = np.vstack([load(r, fams)[1] for s, r in runs.items() if s != test])
                Xte, Yte, _ = load(runs[test], fams)
                for name, m in models().items():
                    m.fit(Xtr, Ytr)
                    report(f"test {test} [{name}]", Yte, m.predict(Xte))
