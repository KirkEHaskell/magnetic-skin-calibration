"""PHYSICS SKIN SIMULATOR (Dec 5 2026): random synthetic copies of skin I, magnet by magnet.

Idea: the probes tell us how ONE magnet MOVES when the skin is pressed (it sinks, slides, tilts).
Where the magnet sits and how it is turned decides what the chips then read, and that part is just
a dipole formula. So:
  1. MOTION: for every probe press step, solve the magnet pose from the 15 readings (dipole fit,
     same as pose_invert.py): rest pose once, then position (3) + tilt (2) per step.
  2. MOTION MODELS: one small net per site: (indenter, contact point RELATIVE TO THE MAGNET, depth,
     load/unload) -> (dx, dy, dz, tilt_x, tilt_y) of the magnet. Plus the pooled force model.
  3. SIMULATOR: a random skin = 5 magnets, each with its own rest position (nominal site +- a bit),
     height, tilt, strength, pole, and one stiffness factor for the skin. A press moves every
     magnet by its site's motion model (evaluated where the press is relative to THAT magnet,
     scaled by stiffness), and the readings are the sum of the 5 dipole fields (+ noise).
     dB = field(pressed) - field(rest), exactly what collect_fast logs.

Frames: chip coords rgt=+x, far=+y; contact point = (-off_x, +off_y) (verified Dec 5).
Outputs keep the run files' raw off_x/off_y as labels (same as every other ML script).

Run:  python ml/skin_sim.py            fits motion (cached in ml/out/motion_*.csv), trains motion
                                       models, checks the simulator against every probe and K,
                                       saves ml/out/skin_sim.pt
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch  # noqa: E402
torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from response_model import (CH, COLS, DC, LABS, PROBES, DROP, DATA, OUT, features, fit, predict,  # noqa: E402
                            rel_err, split, score_mask, Net)

POS = np.array([[0, 0, 0], [7, 0, 0], [-7, 0, 0], [0, 7, 0], [0, -7, 0]], float)  # chip ctr rgt lft far near
SITE = {c: POS[i, :2] for i, c in enumerate(CH)}
MOT = ["dx", "dy", "dz", "tx", "ty"]          # mm, mm, mm, rad, rad (tilt = moment direction change)


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


# ------------------------------------------------------------------ dipole field, batched
def dipole(p, m):
    """p (..., 3) magnet position, m (..., 3) moment [mT*mm^3] -> field (..., 15) at the 5 chips [mT]."""
    r = POS - p[..., None, :]                        # (..., 5, 3)
    d = np.linalg.norm(r, axis=-1, keepdims=True)
    rh = r / d
    B = (3 * (rh * m[..., None, :]).sum(-1, keepdims=True) * rh - m[..., None, :]) / d ** 3
    return B.reshape(*B.shape[:-2], 15)


def moment(mag, tx, ty, pole=-1.0):
    """moment of strength mag along pole*z, tilted by (tx, ty) [rad]; pole -1 points down (as skin I)."""
    mag, tx, ty, pole = (np.asarray(v, float) for v in (mag, tx, ty, pole))
    v = np.stack([np.sin(tx) * np.cos(ty), np.sin(ty) + 0 * tx, np.cos(tx) * np.cos(ty)], -1)
    return (mag * pole)[..., None] * v


def rest_fit(B):
    """15 rest readings of a single-magnet probe -> (x, y, z, tx, ty, mag, pole, bg(3))."""
    from scipy.optimize import least_squares
    pole = -1.0 if B[2::3].sum() < 0 else 1.0   # rough; refined by the free moment fit
    f = lambda q: dipole(q[:3], q[3:6]) + np.tile(q[6:9], 5) - B
    best = None
    for x0, y0 in POS[:, :2]:
        r = least_squares(f, [x0, y0, 4.2, 0, 0, 250.0 * pole, 0, 0, 0])
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    mag = np.linalg.norm(q[3:6]); pole = np.sign(q[5])
    tx, ty = np.arcsin(np.clip(pole * q[3] / mag, -1, 1)), 0.0
    ty = np.arcsin(np.clip(pole * q[4] / mag, -1, 1))
    tx = np.arcsin(np.clip(pole * q[3] / mag / np.cos(ty), -1, 1))
    return dict(x=q[0], y=q[1], z=q[2], tx=tx, ty=ty, mag=mag, pole=pole, bg=q[6:9],
                rms=np.sqrt(np.mean(best.fun ** 2)))


def pose_batch(Y, r0, iters=12):
    """Y (n, 15) readings -> per-row (x, y, z, tx, ty) with mag, pole, bg fixed at the rest fit.
    Batched Gauss-Newton (Levenberg damping), numerical Jacobian."""
    n = len(Y)
    s = np.tile([r0["x"], r0["y"], r0["z"], r0["tx"], r0["ty"]], (n, 1)).astype(float)
    mag = np.full(n, r0["mag"]); bg = np.tile(r0["bg"], 5)
    F = lambda s: dipole(s[:, :3], moment(mag, s[:, 3], s[:, 4], r0["pole"])) + bg - Y
    lam = np.full(n, 1e-3)
    h = np.array([1e-4, 1e-4, 1e-4, 1e-5, 1e-5])
    for _ in range(iters):
        f0 = F(s)
        J = np.stack([(F(s + np.eye(5)[j] * h[j]) - f0) / h[j] for j in range(5)], -1)   # (n, 15, 5)
        A = J.transpose(0, 2, 1) @ J
        g = J.transpose(0, 2, 1) @ f0[..., None]
        step = -np.linalg.solve(A + lam[:, None, None] * np.eye(5) * (np.trace(A, axis1=1, axis2=2)[:, None, None] / 5 + 1e-9),
                                g)[..., 0]
        s_new = s + step
        better = (F(s_new) ** 2).sum(1) < (f0 ** 2).sum(1)
        s[better] = s_new[better]
        lam = np.where(better, lam / 3, lam * 5)
    res = np.sqrt((F(s) ** 2).mean(1))
    return s, res


# ------------------------------------------------------------------ step 1: motion per probe step
def probe_motion(site, force=False):
    run, first = PROBES[site]
    cache = OUT / f"motion_{site}_{run}.csv"
    if cache.exists() and not force:
        d = pd.read_csv(cache)
        return d, eval(open(cache.with_suffix(".rest")).read(), {"array": np.array, "np": np})
    st = pd.read_csv(DATA / run / "steps.csv")
    st = st[~st.press.isin(DROP.get(run, []))]
    if first:
        st = st[st.press <= first]
    B = st[st.phase == "baseline"][COLS].mean().to_numpy()
    r0 = rest_fit(B)
    s = st[st.phase.isin(["load", "unload"]) & st.label.isin(LABS)].copy()
    Y = B + s[DC].to_numpy(float)
    P, res = pose_batch(Y, r0)
    for j, k in enumerate(MOT):
        P0 = [r0["x"], r0["y"], r0["z"], r0["tx"], r0["ty"]][j]
        s[k] = P[:, j] - P0
    s["res_uT"] = res * 1000
    s["cx"], s["cy"] = -s.off_x_mm, s.off_y_mm
    s["unl"] = (s.phase == "unload").astype(float)
    keep = ["press", "label", "phase", "off_x_mm", "off_y_mm", "cx", "cy", "depth_mm", "unl", "F_g_est"] + MOT + ["res_uT"] + DC
    s[keep].to_csv(cache, index=False)
    r0s = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in r0.items()}
    open(cache.with_suffix(".rest"), "w").write(repr(r0s))
    return s[keep], r0s


# ------------------------------------------------------------------ the simulator
class SkinSim:
    """Load with SkinSim.load(); then sim.skin(rng) -> random skin params, sim.press(skin, ...) -> dB, F."""

    def __init__(self, motion_states, force_state, mot_scale, rests, nin):
        self.mm = {}
        for c, sd in motion_states.items():
            m = Net(nin, 5); m.load_state_dict(sd); m.eval(); self.mm[c] = m
        self.fm = Net(nin, 1); self.fm.load_state_dict(force_state); self.fm.eval()
        self.mot_scale = np.asarray(mot_scale, float)
        self.rests = rests

    @classmethod
    def load(cls, path=OUT / "skin_sim.pt"):
        d = torch.load(path, weights_only=False)
        return cls(d["motion"], d["force"], d["mot_scale"], d["rests"], d["nin"])

    # ---- random skin
    def skin(self, rng, pos_sd=0.25, z_mean=4.12, z_sd=0.12, tilt_max_deg=12.0, mag_mean=215.0, mag_sd=0.12,
             p_flip=0.0, stiff_sd=0.12, real=False):
        """real=True: the five probes' own fitted rest poses (the 'sum of probes' skin)."""
        if real:
            R = self.rests
            return dict(xy=np.array([[R[c]["x"], R[c]["y"]] for c in CH]), z=np.array([R[c]["z"] for c in CH]),
                        t=np.array([[R[c]["tx"], R[c]["ty"]] for c in CH]), mag=np.array([R[c]["mag"] for c in CH]),
                        pole=np.array([R[c]["pole"] for c in CH]), stiff=1.0)
        a = rng.uniform(0, 2 * np.pi, 5); tm = np.radians(tilt_max_deg) * np.sqrt(rng.uniform(0, 1, 5))
        return dict(xy=POS[:, :2] + rng.normal(0, pos_sd, (5, 2)), z=z_mean + rng.normal(0, z_sd, 5),
                    t=np.c_[tm * np.cos(a), tm * np.sin(a)], mag=mag_mean * np.exp(rng.normal(0, mag_sd, 5)),
                    pole=np.where(rng.random(5) < p_flip, 1.0, -1.0), stiff=float(np.exp(rng.normal(0, stiff_sd))))

    # ---- presses
    def motion(self, site, lab, cx, cy, depth, unl, xy_mag):
        """magnet motion (n, 5) for presses at chip-coord contact (cx, cy), relative to the magnet's
        ACTUAL rest xy (the site models were trained relative to their probe's fitted magnet)."""
        rx = self.rests[site]
        px = cx - xy_mag[0] + rx["x"]; py = cy - xy_mag[1] + rx["y"]
        return predict(self.mm[site], features(lab, px, py, depth, unl)) * self.mot_scale

    def press(self, sk, lab, off_x, off_y, depth, unl, noise_uT=3.0, rng=None):
        """dB (n, 15) and force (n,) for press steps given in the run files' raw off_x/off_y."""
        cx, cy = -np.asarray(off_x, float), np.asarray(off_y, float)
        n = len(cx); dB = np.zeros((n, 15))
        # stiffness: a stiffer skin moves its magnets less for the same depth and pushes back harder
        for i, c in enumerate(CH):
            mv = self.motion(c, lab, cx, cy, depth, unl, sk["xy"][i]) / sk["stiff"]
            p0 = np.r_[sk["xy"][i], sk["z"][i]]
            m0 = moment(np.array([sk["mag"][i]]), np.array([sk["t"][i, 0]]), np.array([sk["t"][i, 1]]), sk["pole"][i])[0]
            p1 = p0 + mv[:, :3]
            m1 = moment(np.full(n, sk["mag"][i]), sk["t"][i, 0] + mv[:, 3], sk["t"][i, 1] + mv[:, 4], sk["pole"][i])
            dB += dipole(p1, m1) - dipole(p0, m0)
        F = predict(self.fm, features(lab, cx, cy, depth, unl))[:, 0] * sk["stiff"]
        if noise_uT and rng is not None:
            dB += rng.normal(0, noise_uT / 1000, dB.shape)
        return dB, F

    def rest(self, sk):
        """the skin's RESTING field (15,) at the chips: sum of the 5 magnets' dipoles at their rest poses."""
        out = np.zeros(15)
        for i in range(5):
            m0 = moment(np.array([sk["mag"][i]]), np.array([sk["t"][i, 0]]), np.array([sk["t"][i, 1]]), sk["pole"][i])[0]
            out += dipole(np.r_[sk["xy"][i], sk["z"][i]], m0)
        return out


# ------------------------------------------------------------------ build + checks
if __name__ == "__main__":
    low_priority()
    OUT.mkdir(exist_ok=True)
    mot, rests = {}, {}
    print("1. MAGNET MOTION from the probes (dipole pose per press step)")
    for c in CH:
        d, r0 = probe_motion(c, force="--refit" in sys.argv)
        mot[c], rests[c] = d, r0
        big = d[(d.phase == "load") & (d.depth_mm >= 0.5)]
        print(f"   {c:4s} rest x {r0['x']:+.2f} y {r0['y']:+.2f} z {r0['z']:.2f} tilt {np.degrees(np.hypot(r0['tx'], r0['ty'])):4.1f} deg"
              f" |m| {r0['mag']:.0f} pole {'+' if r0['pole'] > 0 else '-'} (rest fit {r0['rms']*1000:.0f} uT) | per-step fit"
              f" median {d.res_uT.median():.1f} uT; deep steps: max sink {-big.dz.min():.2f} mm, max slide"
              f" {np.hypot(big.dx, big.dy).max():.2f} mm, max tilt {np.degrees(np.hypot(big.tx, big.ty)).max():.1f} deg")

    allM = np.vstack([d[MOT].to_numpy() for d in mot.values()])
    mot_scale = allM.std(0)
    print("\n2. MOTION MODELS (one per site, contact relative to the magnet) + pooled force model")
    states, sim_err = {}, {}
    for c in CH:
        d = mot[c]; tr, te = split(d)
        X = features(d.label.to_numpy(), d.cx.to_numpy(), d.cy.to_numpy(),
                     d.depth_mm.to_numpy(), d.unl.to_numpy())
        Y = (d[MOT].to_numpy() / mot_scale).astype(np.float32)
        m = fit(X[tr], Y[tr], steps=int(os.environ.get("MSTEPS", 8000)))
        states[c] = m.state_dict()
        k = te & score_mask(d)
        print(f"   {c:4s} motion held-out rel.err {rel_err(predict(m, X[k]), Y[k]) * 100:4.1f}%  ({tr.sum()} train steps)")
    Fx = np.vstack([features(d.label.to_numpy(), d.cx.to_numpy(), d.cy.to_numpy(), d.depth_mm.to_numpy(), d.unl.to_numpy())
                    for d in mot.values()])
    Fy = np.concatenate([d.F_g_est.to_numpy() for d in mot.values()])[:, None].astype(np.float32)
    te = np.random.default_rng(2).random(len(Fx)) < 0.15
    mF = fit(Fx[~te], Fy[~te], steps=4000)
    print(f"   force held-out RMS {np.sqrt(((predict(mF, Fx[te]) - Fy[te]) ** 2).mean()):.1f} g")
    torch.save(dict(motion=states, force=mF.state_dict(), mot_scale=mot_scale, rests=rests, nin=Fx.shape[1]),
               OUT / "skin_sim.pt")
    sim = SkinSim.load()

    print("\n3. CHECK: simulate each probe (its fitted rest pose, motion models, dipole) vs its real held-out dB")
    for i, c in enumerate(CH):
        d = mot[c]; _, te = split(d); k = te & score_mask(d)
        sk = sim.skin(None, real=True)
        # only this probe's magnet: zero the other four
        sk1 = {**sk, "mag": np.where(np.arange(5) == i, sk["mag"], 0.0)}
        dk = d[k]
        P, _ = sim.press(sk1, dk.label.to_numpy(), dk.off_x_mm.to_numpy(), dk.off_y_mm.to_numpy(),
                         dk.depth_mm.to_numpy(), dk.unl.to_numpy(), noise_uT=0)
        print(f"   {c:4s} simulated vs real: rel.err {rel_err(P, dk[DC].to_numpy()) * 100:4.1f}%"
              f"   (direct field model on the same presses: see response_model.py, 7-15%)")

    print("\n4. CHECK on K (5 magnets, never used): sum of the 5 probes' simulated magnets vs K's real dB")
    st = pd.read_csv(DATA / "20261203_001047" / "steps.csv")
    s = st[(st.phase == "load") & st.label.isin(LABS) & (st.depth_mm >= 0.3)]
    sk = sim.skin(None, real=True)
    P, F = sim.press(sk, s.label.to_numpy(), s.off_x_mm.to_numpy(), s.off_y_mm.to_numpy(), s.depth_mm.to_numpy(),
                     np.zeros(len(s)), noise_uT=0)
    Q = s[DC].to_numpy()
    r2 = 1 - ((P - Q) ** 2).sum() / ((Q - Q.mean(0)) ** 2).sum()
    print(f"   K from simulated probes: R2 {r2:.2f}, rel.err {rel_err(P, Q) * 100:.0f}%"
          f"  (kNN sum of real probe data: R2 0.80, 0.84 strength-scaled)")
    KB = st[st.phase == "baseline"][COLS].mean().to_numpy()
    print("   K rest Bz:", np.round(KB[2::3], 2))
    print("\nsaved", OUT / "skin_sim.pt")
