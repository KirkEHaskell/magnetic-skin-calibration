"""Could a different skin tell a 3 mm sphere from an 8 mm sphere? A quick physics model.

Model (textbook, approximate):
  - Contact: Hertz. A sphere pressed with force F into a soft half-space makes a round patch of
    radius a = (3 F R / 4 E*)^(1/3) with a dome-shaped pressure. E* = E / (1 - nu^2).
  - Rubber: linear elastic half-space (Boussinesq): the displacement at each magnet is the sum
    of point-load solutions over the patch. The magnet also tilts with the rubber around it
    (half the curl of the displacement).
  - Field: each magnet is a point dipole; every chip sees all 5 magnets.
  - Calibrated to skin B (VARIETY 3, 300 g): the dipole strength to the resting field
    (ctr Bz ~5.6 mT), and the rubber stiffness E to the median center-chip signal for
    sphere_d8 (314 uT). The 3 mm sphere and the outer chips are then a check of the model.

The question for every design: take a 3 mm sphere press at some spot and force. Can an 8 mm
sphere press at ANY spot and force (within reason) produce nearly the same 15 numbers? The
leftover difference after that best match ("residual") is what a model could use to tell
them apart. Compare it with the unexplained scatter between presses in the real data
(~30-50 uT, mostly copy-to-copy and offset effects) and the sensor noise (~2 uT per sample).

Limits (so read the numbers as a ranking, not a prediction):
  - half-space: ignores the rigid board under the 5 mm skin (real displacements are smaller,
    more so for thin skins) and the printed structure (solid top layers spread the load like
    a plate, infill is not a uniform solid)
  - small-strain linear elasticity: flagged when a magnet would move > 30 % of its depth
  - no friction, perfect spheres, point-dipole magnets

Run:  python sim/sphere_resolution.py      (writes sim/out/sphere_resolution.txt)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cad"))
import reskin_board as rb  # noqa: E402

CHIPS = {"ctr": rb.CHIPS["U1"], "rgt": rb.CHIPS["U3"], "lft": rb.CHIPS["U5"],
         "far": rb.CHIPS["U2"], "near": rb.CHIPS["U4"]}
NAMES = list(CHIPS)
SENSE_Z = rb.CHIP_SIZE[2] - 0.36        # sensing point above the board top (bench fit)
NU = 0.45
G_FORCE = 9.81e-3                       # N per gram

# measured on skin B, VARIETY 3, 280-320 g (median |dB| per chip axis, uT; X Y Z per chip)
MEAS = {"sphere_d8": [76, 37, 314, 9, 8, 13, 29, 11, 32, 10, 10, 25, 14, 20, 7],
        "sphere_d3": [54, 78, 335, 13, 11, 16, 19, 11, 31, 10, 18, 27, 14, 32, 15]}
REST_CTR_BZ = 5.6                       # mT, skin B at rest


class Skin:
    def __init__(self, above_chip=5.0, mag_depth=1.5, e_scale=1.0, E=None, m=None):
        """above_chip: TPU above the chip tops; mag_depth: magnet CENTER below the surface."""
        self.H = rb.CHIP_SIZE[2] + above_chip        # skin top above the board
        self.zm = self.H - mag_depth                 # magnet centers
        self.mag_depth = mag_depth
        self.E = E * e_scale if E else None
        self.mag_xy = np.array(list(CHIPS.values()))
        self.sens = np.array([[x, y, SENSE_Z] for x, y in CHIPS.values()])
        self.m = m                                   # dipole moment along -z (field units)

    # ---- field ----
    def field(self, pos, mom):
        """Field at the 5 chips (mT) from dipoles at pos (5, 3) with moments mom (5, 3)."""
        r = self.sens[:, None, :] - pos[None, :, :]   # chip, magnet, xyz
        d = np.linalg.norm(r, axis=2)[..., None]
        rh = r / d
        mr = (mom[None] * rh).sum(2, keepdims=True)
        return ((3 * mr * rh - mom[None]) / d ** 3).sum(1)  # chip, xyz

    def rest(self):
        pos = np.c_[self.mag_xy, np.full(5, self.zm)]
        mom = np.tile([0, 0, -self.m], (5, 1))
        return pos, mom

    # ---- rubber ----
    def patch(self, R, F_g, n=9):
        """Hertz contact: point loads (x, y, P in N) for a sphere of radius R (mm) at the origin."""
        F = F_g * G_FORCE
        Es = self.E / (1 - NU ** 2)                   # N/mm^2 = MPa
        a = (3 * F * R / (4 * Es)) ** (1 / 3)
        g = np.linspace(-a, a, 2 * n + 1)
        X, Y = np.meshgrid(g, g)
        r2 = X ** 2 + Y ** 2
        w = np.sqrt(np.clip(1 - r2 / a ** 2, 0, None))
        w = w / w.sum() * F
        k = w > 0
        return X[k], Y[k], w[k], a

    def disp(self, pts, loads):
        """Boussinesq displacement (board frame, mm) at points pts (k, 3) from surface loads."""
        lx, ly, P = loads
        Gmod = self.E / (2 * (1 + NU))
        dx = pts[:, None, 0] - lx[None]
        dy = pts[:, None, 1] - ly[None]
        z = self.H - pts[:, None, 2]                  # depth below the surface
        r = np.sqrt(dx ** 2 + dy ** 2) + 1e-9
        rho = np.sqrt(r ** 2 + z ** 2)
        c = P[None] / (4 * np.pi * Gmod)
        ur = c * (r * z / rho ** 3 - (1 - 2 * NU) * r / (rho * (rho + z)))
        udown = c * (z ** 2 / rho ** 3 + 2 * (1 - NU) / rho)
        return np.stack([(ur * dx / r).sum(1), (ur * dy / r).sum(1), -udown.sum(1)], 1)

    def signal(self, R, x, y, F_g):
        """dB (uT, 15 numbers, X Y Z per chip) for a sphere at (x, y) mm, F_g grams; max magnet move."""
        lx, ly, P, _ = self.patch(R, F_g)
        loads = (lx + x, ly + y, P)
        pos, mom = self.rest()
        u = self.disp(pos, loads)
        h = 0.02                                      # tilt = half the curl of u
        grads = []
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            grads.append((self.disp(pos + e, loads) - self.disp(pos - e, loads)) / (2 * h))
        J = np.stack(grads, 2)                        # magnet, u component, d/dk
        w = 0.5 * np.stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]], 1)
        mom2 = mom + np.cross(w, mom)
        dB = self.field(pos + u, mom2) - self.field(pos, mom)
        return dB.reshape(-1) * 1000, np.linalg.norm(u, axis=1).max()


def calibrate():
    s = Skin(E=1.0, m=1.0)
    pos, mom = s.rest()
    m = REST_CTR_BZ / abs(s.field(pos, mom)[0, 2])
    lo, hi = 0.01, 1000.0                             # E in MPa, bisection on the median signal
    offs = disk(200, 3.0, seed=1)
    for _ in range(40):
        E = np.sqrt(lo * hi)
        s = Skin(E=E, m=m)
        med = np.median([abs(s.signal(4.0, x, y, 300)[0][2]) for x, y in offs])
        if med > MEAS["sphere_d8"][2]:
            lo = E
        else:
            hi = E
    return E, m


def disk(n, r, seed=0):
    rng = np.random.default_rng(seed)
    a, rr = rng.uniform(0, 2 * np.pi, n), r * np.sqrt(rng.uniform(0, 1, n))
    return np.c_[rr * np.cos(a), rr * np.sin(a)]


def residual(s, x, y, F=300.0):
    """3 mm sphere at (x, y, F): the best 8 mm sphere match over spot and force. uT (norm of 15)."""
    b3, _ = s.signal(1.5, x, y, F)

    def cost(p):
        b8, _ = s.signal(4.0, p[0], p[1], p[2])
        return np.sum((b3 - b8) ** 2)
    raw = np.sqrt(cost([x, y, F]))
    best = min((minimize(cost, x0, method="Nelder-Mead",
                         options=dict(xatol=1e-3, fatol=1e-6, maxiter=400)) for x0 in
                ([x, y, F], [x, y, 0.8 * F], [x, y, 1.25 * F])), key=lambda r: r.fun)
    return raw, np.sqrt(best.fun), best.x


def main():
    out = []

    def say(t=""):
        print(t, flush=True)
        out.append(t)

    E, m = calibrate()
    say(f"calibrated to skin B: rubber E = {E:.2f} MPa (effective, printed TPU), dipole strength set so "
        f"ctr Bz = {REST_CTR_BZ} mT at rest")
    s = Skin(E=E, m=m)
    offs = disk(200, 3.0, seed=1)
    say("\ncheck against skin B, median |dB| at 300 g over spots within 3 mm (uT; ctr X Y Z, then outer chips' Z):")
    for lab, R in (("sphere_d8", 4.0), ("sphere_d3", 1.5)):
        v = np.median([np.abs(s.signal(R, x, y, 300)[0]) for x, y in offs], 0)
        meas = MEAS[lab]
        say(f"  {lab}: sim  ctr {v[0]:4.0f} {v[1]:4.0f} {v[2]:4.0f} | rgt Z {v[5]:3.0f} lft Z {v[8]:3.0f} "
            f"far Z {v[11]:3.0f} near Z {v[14]:3.0f}")
        say(f"  {'':9}  real ctr {meas[0]:4.0f} {meas[1]:4.0f} {meas[2]:4.0f} | rgt Z {meas[5]:3.0f} "
            f"lft Z {meas[8]:3.0f} far Z {meas[11]:3.0f} near Z {meas[14]:3.0f}")

    designs = [  # (name, TPU above chip, magnet center depth, stiffness factor)
        ("skin B now (5 mm, magnets 1.5 deep)", 5.0, 1.5, 1.0),
        ("2x softer", 5.0, 1.5, 0.5),
        ("4x softer", 5.0, 1.5, 0.25),
        ("8x softer", 5.0, 1.5, 0.125),
        ("16x softer", 5.0, 1.5, 1 / 16),
        ("magnets shallower (1.0 deep)", 5.0, 1.0, 1.0),
        ("magnets shallower (0.75 deep)", 5.0, 0.75, 1.0),
        ("thinner skin (3.5 mm, 1.5 deep)", 3.5, 1.5, 1.0),
        ("4x softer + 1.0 deep", 5.0, 1.0, 0.25),
        ("4x softer + 3.5 mm + 1.0 deep", 3.5, 1.0, 0.25),
        ("8x softer + 3.5 mm + 0.75 deep", 3.5, 0.75, 0.125),
    ]
    spots = disk(12, 2.0, seed=7)
    say("\n3 mm vs 8 mm sphere at 300 g, 12 spots within 2 mm of the center.")
    say("  raw = difference at the same spot and force; residual = after the 8 mm sphere is moved and")
    say("  pressed harder or softer to match as well as it can (what a model could actually use).")
    say("  Real scatter between presses on skin B ~30-50 uT; per-sample sensor noise ~2 uT.")
    say(f"\n{'design':<36}{'rest ctr Bz':>12}{'signal':>8}{'raw':>7}{'residual':>10}{'res/signal':>11}"
        f"{'patch d3/d8':>13}{'magnet move':>12}")
    for name, above, depth, ef in designs:
        d = Skin(above_chip=above, mag_depth=depth, E=E, e_scale=ef, m=m)
        pos, mom = d.rest()
        bz = abs(d.field(pos, mom)[0, 2])
        rows = [residual(d, x, y) for x, y in spots]
        raw = np.median([r[0] for r in rows])
        res = np.median([r[1] for r in rows])
        sig = np.median([np.linalg.norm(d.signal(1.5, x, y, 300)[0]) for x, y in spots])
        move = max(d.signal(1.5, x, y, 300)[1] for x, y in spots)
        a3, a8 = d.patch(1.5, 300)[3], d.patch(4.0, 300)[3]
        flag = "  (large strain: model unreliable)" if move > 0.3 * depth else ""
        warn = "  (rest field near the chip limit)" if bz > 40 else ""
        say(f"{name:<36}{bz:>9.1f} mT{sig:>6.0f}uT{raw:>6.0f}{res:>9.1f} {100 * res / sig:>8.1f} %"
            f"{2 * a3:>6.1f}/{2 * a8:.1f} mm{move:>9.2f} mm{flag}{warn}")
    say("\nsignal = size of the 3 mm sphere's 15-number change; patch = contact diameter (Hertz).")
    say("residual well above ~30-50 uT: a model has something to work with; below: the spheres look alike")
    say("once position and force are unknown, whatever the model.")
    (ROOT / "sim" / "out").mkdir(exist_ok=True)
    (ROOT / "sim" / "out" / "sphere_resolution.txt").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
