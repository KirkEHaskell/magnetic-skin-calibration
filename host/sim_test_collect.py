"""Offline test of host/collect_fast.py (or collect.py): fake printer with CONTINUOUS motion and
M410, fake skin + load cell stream (HX711 ~11 Hz with lag), virtual clock. Nothing real is opened.
usage (from host/): python sim_test_collect.py MODULE FLAGS... [--reps N] [--stall T] [--stiff] [--ctrlc T]
  e.g. python sim_test_collect.py collect_fast fast sweep group3 near low --reps 6
  MODULE = collect | collect_fast;  FLAGS: sweep group3 near low fast; --old-marlin = no start delay / M410 hold (the first sim)"""
import numpy as np
import builtins, math, random, sys, types, bisect
from pathlib import Path
sys.path.insert(0, r"C:\cood\ZZZSchoolStudying\RoboticsSelfStudy\ElectronicSkinStudy\host")
MOD = sys.argv[1]; FL = sys.argv[2:]
C = __import__(MOD)
STALL = float(FL[FL.index("--stall") + 1]) if "--stall" in FL else None
STIFF = "--stiff" in FL
CTRLC = float(FL[FL.index("--ctrlc") + 1]) if "--ctrlc" in FL else None
REPS = int(FL[FL.index("--reps") + 1]) if "--reps" in FL else 6

CLOCK = [1000.0]
C.time.time = lambda: CLOCK[0]
C.time.perf_counter = lambda: CLOCK[0]
C.time.sleep = lambda s: CLOCK.__setitem__(0, CLOCK[0] + s)
CMD_T, Z_MAX = 0.03, 10.0
START_DELAY = 0.02 if "--old-marlin" in FL else 0.19  # real: a move into an empty queue starts ~0.16-0.21 s late
CLEAN_S = 0.0 if "--old-marlin" in FL else 1.0      # real Marlin: after M410 it drops moves / holds M400 for 1 s
TRUE_TH, TRUE_T, A0, EYE_Z_ERR = math.radians(0.4), (110.0, 118.0), 52.0, 0.3
K_G_MM = 3000.0 if STIFF else 420.0   # g per mm of skin pushed into a tip


def head_to_sheet(hx, hy):
    x, y = hx - TRUE_T[0], hy - TRUE_T[1]
    c, s = math.cos(-TRUE_TH), math.sin(-TRUE_TH)
    return c * x - s * y, s * x + c * y


class FakePrinter:
    ep = False

    def __init__(self):
        self.segs = [(0.0, (0.0, 0.0, A0 + 60), (0.0, 0.0, A0 + 60), 0.0)]  # (t0, p0, p1, dur)
        self.rel, self.pending, self._buf = False, False, b""
        self.ser = types.SimpleNamespace(reset_input_buffer=lambda: None)
        self.stops, self.log, self.clean_until = 0, [], 0.0

    def pos_at(self, t):
        i = bisect.bisect_right([s[0] for s in self.segs], t) - 1
        t0, p0, p1, d = self.segs[max(i, 0)]
        a = 1.0 if d <= 0 else min(1.0, max(0.0, (t - t0) / d))
        return tuple(p0[k] + a * (p1[k] - p0[k]) for k in range(3))

    def seg_end(self):
        return self.segs[-1][0] + self.segs[-1][3]

    def send(self, cmd, timeout=15):
        CLOCK[0] += CMD_T
        w = cmd.split()
        self.log.append(cmd)
        if cmd == "G92 Z100" or w[0] in ("M84",):
            return ["ok"]
        if cmd == "M115":
            return ["FIRMWARE_NAME:fake", "Cap:EMERGENCY_PARSER:1", "ok"]
        if cmd == "G28 Y":
            p = self.pos_at(CLOCK[0]); self.segs.append((CLOCK[0], (p[0], 0.0, p[2]), (p[0], 0.0, p[2]), 0.0)); return ["ok"]
        if w[0] == "G90": self.rel = False
        elif w[0] == "G91": self.rel = True
        elif w[0] == "G1":
            assert CLOCK[0] >= self.seg_end() - 1e-9, "G1 sent while still moving"
            assert CLOCK[0] >= self.clean_until, "G1 sent within 1 s of M410 (real Marlin would DROP it)"
            cur = self.pos_at(CLOCK[0]); new = list(cur)
            feed = next((float(t[1:]) for t in w[1:] if t[0] == "F"), 1200)
            for t in w[1:]:
                i = "XYZ".find(t[0])
                if i >= 0:
                    v = float(t[1:]); new[i] = new[i] + v if self.rel else v
            dxy, dz = math.hypot(new[0] - cur[0], new[1] - cur[1]), abs(new[2] - cur[2])
            v = feed / 60
            dur = max(dxy / v, dz / min(v, Z_MAX)) + (0.1 if dxy > 0 or dz > 0.5 else 0.0)
            t0 = CLOCK[0] + START_DELAY
            self.segs.append((t0, cur, tuple(new), dur))
            if dxy > 0:
                check_hop(cur, tuple(new))
        elif w[0] == "M400":
            CLOCK[0] = max(CLOCK[0], self.seg_end(), self.clean_until)
        elif w[0] == "M114":
            p = self.pos_at(CLOCK[0])
            return [f"X:{p[0]:.2f} Y:{p[1]:.2f} Z:{p[2]:.2f} E:0.00 Count X:0", "ok"]
        return ["ok"]

    def write_raw(self, cmd):
        CLOCK[0] += 0.002
        if cmd == "M400": self.pending = True

    def poll_lines(self):
        if CTRLC is not None and T_PRESS0[0] > 0 and CLOCK[0] > T_PRESS0[0] + CTRLC and not self.__dict__.get("cc"):
            self.cc = True
            raise KeyboardInterrupt
        if self.pending and CLOCK[0] >= max(self.seg_end(), self.clean_until):
            self.pending = False
            return ["ok"]
        return []

    def quick_stop(self):
        self.stops += 1
        p = self.pos_at(CLOCK[0])
        self.segs.append((CLOCK[0], p, p, 0.0))
        self.clean_until = CLOCK[0] + CLEAN_S
        self.t_m410 = CLOCK[0]


P = FakePrinter()


def skin_at(t):
    hx, hy, hz = P.pos_at(t)
    px, py = head_to_sheet(hx, hy)
    return px, py + 17.0, hz - A0 + 0.5      # skin center (sheet), skin surface height (sheet)


def true_force(t):
    sx, sy, s_h = skin_at(t)
    f = 0.0
    for ind in C.load_indenters():
        if max(abs(sx - ind["x"]), abs(sy - ind["y"])) < 9.0 and s_h < C.TIP_H:
            f += K_G_MM * (C.TIP_H - s_h)
    if math.hypot(sx - C.PAD[0], sy - C.PAD[1]) < 4 and s_h < C.PAD[2]:
        f += K_G_MM * (C.PAD[2] - s_h)
    return f


HX_DT, HX_LAG = 0.09, 0.05
import json as _j
CPG = [430.0]
MON = dict(max_true_f=0.0)


class FakeStream:
    info = ["# fake"]

    def fn(self):
        t = CLOCK[0]
        if STALL is not None and t > T_PRESS0[0] + STALL and T_PRESS0[0] > 0:
            t = T_PRESS0[0] + STALL
        return int(t / HX_DT)

    def counts(self, n):
        f = true_force(n * HX_DT - HX_LAG)
        MON["max_true_f"] = max(MON["max_true_f"], f)
        return 150000 + CPG[0] * (f + random.gauss(0, 1.0))

    def latest(self):
        n = self.fn(); return self.counts(n), n

    def fresh_force(self, k=1, timeout=2):
        n0 = self.fn()
        CLOCK[0] += HX_DT * k
        if self.fn() - n0 < k:
            raise C.Abort("load cell stopped updating (fake stall)")
        return sum(self.counts(n0 + i + 1) for i in range(k)) / k

    def why_stopped(self, nan0=0):
        return "fake stall"

    def window(self, t0, t1):
        out, t = [], t0
        while t <= t1:
            f = true_force(t)
            b = [random.gauss(0, 0.003) + (-0.01 * f if j % 3 == 2 else 0.002 * f) for j in range(15)]
            n = min(int(t / HX_DT), self.fn())
            out.append((t, b, self.counts(n), n, 0))
            t += 1 / 43
        return out


def fake_jog(rig):
    pts = []
    for name, x, y, h in C.CAL_POINTS:
        c, s = math.cos(TRUE_TH), math.sin(TRUE_TH)
        hx = c * x - s * y + TRUE_T[0] + random.gauss(0, 0.1)
        hy = s * x + c * y + TRUE_T[1] + random.gauss(0, 0.1)
        hz = A0 + h + EYE_Z_ERR
        rig.move(z=rig.pos()[2]); rig.move(hx, hy, hz)
        pts.append((x, y, h, hx, hy, hz)); rig.lift(5)
    return pts


GUARD = [None]
HOPS = []


def check_hop(a, b):
    """Every XY move: skin height above the tips vs what the sheet model says that path needs
    (without HOP_MARGIN, i.e. the parts' real clearance incl. 1 mm sideways slack)."""
    if GUARD[0] is None:
        return
    sa, sb = head_to_sheet(a[0], a[1]), head_to_sheet(b[0], b[1])
    sa, sb = (sa[0], sa[1] + 17), (sb[0], sb[1] + 17)
    h = a[2] - A0 + 0.5 - C.TIP_H
    raw = GUARD[0].hop_need(sa, sb)[0] - C.S["HOP_MARGIN"]
    HOPS.append((h - raw, h, math.dist(sa, sb)))


answers = iter(["y", "0"])
builtins.input = lambda prompt="": next(answers, "")
C.INDENTER_CSV = C.SHEETS_DIR / "core_1.csv"; C.SHEET = "CORE 1"; C.load_cal(C.SHEETS_DIR / "core_1_cal.json")
C.S.update(HOVER_CHECK="off", REPS=REPS, OFFSET_MM=7.5, MAX_DEPTH=1.0, SEED=7)
if "fast" in FL: C.S.update(C.FAST)
if "sweep" in FL: C.S["SWEEP"] = 1
if "group3" in FL: C.S["GROUP"] = 3
if "near" in FL: C.S["ROUTE"] = "near"
if "low" in FL: C.S["LOW_HOPS"] = 1
REAL = C.ROOT
import tempfile
out_root = Path(tempfile.gettempdir()) / "collect_sim_out"
_gi = C.SheetModel.__init__


def _init(self, stem):
    r = C.ROOT; C.ROOT = REAL; _gi(self, stem); C.ROOT = r; GUARD[0] = self


C.SheetModel.__init__ = _init
C.ROOT = out_root
T_PRESS0 = [0.0]
_pf = {k: getattr(C, k) for k in ("press", "press_sweep") if hasattr(C, k)}
for k, f in _pf.items():
    def wrap(*a, _f=f, **kw):
        if T_PRESS0[0] == 0: T_PRESS0[0] = CLOCK[0]
        return _f(*a, **kw)
    setattr(C, k, wrap)
import io, contextlib
buf = io.StringIO()
rig = C.Rig(P, FakeStream())
args = types.SimpleNamespace(touchoff=True, dry_run=False, sheet="core_1", skin="SIM")
with contextlib.redirect_stdout(buf):
    try:
        out = C.run(rig, args, jog=fake_jog)
    except SystemExit as e:
        print("SystemExit", e); out = None
txt = buf.getvalue()
import json, pandas as pd
print("\n".join(l for l in txt.splitlines() if "STOPPED" in l or "lifting" in l or "per hour" in l or "Error" in l)[-600:])
s = json.loads((out / "session.json").read_text())
n = len(s["presses"])
print(f"{MOD} {' '.join(FL)}: {n} presses, virtual {(CLOCK[0] - T_PRESS0[0]) / max(n,1):.2f} s per press; stopped: {s.get('stopped')}")
print(f"  M410 quick stops {P.stops}; max TRUE force anywhere {MON['max_true_f']:.0f} g; final Z above tips "
      f"{P.pos_at(CLOCK[0])[2] - A0 + 0.5 - C.TIP_H:.2f} mm")
if HOPS:
    m = min(HOPS)
    print(f"  XY moves: {len(HOPS)}; worst clearance over the sheet model's need {m[0]:+.2f} mm (skin {m[1]:.2f} mm above tips, {m[2]:.1f} mm move); "
          f"heights used {sorted({round(h[1],1) for h in HOPS})[:8]}")
if n:
    pr = pd.DataFrame(s["presses"])
    print("  stops:", pr.stop.value_counts().to_dict(), " depth reached p5/50/95:", pr.depth_reached_mm.quantile([.05,.5,.95]).round(2).tolist(),
          " peak g p50/max:", round(pr.peak_g.median()), round(pr.peak_g.max()))
    st = pd.read_csv(out / "steps.csv")
    print("  steps per press:", st.groupby("phase").size().div(n).round(1).to_dict(), " samples rows:", sum(1 for _ in open(out / "samples.csv")) - 1)
    ld = st[st.phase == "load"]
    print("  load rows: depth 0..", ld.depth_mm.max(), " F at depth 0.5 ~", np.round(ld[(ld.depth_mm - 0.5).abs() < 0.05].F_g_est.median()), "g (K*0.5 =", K_G_MM * 0.5, ")")
    if "sweep_down" in pr:
        d = pd.DataFrame([x for x in pr.sweep_down if x]); d = d[d.z_stop_est.notna()]
        print("  sweep stop: time-estimated Z minus real Z: median %+.3f, max |%.3f| mm" % ((d.z_stop_est - d.z_end).median(), (d.z_stop_est - d.z_end).abs().max()))
    if "sweep_down" in pr and pr.sweep_down.notna().all() and "lag_s" in pr.sweep_down.iloc[0]:
        lg = lambda k: [x["lag_s"] for x in pr[k] if x]
        print("  measured lag s: down median %.3f, up median %.3f (fake START_DELAY %.2f)" % (np.median(lg("sweep_down")), np.median(lg("sweep_up")), START_DELAY))
    zc_true = C.TIP_H + A0 - 0.5
    e = pr.z_contact - zc_true
    print("  recorded contact Z minus TRUE contact Z: median %+.3f, p5/p95 %+.3f/%+.3f mm" % (e.median(), e.quantile(.05), e.quantile(.95)))
    # true depth past true contact at the deepest point
    print("  hop heights used:", pr.hop_mm.value_counts().to_dict(), " contact-nominal p5/50/95:", pr.contact_minus_nominal_mm.quantile([.05,.5,.95]).round(2).tolist())
