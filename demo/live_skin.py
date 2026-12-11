"""LIVE SKIN DEMO (Dec 7 2026): press the skin, watch the trained models' guesses in real time.

Reads the KB2040 running firmware/skin_force_stream (5 x MLX90393 + HX711 load cell), runs the
trained calibration models on every frame and shows, in the browser:
  * one map per model "panel": where the model thinks the contact is (heat blob; one dot per
    ensemble member) and how hard (grams), next to the load cell's reading,
  * a raw-sensor map (what the 5 chips see, no model),
  * a force trace (load cell vs every panel's guess).
Each panel picks its own model and calibration method, so two or three can be compared live.

NEVER talks to the printer: it only opens the KB2040 (USB vendor 0x239A) and refuses the printer's
USB vendor id (0x1A86). It sends nothing to the board, only reads. Nothing moves.

Run (from the project root):
  python demo/live_skin.py                    live, KB2040 found automatically
  python demo/live_skin.py --port COM5        live, explicit port
  python demo/live_skin.py --replay I75c      replay a recorded run (skin name or run id), with the
                                              true contact point drawn in; no hardware needed
then open http://localhost:8765

Keys in the page: Z = zero (nothing touching), space = pause replay.
Calibration methods per panel:
  none         k = 0, the model gets no presses of this skin
  rec5/rec20   k presses drawn from this skin's recorded run (needs the same skin on the same board)
  live         presses you record now: "Add calibration press", click a spot on a map, press there.
               x, y come from the click, force from the load cell.
Model "per-skin lookup" = k-nearest-neighbour table built from ALL presses of this skin's recorded
run: the classic "calibrate every copy with lots of data" baseline.
"""
import argparse, asyncio, functools, glob, http.server, json, math, os, re, sys, threading, time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "ml"))
import torch  # noqa: E402
torch.set_num_threads(2)
import overnight as ov  # noqa: E402
import style_all as sa  # noqa: E402
from loc_force import COLS, MIN_G, G_TO_N, DATA  # noqa: E402

CHIPS = ["ctr", "rgt", "lft", "far", "near"]
CHANNELS = [f"{a}_{c}" for c in CHIPS for a in "XYZ"]          # same order as COLS / sa.RAW
assert [c[1:-3] for c in COLS] == CHANNELS
KB2040_VID, PRINTER_VID, BAUD = 0x239A, 0x1A86, 115200
QUERY_N = 3            # samples averaged per query (~75 ms at 40 lines/s; training steps were averages)
IDLE_G = 5.0           # load cell below this = nothing touching (auto-zero allowed)
IDLE_MT = 0.04         # no load cell: largest |dB| below this = nothing touching
FPS = 25

# ------------------------------------------------------------------ skins / recorded runs
def skin_runs():
    """name -> first run, for every skin with CORE 1 / VARIETY sphere d3/d8 data the models know."""
    runs = {n: r[0] for n, r in sa.SKINS.items()}
    runs.update(ov.NEW)
    runs["I75g"] = "20261207_014136"
    runs.pop("K", None)                      # K is the locked hold-out: never used here either
    out = {}
    for n, r in runs.items():
        sj = DATA / r / "session.json"
        if not (DATA / r / "steps.csv").exists():
            continue
        board = json.load(open(sj)).get("board", "?") if sj.exists() else "?"
        out[n] = dict(run=r, board="B (PCBWay)" if "PCBWay" in str(board) else "A")
    return out


SKIN_RUNS = skin_runs()
_rec_cache = {}


def recorded(skin):
    """(steps with F >= MIN_G, rest) of the skin's recorded run, as the scoring uses them."""
    if skin not in _rec_cache:
        s, rest = sa.load_run(SKIN_RUNS[skin]["run"])
        _rec_cache[skin] = (s[s.F_g_est >= MIN_G].reset_index(drop=True), rest)
    return _rec_cache[skin]


# ------------------------------------------------------------------ model catalog
FAMILIES = [  # key, label, glob(s), description
    ("headlong", "Best: 3x training + careful copies", "night/headlong_*_s*.pt",
     "3x training steps, real skins I, J, I75a, I75b + the other careful copies + simulator"),
    ("xlong", "6x training", "night/xlong_s*.pt", "base data, 6x training steps"),
    ("long", "3x training", "night/long_s*.pt", "base data, 3x training steps"),
    ("longhuber", "3x training, Huber loss", "night/longhuber_s*.pt", "base data, 3x steps, Huber loss"),
    ("head", "Base + careful copies", "night/head_*_s*.pt", "real skins + the other careful copies + simulator"),
    ("abl_full", "Base (real + simulator)", "bench/abl_full_s*.pt", "real skins I, J, I75a, I75b + simulator"),
    ("abl_no_sim", "No simulator (real only)", "bench/abl_no_sim_s*.pt", "real skins only, no simulated copies"),
    ("abl_no_flip", "No pole flips in sim", "bench/abl_no_flip_s*.pt", "simulator without flipped magnets"),
    ("abl_no_rest", "No rest-field input", "bench/abl_no_rest_s*.pt", "model does not see the resting field"),
    ("abl_meanpool", "Mean-pool (no attention)", "bench/abl_meanpool_s*.pt", "simpler calibration encoder"),
    ("router", "Pole router", None, "rest field poles all like I -> no-flip model, else base"),
    ("unlab", "Unlabelled calibration", "night/unlab_s*.pt", "calibration presses used WITHOUT x, y, force"),
    ("unlabF", "Force-only calibration", "night/unlabF_s*.pt", "calibration presses with force but no x, y"),
    ("wide", "Wide model (256)", "night/wide_s*.pt", "attention width 256"),
    ("huber", "Huber loss", "night/huber_s*.pt", "base, Huber loss"),
    ("simmeas", "Sim: measured spread", "night/simmeas_s*.pt", "simulator randomization = measured spread"),
    ("simwide", "Sim: wide spread", "night/simwide_s*.pt", "simulator randomization wider than measured"),
    ("knn", "Per-skin lookup (no ML)", None,
     "k-nearest-neighbour table from ALL recorded presses of THIS skin (classic per-copy calibration)"),
]
for n in range(6):
    for kind in ("sim", "real"):
        FAMILIES.append((f"scale_n{n}_{kind}", f"Scaling: {n} real skin{'' if n == 1 else 's'}{' + sim' if kind == 'sim' else ' only'}",
                         f"bench/scale_n{n}_{kind}_*.pt", f"trained on {n} real skins" + (" + simulator" if kind == "sim" else "")))
FAM = {f[0]: f for f in FAMILIES}
_model_cache = {}


def load(f):
    f = str(f)
    if f not in _model_cache:
        _model_cache[f] = ov.load_model(f)
    return _model_cache[f]


def family_files(key, skin):
    """Model files of a family for this skin. Held-out families (head/headlong) use the variant
    that never saw this skin; for a skin none of them saw, all variants (bigger ensemble)."""
    g = FAM[key][2]
    if g is None:
        return []
    fs = sorted(glob.glob(str(ROOT / "ml" / "out" / g)))
    if key in ("head", "headlong"):
        mine = [f for f in fs if f"_{skin}_s" in Path(f).name]
        return mine or fs
    return fs


def catalog(skin):
    out = []
    for key, label, g, desc in FAMILIES:
        fs = family_files(key, skin) if g else []
        if g and not fs:
            continue
        trained = sorted({n for f in fs for n in load(f)[2]["names"]}) if fs else (
            ["I", "J", "I75a", "I75b"] if key == "router" else [])
        out.append(dict(key=key, label=label, desc=desc, n=len(fs) if g else (3 if key == "router" else 1),
                        trained=trained, seen=skin in trained))
    return out


# ------------------------------------------------------------------ sources
class SerialSource:
    """skin_force_stream reader (read only). sample = (t, B[15] mT, F counts or nan, Fn)."""

    def __init__(self, port):
        import serial
        import serial.tools.list_ports
        ports = {p.device: p for p in serial.tools.list_ports.comports()}
        if port is None:
            cand = [p.device for p in ports.values() if p.vid == KB2040_VID]
            if not cand:
                sys.exit("KB2040 not found (USB vendor 0x239A). Plug the skin board in, or use --replay.")
            port = cand[0]
        if port in ports and ports[port].vid == PRINTER_VID:
            sys.exit(f"{port} is the PRINTER (vendor 0x1A86). This demo never opens the printer.")
        self.name = f"live {port}"
        self.ser = serial.Serial(port, BAUD, timeout=0.5)
        self.samples = deque(maxlen=4000)
        self.info, self.error, self.lock = [], None, threading.Lock()
        self.cpg, self.sign = 430.0, 1.0      # same load cell scale the training labels used
        cal = ROOT / "host" / "force_cal.json"
        if cal.exists():
            self.cpg = json.loads(cal.read_text())["counts_per_g"]
        self.tare = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                line = self.ser.readline().decode(errors="replace").strip()
            except Exception as e:
                self.error = repr(e)
                return
            if not line:
                continue
            if line.startswith("#"):
                self.info.append(line); self.info = self.info[-20:]
                continue
            vals = {}
            for part in line.split(","):
                k, _, v = part.partition(":")
                try:
                    vals[k.strip()] = float(v)
                except ValueError:
                    pass
            if all(c in vals for c in CHANNELS):
                with self.lock:
                    self.samples.append((time.perf_counter(), [vals[c] for c in CHANNELS],
                                         vals.get("F", math.nan), int(vals.get("Fn", -1))))

    def recent(self, n):
        with self.lock:
            return list(self.samples)[-n:]

    def force_g(self):
        """load cell (g), tared at the last zero; None if the HX711 is not answering."""
        S = self.recent(40)
        F = [s[2] for s in S if not math.isnan(s[2])]
        if not F:
            return None
        if self.tare is None:
            self.tare = float(np.mean(F[-10:]))
        return self.sign * (float(np.mean(F[-2:])) - self.tare) / self.cpg

    def zero_force(self):
        F = [s[2] for s in self.recent(40) if not math.isnan(s[2])]
        if F:
            self.tare = float(np.mean(F[-12:]))

    def truth(self):
        return None

    def rate(self):
        S = self.recent(80)
        return (len(S) - 1) / (S[-1][0] - S[0][0]) if len(S) > 10 and S[-1][0] > S[0][0] else 0.0


class ReplaySource:
    """Plays a recorded run's samples.csv as if live (long gaps between presses shortened)."""

    def __init__(self, which, speed=1.0):
        run = SKIN_RUNS[which]["run"] if which in SKIN_RUNS else which
        self.skin = next((n for n, v in SKIN_RUNS.items() if v["run"] == run), None)
        d = pd.read_csv(DATA / run / "samples.csv")
        self.name = f"replay {self.skin or run}"
        self.B = d[[c + "_mT" for c in CHANNELS]].to_numpy()
        self.F = d.F_g_est.to_numpy()
        self.t = d.t_s.to_numpy()
        self.tx, self.ty = d.off_x_mm.to_numpy(), d.off_y_mm.to_numpy()
        self.lab, self.ph = d.label.astype(str).to_numpy(), d.phase.astype(str).to_numpy()
        self.speed, self.paused, self.i = speed, False, 0
        self.samples = deque(maxlen=4000)
        self.lock, self.error, self.info = threading.Lock(), None, []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            if self.paused:
                time.sleep(0.05); continue
            i = self.i
            with self.lock:
                self.samples.append((time.perf_counter(), list(self.B[i]), self.F[i], i))
            j = (i + 1) % len(self.t)
            dt = self.t[j] - self.t[i] if j else 0.5
            self.i = j
            time.sleep(min(max(dt, 0.0), 0.15) / self.speed)

    def recent(self, n):
        with self.lock:
            return list(self.samples)[-n:]

    def force_g(self):
        S = self.recent(2)
        return float(np.mean([s[2] for s in S])) if S else None

    def zero_force(self):
        pass                                   # recorded force is already tared per press

    def truth(self):
        S = self.recent(1)
        if not S:
            return None
        i = S[0][3]
        if self.ph[i] not in ("load", "unload") or self.F[i] < MIN_G:
            return None
        return dict(x=float(-self.tx[i]), y=float(self.ty[i]), label=self.lab[i])   # chip coords

    def rate(self):
        S = self.recent(80)
        return (len(S) - 1) / (S[-1][0] - S[0][0]) if len(S) > 10 and S[-1][0] > S[0][0] else 0.0


# ------------------------------------------------------------------ panels
class LiveCal:
    """Calibration presses recorded now: label x, y from a click, force from the load cell."""

    def __init__(self):
        self.presses, self.armed, self.frames = [], None, []

    def arm(self, x, y):
        self.armed, self.frames = (x, y), []

    def feed(self, dB, F):
        """called every frame; returns True when a press was just stored."""
        if self.armed is None:
            return False
        if F is not None and F >= MIN_G:
            self.frames.append((dB.copy(), F))
            return False
        if self.frames and (F is None or F < MIN_G * 0.5):
            fr = self.frames[:: max(1, len(self.frames) // 15)]
            x, y = self.armed
            X = np.array([f[0] for f in fr])
            Y = np.array([[-x, y, f[1] * G_TO_N] for f in fr])      # labels in run-file frame
            self.presses.append((X, Y))
            self.armed, self.frames = None, []
            return True
        return False

    def context(self):
        if not self.presses:
            return np.zeros((0, 15)), np.zeros((0, 3))
        return np.vstack([p[0] for p in self.presses]), np.vstack([p[1] for p in self.presses])


class Panel:
    def __init__(self, pid, model="headlong", calib="rec5", seeds="ens", draw=0):
        self.id, self.model, self.calib, self.seeds, self.draw = pid, model, calib, seeds, draw
        self.ctx_key, self.ctx, self.knn = None, None, None

    def cfg(self):
        return dict(model=self.model, calib=self.calib, seeds=self.seeds, draw=self.draw)

    def members(self, skin, rest):
        if self.model == "router":
            which = "abl_full" if ov.all_poles_like_I(rest) else "abl_no_flip"
            fs = sorted(glob.glob(str(ROOT / "ml" / "out" / "bench" / f"{which}_s*.pt")))
        else:
            fs = family_files(self.model, skin)
        if self.seeds == "one":
            fs = fs[:1]
        return [load(f) for f in fs]

    def context(self, skin, live):
        """(Xc, Yc) calibration presses for the chosen method."""
        if self.calib == "none" or skin is None and self.calib.startswith("rec"):
            return np.zeros((0, 15)), np.zeros((0, 3)), ""
        if self.calib == "live":
            Xc, Yc = live.context()
            return Xc, Yc, f"{len(live.presses)} live presses"
        k = int(self.calib[3:])
        key = (skin, k, self.draw)
        if self.ctx_key != key:
            s, _ = recorded(skin)
            pr = np.array(sorted(s.press.unique()))
            cid = np.random.default_rng(self.draw).choice(pr, min(k, len(pr)), replace=False)
            c = s[s.press.isin(cid)]
            self.ctx = (c[COLS].to_numpy(), np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N]),
                        f"{k} recorded presses of {skin} (draw {self.draw})")
            self.ctx_key = key
        return self.ctx

    def predict(self, dB, rest, skin, live):
        if self.model == "knn":
            if skin is None:
                return dict(members=[], mean=None, note="choose the skin on the board")
            if self.knn is None or self.knn[0] != skin:
                s, _ = recorded(skin)
                X = s[COLS].to_numpy(); sd = X.std(0) + 1e-6
                self.knn = (skin, X / sd, sd, np.column_stack([s.off_x_mm, s.off_y_mm, s.F_g_est]))
            _, X, sd, Y = self.knn
            d = np.linalg.norm(X - dB / sd, axis=1); nn = np.argsort(d)[:8]
            w = 1 / (d[nn] + 1e-3); p = (Y[nn] * w[:, None]).sum(0) / w.sum()
            return dict(members=[[float(-p[0]), float(p[1]), float(p[2])]],
                        mean=[float(-p[0]), float(p[1]), float(p[2])],
                        note=f"lookup table: all {s_n(skin)} recorded presses of {skin}")
        M = self.members(skin, rest)
        if not M:
            return dict(members=[], mean=None, note="no model files")
        Xc, Yc, note = self.context(skin, live)
        out = []
        for m, norm, spec in M:
            Y = Yc.copy()
            if len(Y) and np.isnan(Y[:, 2]).any():
                Y[np.isnan(Y[:, 2]), 2] = norm[2][2]            # no load cell: force label hidden
            Y = sa.ctx_label_mask(Y, norm[2], spec["ctx_labels"])
            p = ov.predict(m, norm, dB[None], Xc, Y, rest)[0]
            out.append([float(-p[0]), float(p[1]), float(p[2] / G_TO_N)])     # chip coords, grams
        mean = np.mean(out, 0).tolist()
        trained = sorted({n for _, _, sp in M for n in sp["names"]})
        warn = skin in trained
        return dict(members=out, mean=mean, note=(note or "no calibration (k = 0)") + f"; {len(M)} model(s)",
                    warn=f"these models were TRAINED on {skin}" if warn else "")


def s_n(skin):
    return recorded(skin)[0].press.nunique()


# ------------------------------------------------------------------ app
class App:
    def __init__(self, src, skin):
        self.src, self.skin = src, skin
        self.panels = [Panel(0, "headlong", "rec5"), Panel(1, "abl_no_sim", "rec5"), Panel(2, "knn", "none")]
        self.n_panels = 2
        self.base, self.rest, self.auto = None, None, True
        self.live = LiveCal()
        self.clients = set()
        self.idle_since = None
        self.msg = ""

    def zero(self):
        S = self.src.recent(20)
        if len(S) < 5:
            return
        B = np.mean([s[1] for s in S], 0)
        self.base, self.rest = B.copy(), B.copy()
        self.src.zero_force()
        self.msg = "zeroed"

    def frame(self):
        S = self.src.recent(QUERY_N)
        if len(S) < QUERY_N:
            return None
        if self.base is None:
            if len(self.src.recent(25)) < 25:
                return None
            self.zero()
        B = np.mean([s[1] for s in S], 0)
        F = self.src.force_g()
        dB = B - self.base
        idle = (F < IDLE_G) if F is not None else (np.abs(dB).max() < IDLE_MT)
        if self.auto and idle:
            self.base = 0.9 * self.base + 0.1 * B           # follow slow drift while nothing touches
        stored = self.live.feed(dB, F)
        if stored:
            for p in self.panels:
                p.ctx_key = None
        panels = []
        for p in self.panels[: self.n_panels]:
            try:
                r = p.predict(dB, self.rest, self.skin, self.live)
            except Exception as e:  # keep the demo alive, show the error in the panel
                r = dict(members=[], mean=None, note=f"error: {e!r}"[:200])
            r.update(id=p.id, cfg=p.cfg()); panels.append(r)
        return dict(type="frame", t=time.time(), src=self.src.name, hz=round(self.src.rate(), 1),
                    force=None if F is None else round(F, 1), idle=bool(idle), dB=dB.round(4).tolist(),
                    truth=self.src.truth(), panels=panels, skin=self.skin,
                    cal=dict(n=len(self.live.presses), armed=self.live.armed, recording=bool(self.live.frames)),
                    paused=getattr(self.src, "paused", False), error=self.src.error,
                    info=self.src.info[-1] if self.src.info else "", msg=self.msg)

    def hello(self):
        return dict(type="hello", skins=[dict(name=n, **v) for n, v in SKIN_RUNS.items()], skin=self.skin,
                    catalog=catalog(self.skin), n_panels=self.n_panels,
                    panels=[p.cfg() for p in self.panels], replay=isinstance(self.src, ReplaySource),
                    min_g=MIN_G)

    def handle(self, m):
        c = m.get("cmd")
        if c == "config":
            p = self.panels[m["panel"]]
            for k in ("model", "calib", "seeds"):
                if k in m:
                    setattr(p, k, m[k])
            p.ctx_key = None
        elif c == "redraw":
            p = self.panels[m["panel"]]; p.draw += 1; p.ctx_key = None
        elif c == "panels":
            self.n_panels = max(1, min(3, int(m["n"])))
        elif c == "skin":
            self.skin = m["skin"] or None
            for p in self.panels:
                p.ctx_key, p.knn = None, None
            return self.hello()
        elif c == "zero":
            self.zero()
        elif c == "auto":
            self.auto = bool(m["on"])
        elif c == "cal_arm":
            self.live.arm(float(m["x"]), float(m["y"]))
        elif c == "cal_cancel":
            self.live.armed, self.live.frames = None, []
        elif c == "cal_clear":
            self.live.presses = []
            for p in self.panels:
                p.ctx_key = None
        elif c == "pause" and isinstance(self.src, ReplaySource):
            self.src.paused = not self.src.paused
        elif c == "speed" and isinstance(self.src, ReplaySource):
            self.src.speed = float(m["v"])
        return None

    async def ws(self, conn):
        self.clients.add(conn)
        try:
            await conn.send(json.dumps(self.hello()))
            async for raw in conn:
                try:
                    r = self.handle(json.loads(raw))
                except Exception as e:
                    r = dict(type="error", msg=repr(e))
                if r is not None:
                    await conn.send(json.dumps(r))
        finally:
            self.clients.discard(conn)

    async def loop(self):
        while True:
            t0 = time.perf_counter()
            if self.clients:
                f = await asyncio.to_thread(self.frame)
                if f is not None:
                    data = json.dumps(f)
                    for c in list(self.clients):
                        try:
                            await c.send(data)
                        except Exception:
                            self.clients.discard(c)
                    self.msg = ""
            await asyncio.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))


def serve_http(port, ws_port):
    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(HERE), **k)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (HERE / "live_skin.html").read_text(encoding="utf8").replace("__WS_PORT__", str(ws_port))
                b = body.encode("utf8")
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store")
                self.end_headers(); self.wfile.write(b)
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="KB2040 serial port (default: found by USB vendor id)")
    ap.add_argument("--replay", help="skin name or run id to replay instead of live hardware")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--skin", help="which skin is on the board (for recorded calibration / lookup)")
    ap.add_argument("--http", type=int, default=8765)
    a = ap.parse_args()
    src = ReplaySource(a.replay, a.speed) if a.replay else SerialSource(a.port)
    skin = a.skin or getattr(src, "skin", None)
    app = App(src, skin)
    from websockets.asyncio.server import serve
    serve_http(a.http, a.http + 1)
    print(f"{src.name}; skin {skin or '(choose in the page)'}\nopen http://localhost:{a.http}", flush=True)
    async with serve(app.ws, "127.0.0.1", a.http + 1):
        await app.loop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
