"""Build the LinkedIn rough cut from the 3 raw iPhone clips + generated graphics.

python media/make_video.py            -> media/out/{rough_cut_captioned.mp4, rough_cut_clean.mp4, clips/, cards/, captions.txt}
Clean version = no captions/labels on the footage (graphics keep their own text).
"""
import subprocess, numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "raw", ROOT / "out"
CLIPS, TMP, CARDS = OUT / "clips", OUT / "_captioned", OUT / "cards"
for d in (CLIPS, TMP, CARDS): d.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1080, 1350, 30
BG, WHITE, SOFT, DIM = (11, 13, 22), (255, 255, 255), (190, 196, 212), (110, 116, 135)
PURPLE, BLUE, GRAY, RED = (150, 90, 255), (80, 125, 255), (125, 130, 145), (255, 70, 70)
FF = {"b": "segoeuib.ttf", "r": "segoeui.ttf", "l": "segoeuil.ttf", "sb": "segoeuisl.ttf"}
_fc = {}
def font(sz, w="b"):
    k = (sz, w)
    if k not in _fc: _fc[k] = ImageFont.truetype("C:/Windows/Fonts/" + FF[w], sz)
    return _fc[k]
def ease(x): x = min(max(x, 0.0), 1.0); return 1 - (1 - x) ** 3


class Enc:
    def __init__(s, path):
        s.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    def write(s, fr): s.p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    def close(s): s.p.stdin.close(); s.p.wait()


def orient(fr):
    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    return cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE) if fr.shape[1] > fr.shape[0] else fr

def frames(name, t0, t1, speed=1.0):
    cap = cv2.VideoCapture(str(RAW / name))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    step = speed * cap.get(cv2.CAP_PROP_FPS) / FPS
    cur, last = -1, None
    for i in range(int(round((t1 - t0) / speed * FPS))):
        tgt = int(round(i * step))
        while cur < tgt:
            if cur == tgt - 1:
                ok, fr = cap.read()
                if ok: last = orient(fr)
            else:
                ok = cap.grab()
            cur += 1
            if not ok: break
        yield last
    cap.release()

def frame_at(name, t):
    cap = cv2.VideoCapture(str(RAW / name)); cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read(); cap.release(); return orient(fr)


# ---------------- text helpers ----------------
def wrap(d, text, fnt, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=fnt) <= maxw or not cur: cur = t
        else: lines.append(cur); cur = w
    return lines + [cur]

def ctext(d, y, text, fnt, fill, maxw=960, gap=1.18):
    for ln in wrap(d, text, fnt, maxw):
        d.text(((W - d.textlength(ln, font=fnt)) / 2, y), ln, font=fnt, fill=fill)
        y += int(fnt.size * gap)
    return y

def make_caption(title, sub=None):
    tmp = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    ft, fs = font(56, "b"), font(36, "r")
    tl = wrap(tmp, title, ft, 900); sl = wrap(tmp, sub, fs, 900) if sub else []
    w = int(max([tmp.textlength(l, font=ft) for l in tl] + [tmp.textlength(l, font=fs) for l in sl])) + 72
    h = len(tl) * 68 + len(sl) * 46 + (10 if sl else 0) + 44
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 30, fill=(8, 8, 14, 200))
    y = 18
    for l in tl: d.text(((w - d.textlength(l, font=ft)) / 2, y), l, font=ft, fill=WHITE); y += 68
    y += 10
    for l in sl: d.text(((w - d.textlength(l, font=fs)) / 2, y), l, font=fs, fill=SOFT); y += 46
    return np.asarray(im).astype(np.float32) / 255

def make_chip(text, dot=None):
    tmp = ImageDraw.Draw(Image.new("RGB", (8, 8))); f = font(30, "b")
    pad = 50 if dot else 22
    w = int(tmp.textlength(text, font=f)) + pad + 22; h = 52
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 26, fill=(8, 8, 14, 185))
    if dot: d.ellipse((18, 16, 38, 36), fill=dot)
    d.text((pad, 7), text, font=f, fill=WHITE)
    return np.asarray(im).astype(np.float32) / 255

def blend(fr, ov, x, y, a=1.0):
    h, w = ov.shape[:2]; x, y = int(x), int(y)
    A = ov[..., 3:4] * a
    reg = fr[y:y + h, x:x + w].astype(np.float32)
    fr[y:y + h, x:x + w] = (reg * (1 - A) + ov[..., :3] * 255 * A).astype(np.uint8)


# ---------------- footage segments ----------------
def foot(name, t0, t1, speed, y0):
    def gen():
        for fr in frames(name, t0, t1, speed): yield fr[y0:y0 + H].copy()
    return gen

class Track:
    """Follows the on-screen press diagram in the handheld demo clip (template match, smoothed)."""
    def __init__(s, fr):
        g = cv2.cvtColor(cv2.resize(fr, (540, 960)), cv2.COLOR_RGB2GRAY)
        s.t = g[400:528, 202:328]; s.c = np.array([530.0, 928.0]); s.scores = []
    def update(s, fr):
        g = cv2.cvtColor(cv2.resize(fr, (540, 960)), cv2.COLOR_RGB2GRAY)
        _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g, s.t, cv2.TM_CCOEFF_NORMED))
        s.scores.append(mx)
        if mx > 0.45: s.c = 0.75 * s.c + 0.25 * np.array([loc[0] + 63, loc[1] + 64]) * 2.0
        return s.c

TRK = None
def demo(t0, t1):
    def gen():
        global TRK
        if TRK is None: TRK = Track(frame_at("IMG_2306.MOV", 3.0))
        for fr in frames("IMG_2306.MOV", t0, t1):
            cx, cy = TRK.update(fr)
            cw, ch = 600, 355
            x0 = int(np.clip(cx - cw / 2, 0, 1080 - cw)); y0 = int(np.clip(cy - ch / 2, 0, 1920 - ch))
            top = cv2.resize(fr[y0:y0 + ch, x0:x0 + cw], (1080, 640), interpolation=cv2.INTER_CUBIC)
            out = np.vstack([top, fr[620:1330]])
            out[636:644] = PURPLE
            yield out
    return gen


# ---------------- graphics segments ----------------
def canvas(): im = Image.new("RGB", (W, H), BG); return im, ImageDraw.Draw(im)

def sim_card(N=180):
    def gen():
        rng = np.random.default_rng(3)
        nom = np.array([[0, 0], [6, 0], [-6, 0], [0, 6], [0, -6]], float)
        g = np.linspace(-12, 12, 150); X, Y = np.meshgrid(g, -g)
        cmap = colormaps["RdBu_r"]
        def new():
            return dict(off=rng.normal(0, 0.6, (5, 2)), dz=rng.uniform(-0.5, 0.5, 5), tilt=rng.uniform(0, 20, 5),
                        phi=rng.uniform(0, 2 * np.pi, 5), s=rng.uniform(0.8, 1.2, 5), pol=np.where(rng.random(5) < 0.2, -1, 1))
        def field(p):
            B = np.zeros_like(X)
            for j in range(5):
                x0, y0 = nom[j] + p["off"][j]; h = 2.5 + p["dz"][j]; tl = np.radians(p["tilt"][j])
                m = p["s"][j] * p["pol"][j] * np.array([np.sin(tl) * np.cos(p["phi"][j]), np.sin(tl) * np.sin(p["phi"][j]), np.cos(tl)])
                rx, ry, rz = X - x0, Y - y0, -h
                r2 = rx * rx + ry * ry + rz * rz
                B += (3 * (m[0] * rx + m[1] * ry + m[2] * rz) * rz / r2 - m[2]) / (r2 * np.sqrt(r2))
            return B
        times, f, iv = [], 0, 16.0
        while f < N - 8: times.append(f); f += max(3, int(iv)); iv *= 0.86
        copies = [new() for _ in times]; fields = [field(c) for c in copies]
        S, X0, Y0 = 760, 160, 300
        def px(x, y): return X0 + (x + 12) / 24 * S, Y0 + (12 - y) / 24 * S
        for i in range(N):
            k = max(j for j, t in enumerate(times) if t <= i)
            w = min(1.0, (i - times[k]) / 4) if k else 1.0
            B = fields[k] if w >= 1 else (1 - w) * fields[k - 1] + w * fields[k]
            rgb = (cmap(np.clip(B / 0.13, -1, 1) * 0.5 + 0.5)[..., :3] * 255).astype(np.uint8)
            im, d = canvas()
            im.paste(Image.fromarray(cv2.resize(rgb, (S, S), interpolation=cv2.INTER_CUBIC)), (X0, Y0))
            d.rectangle((X0, Y0, X0 + S, Y0 + S), outline=(40, 44, 60), width=3)
            a, b = px(-10, 10), px(10, -10)
            d.rounded_rectangle((*a, *b), 22, outline=(30, 30, 30), width=5)
            c = copies[k]
            for j in range(5):
                x, y = px(*(nom[j] + c["off"][j])); r = 15 * c["s"][j]
                fill, ink = ((250, 250, 250), (20, 20, 20)) if c["pol"][j] > 0 else ((25, 25, 30), (250, 250, 250))
                L = c["tilt"][j] * 2.4
                d.line((x, y, x + L * np.cos(c["phi"][j]), y - L * np.sin(c["phi"][j])), fill=(255, 210, 60), width=5)
                d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=ink, width=3)
            a0 = ease(i / 12)
            col = tuple(int(BG[q] + (WHITE[q] - BG[q]) * a0) for q in range(3))
            ctext(d, 62, "So I built a physics simulator", font(66, "b"), col)
            ctext(d, 152, "that makes endless virtual copies, each with random manufacturing defects", font(38, "r"), SOFT, maxw=900)
            n = k + 1 if k < 10 else int(10 * 1.3 ** (k - 9))
            ctext(d, 1092, f"virtual copy #{n:,}", font(56, "b"), PURPLE)
            ctext(d, 1182, "random: position · depth · tilt · strength · polarity · stiffness", font(32, "r"), SOFT)
            ctext(d, 1262, "(illustration of the magnetic field under the skin, defects exaggerated)", font(26, "l"), DIM)
            yield np.asarray(im)
    return gen

def bars_card(N=195):
    rows = [("ReSkin (published), new skin, no adaptation", 84, GRAY),
            ("Mine, new copy, zero calibration", 93, BLUE),
            ("Mine, new copy, 5 calibration presses", 96, PURPLE)]
    def gen():
        for i in range(N):
            im, d = canvas()
            ctext(d, 90, "How often it finds the press within ±1 mm", font(62, "b"), WHITE, maxw=940)
            ctext(d, 255, "using the same accuracy metric ReSkin published", font(36, "r"), SOFT)
            for r, (lab, v, colr) in enumerate(rows):
                y = 400 + r * 230; p = ease((i - 15 - 28 * r) / 32)
                d.text((90, y), lab, font=font(36, "r"), fill=SOFT)
                d.rounded_rectangle((90, y + 62, 990, y + 152), 18, fill=(28, 31, 45))
                if p > 0: d.rounded_rectangle((90, y + 62, 90 + max(36, int(900 * v / 100 * p)), y + 152), 18, fill=colr)
                if p > 0: d.text((112, y + 72), f"{v * p:.0f}%", font=font(56, "b"), fill=WHITE)
            ctext(d, 1130, "ReSkin reaches 87% after 390 extra unlabelled presses (Bhirangi et al., 2021).",
                  font(28, "r"), DIM, maxw=940)
            ctext(d, 1210, "Mine: tested on 5 physical copies never used in training. Different setups; details in the paper.",
                  font(28, "r"), DIM, maxw=940)
            yield np.asarray(im)
    return gen

def holdout_card(N=165):
    def gen():
        for i in range(N):
            im, d = canvas()
            a = ease(i / 10)
            ctext(d, 150, "THE FINAL EXAM", font(40, "b"), tuple(int(c * a) for c in PURPLE))
            ctext(d, 230, "One copy built with recycled magnets was locked away and scored once, after every model was finished.",
                  font(46, "r"), WHITE, maxw=900)
            p = ease((i - 30) / 40)
            if i >= 30: ctext(d, 520, f"{0.69 * p:.2f} mm", font(200, "b"), WHITE)
            if i >= 75:
                b = ease((i - 75) / 12); col = tuple(int(BG[q] + (SOFT[q] - BG[q]) * b) for q in range(3))
                ctext(d, 790, "RMS location error", font(44, "r"), col)
                ctext(d, 870, "92% of presses within 1 mm", font(52, "b"), tuple(int(BG[q] + (PURPLE[q] - BG[q]) * b) for q in range(3)))
            yield np.asarray(im)
    return gen

def end_card(N=135):
    def gen():
        for i in range(N):
            im, d = canvas()
            ctext(d, 330, "Open source", font(120, "b"), WHITE)
            ctext(d, 520, "paper · code · data · CAD", font(52, "r"), SOFT)
            if i > 18: ctext(d, 680, "Link in the comments ↓", font(64, "b"), PURPLE)
            ctext(d, 1130, "27,000 robot presses · 20+ skins · whole setup under $500", font(34, "r"), DIM)
            fr = np.asarray(im).astype(np.float32)
            if i > N - 15: fr *= (N - i) / 15
            yield fr.astype(np.uint8)
    return gen


# ---------------- edit decision list ----------------
# (name, generator, footage?, captions[(t0, t1, title, sub, y)], chips[(text, dot, x, y)])
SEGS = [
    ("demo_hook", demo(0.4, 7.9), True,
     [(0.15, 3.7, "This 3D-printed skin can feel where it's touched", None, 1110),
      (3.8, 7.4, "Top: the model's live guess", "Bottom: me pressing the real skin", 1110)],
     [("LIVE  model output", RED, 28, 28), ("real skin, real press", None, 28, 668)]),
    ("rig_side", foot("IMG_2307.MOV", 0, 64, 8, 200), True,
     [(0.15, 3.9, "I turned a 3D printer into a robot that presses skins", None, 1080),
      (4.0, 7.85, "27,000 labelled presses so far", "position and force recorded for every one", 1080)],
     [("8x speed", None, 28, 28)]),
    ("rig_top", foot("IMG_2308.MOV", 0, 128, 16, 120), True,
     [(0.15, 3.9, "Problem: every hand-made copy comes out a little different", "magnets sit at different heights, angles and strengths", 1050),
      (4.0, 7.85, "A model trained on one copy is off by 1.6 mm on the next", None, 1080)],
     [("16x speed", None, 28, 28)]),
    ("simulator", sim_card(), False, [], []),
    ("demo_calibrated", demo(8.0, 18.5), True,
     [(0.2, 5.0, "The fix: a model that adapts to each new copy", "trained mostly on simulated copies", 1090),
      (5.1, 10.3, "Calibrated in 5 presses: 0.58 mm", "93% within 1 mm on copies it never trained on", 1090)],
     [("LIVE  model output", RED, 28, 28)]),
    ("results", bars_card(), False, [], []),
    ("holdout", holdout_card(), False, [], []),
    ("end", end_card(), False, [], []),
]

def main():
    caps_txt, t_global, cap_files = [], 0.0, []
    for idx, (name, gen, is_foot, caps, chips) in enumerate(SEGS, 1):
        ovs = [(t0, t1, make_caption(ti, su), y) for t0, t1, ti, su, y in caps]
        chs = [(make_chip(t, dot), x, y) for t, dot, x, y in chips]
        e1, e2 = Enc(CLIPS / f"{idx:02d}_{name}.mp4"), Enc(TMP / f"{idx:02d}.mp4")
        n, last = 0, None
        for i, fr in enumerate(gen()):
            if i < 8: fr = (fr.astype(np.float32) * (0.25 + 0.75 * i / 8)).astype(np.uint8)
            e1.write(fr)
            if is_foot:
                fr = fr.copy(); t = i / FPS
                for x0, x1, ov, y in ovs:
                    a = min(1.0, (t - x0) / 0.2, (x1 - t) / 0.2)
                    if a > 0: blend(fr, ov, (W - ov.shape[1]) / 2, min(y, H - ov.shape[0] - 40) + (1 - a) * 18, a)
                for ov, x, y in chs: blend(fr, ov, x, y)
            e2.write(fr); n += 1; last = fr
        e1.close(); e2.close(); cap_files.append(TMP / f"{idx:02d}.mp4")
        if not is_foot: Image.fromarray(last if name != "end" else np.asarray(Image.fromarray(last))).save(CARDS / f"{idx:02d}_{name}.png")
        for t0, t1, ti, su, _ in caps:
            caps_txt.append(f"{t_global + t0:5.1f}-{t_global + t1:5.1f}s  [{name}]  {ti}" + (f"  /  {su}" if su else ""))
        caps_txt.append(f"{t_global:5.1f}s  ---- segment {idx:02d} {name} ({n / FPS:.1f}s)")
        t_global += n / FPS
        print(f"{idx:02d} {name}: {n / FPS:.1f}s", flush=True)
    if TRK: print(f"tracker: median score {np.median(TRK.scores):.2f}, {np.mean(np.array(TRK.scores) < 0.45) * 100:.0f}% frames held")
    for files, outname in ((sorted(CLIPS.glob("*.mp4")), "rough_cut_clean.mp4"), (cap_files, "rough_cut_captioned.mp4")):
        lst = OUT / "_list.txt"
        lst.write_text("".join(f"file '{f.as_posix()}'\n" for f in files))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                        "-movflags", "+faststart", str(OUT / outname)], check=True)
    (OUT / "captions.txt").write_text("\n".join(sorted(caps_txt)) + f"\n\ntotal {t_global:.1f}s\n", encoding="utf-8")
    print(f"done: {t_global:.1f}s")

if __name__ == "__main__":
    main()
