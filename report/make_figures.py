"""Figures for report/main.tex, all from real data / saved results (read-only).
Run from the project root:  python report/make_figures.py        -> report/figures/*.pdf
"""
import json, pickle, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
FIG = ROOT / "report" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "ml" / "out"

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, INK, INK2 = "#9a9a9a", "#191919", "#666666"
SITES = ["ctr", "rgt", "lft", "far", "near"]
TEST = ["I75c", "I75d", "I75e", "I75f"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.bbox": "tight", "font.family": "serif"})


def save(f, name):
    f.savefig(FIG / f"{name}.pdf"); f.savefig(FIG.parent / "preview" / f"{name}.png", dpi=70); plt.close(f); print("wrote", name)


# ------------------------------------------------------------------ 1. layout schematic
def fig_layout():
    f, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.add_patch(plt.Rectangle((-10, -10), 20, 20, fc="#f3efe6", ec="#b9ad90", lw=1))
    pos = {"ctr": (0, 0), "rgt": (7, 0), "lft": (-7, 0), "far": (0, 7), "near": (0, -7)}
    for n, (x, y) in pos.items():
        ax.add_patch(plt.Rectangle((x - 1.5, y - 1.5), 3, 3, fc="#dddddd", ec=INK2, lw=0.8))
        ax.add_patch(plt.Circle((x, y), 1.0, fc=C[0], ec="white", lw=1.5, alpha=0.9))
        ax.text(x, y - 2.6, n, ha="center", va="top", color=INK, fontsize=8)
    ax.add_patch(plt.Circle((0, 0), 7.5, fill=False, ls="--", ec=C[1], lw=1))
    ax.text(5.6, 6.9, "test area\n(r ≤ 7.5 mm)", color=INK2, fontsize=7, ha="left")
    ax.set_xlim(-10.5, 10.5); ax.set_ylim(-10.5, 10.5); ax.set_aspect("equal")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.grid(False)
    ax.set_title("20×20 mm skin: 5 magnets (blue) over\n5 MLX90393 chips (gray), 7 mm pitch", fontsize=9)
    save(f, "fig_layout")


# ------------------------------------------------------------------ 2. one press
def fig_press():
    import style_all as sa
    s = pd.read_csv(ROOT / "data/collect/20261206_202713/steps.csv")   # I75c, board A
    s = s[s.label.str.startswith("sphere")]
    r = np.hypot(s.off_x_mm, s.off_y_mm)
    p = s.loc[(r < 1.5) & (s.label == "sphere_d8"), "press"].iloc[0]
    q = s[(s.press == p) & s.phase.isin(["load", "unload"])]
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for i, c in enumerate(SITES):
        ax[0].plot(q.depth_mm, q[f"dZ_{c}_mT"], color=C[i], lw=1.5, label=c, marker="o", ms=2)
    ax[0].set_xlabel("indentation depth (mm)"); ax[0].set_ylabel("ΔBz (mT)")
    ax[0].legend(fontsize=7, ncol=2); ax[0].set_title("field change at each chip", fontsize=9)
    ax[1].plot(q.depth_mm, q.F_g_est, color=INK2, lw=1.5, marker="o", ms=2)
    ax[1].set_xlabel("indentation depth (mm)"); ax[1].set_ylabel("force (g)")
    ax[1].set_title("load cell", fontsize=9)
    f.suptitle(f"One press on skin I75c (8 mm sphere, {np.hypot(*q[['off_x_mm','off_y_mm']].iloc[0]):.1f} mm from centre; "
               "load and unload)", fontsize=9, y=1.03)
    save(f, "fig_press")


# ------------------------------------------------------------------ 3. magnet motion (probe skins)
def fig_motion():
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for i, c in enumerate(SITES):
        fn = sorted(OUT.glob(f"motion_{c}_*.csv"))[0]
        m = pd.read_csv(fn); m = m[(m.phase == "load") & (m.F_g_est > 5)]
        # only presses near this magnet's own site
        b = np.linspace(0, m.F_g_est.quantile(0.98), 12); mid = (b[1:] + b[:-1]) / 2
        idx = np.digitize(m.F_g_est, b) - 1
        sink = [(-m.dz[idx == j]).quantile(0.9) if (idx == j).sum() > 20 else np.nan for j in range(len(mid))]
        tilt = [np.degrees(np.hypot(m.tx, m.ty)[idx == j]).quantile(0.9) if (idx == j).sum() > 20 else np.nan
                for j in range(len(mid))]
        ax[0].plot(mid, sink, color=C[i], label=c, marker="o", ms=3)
        ax[1].plot(mid, tilt, color=C[i], label=c, marker="o", ms=3)
    ax[0].set_xlabel("force (g)"); ax[0].set_ylabel("sink (mm), 90th pct")
    ax[1].set_xlabel("force (g)"); ax[1].set_ylabel("tilt (deg), 90th pct")
    ax[0].legend(fontsize=7, title="probe skin", title_fontsize=7)
    ax[0].set_title("how far the magnet sinks", fontsize=9); ax[1].set_title("how far it tilts", fontsize=9)
    save(f, "fig_motion")


# ------------------------------------------------------------------ bench.txt parsing
def bench():
    t = (OUT / "bench.txt").read_text().splitlines()
    abl, scale, k = {}, {}, None
    for line in t:
        mk = re.match(r"-- (\d+) calibration", line)
        if mk:
            k = int(mk.group(1)); continue
        ma = re.match(r"\s+(\w+)\s+\[\d seeds\](.*)", line)
        if ma and k is not None:
            vals = re.findall(r"(I75\w)\s+([\d.]+) \(sd ([\d.]+)\)\s+(\d+)%\s+(\d+) g", ma.group(2))
            for sk, loc, sd, w, F in vals:
                abl[(ma.group(1), k, sk)] = (float(loc), float(sd), float(F))
        ms = re.match(r"\s+(with sim|real only)\s+k=\s*(\d+)\s+(.*)", line)
        if ms:
            for n, v in re.findall(r"n=(\d): ([\d.]+|-)", ms.group(3)):
                if v != "-":
                    scale[(ms.group(1), int(ms.group(2)), int(n))] = float(v)
    return abl, scale


def fig_ablation(abl):
    V = [("full", "full model"), ("no_sim", "no simulator"), ("no_rest", "no rest-field input"),
         ("meanpool", "mean-pool (no attention)"), ("no_flip", "no pole-flip training")]
    f, ax = plt.subplots(figsize=(6.6, 2.7))
    w = 0.16
    for i, (v, lab) in enumerate(V):
        y = [abl[(v, 5, s)][0] for s in TEST]; e = [abl[(v, 5, s)][1] for s in TEST]
        x = np.arange(4) + (i - 2) * w
        TOP = 1.2
        e = [0 if yy > TOP else ee for yy, ee in zip(y, e)]
        ax.bar(x, np.minimum(y, TOP), w * 0.9, color=C[i] if i else INK2, yerr=e, ecolor="#555", capsize=1.5,
               error_kw=dict(lw=0.6), label=lab)
        for xx, yy in zip(x, y):
            if yy > TOP:
                ax.annotate(f"{yy:.1f} mm\n(bar cut off)", (xx, TOP), xytext=(xx - 0.55, TOP - 0.08), fontsize=7,
                            ha="center", va="top", color=INK, arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2))
    ax.set_xticks(range(4), ["I75c\n(board A)", "I75d\n(board A)", "I75e, 1 flipped\nmagnet (board A)", "I75f\n(board B)"])
    ax.set_ylabel("location error, RMS (mm)"); ax.set_ylim(0, TOP)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25)); ax.grid(axis="x", visible=False)
    ax.set_title("Ablation, 5 calibration presses, unseen copies (mean of 3 seeds; whiskers = seed sd)", fontsize=9)
    save(f, "fig_ablation")


def fig_scaling(scale):
    f, ax = plt.subplots(figsize=(3.6, 2.7))
    for j, (kind, lab) in enumerate((("with sim", "real copies + simulator"), ("real only", "real copies only"))):
        n = [n for n in range(6) if (kind, 5, n) in scale]
        ax.plot(n, [scale[(kind, 5, i)] for i in n], color=C[j], marker="o", ms=5, label=lab)
    ax.axhline(scale[("with sim", 5, 0)], color=C[0], lw=0.8, ls=":")
    ax.text(2.5, scale[("with sim", 5, 0)] + 0.03, "simulator only (n = 0)", color=INK2, fontsize=7, ha="center", va="bottom")
    ax.set_xlabel("number of real skin copies in training"); ax.set_ylabel("location error, RMS (mm)")
    ax.set_title("Scaling (5 calibration presses;\ntest I75c, I75d)", fontsize=9); ax.legend(fontsize=7)
    ax.set_xticks(range(6))
    save(f, "fig_scaling")


# ------------------------------------------------------------------ k curve + overnight variants
def fig_kcurve(abl):
    R = pickle.load(open(OUT / "overnight_results.pkl", "rb"))
    M = pickle.load(open(OUT / "morning_results.pkl", "rb")) if (OUT / "morning_results.pkl").exists() else {}
    def mean_over(res_by_name, prefix, k, ens, idx):
        v = []
        for s in TEST:
            for name, res in res_by_name.items():
                if name.startswith(prefix) and (s, k, False) in res and (prefix != "headline" or name.endswith(s)):
                    v.append(res[(s, k, False)][1 if ens else 0][idx])
                    break
        return np.mean(v) if len(v) == 4 else np.nan
    rows = [("no simulator (real copies only)", None, GRAY),
            ("base: 4 real skins + simulator", ("o", "base only"), C[0]),
            ("+ 3 more careful copies", ("o", "headline"), C[1]),
            ("base, trained 3× longer", ("o", "long"), C[2])]
    if M:
        rows.append(("+ copies, 3× longer", ("m", "headlong"), C[6]))
    ks = [0, 5, 20]
    f, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for lab, src, col in rows:
        if src is None:
            loc = [np.mean([abl[("no_sim", k, s)][0] for s in TEST]) for k in ks]
            F = [np.mean([abl[("no_sim", k, s)][2] for s in TEST]) for k in ks]
        else:
            RR = R if src[0] == "o" else M
            loc = [mean_over(RR, src[1], k, False, 0) for k in ks]
            F = [mean_over(RR, src[1], k, False, 2) for k in ks]
        ax[0].plot(ks, loc, color=col, marker="o", ms=4, label=lab)
        ax[1].plot(ks, F, color=col, marker="o", ms=4, label=lab)
    ax[0].set_ylabel("location error, RMS (mm)"); ax[1].set_ylabel("force error, RMS (g)")
    for a in ax:
        a.set_xlabel("calibration presses on the new copy (k)"); a.set_xticks(ks)
    ax[1].set_yscale("log"); ax[1].set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax[0].legend(fontsize=6.5)
    f.suptitle("Unseen copies I75c–f, average of 4 (20 random calibration draws each; single-model mean of seeds)",
               fontsize=9, y=1.02)
    save(f, "fig_kcurve")


def fig_variants():
    R = pickle.load(open(OUT / "overnight_results.pkl", "rb"))
    V = [("base only (= ablation full)", "base (5000 steps)"), ("long", "3× training steps"),
         ("wide", "2× model width"), ("huber", "Huber loss"), ("simfrac75", "75% simulated episodes"),
         ("simfrac25", "25% simulated episodes"), ("simmeas", "sim spread = measured"),
         ("simwide", "sim spread wider"), ("unlab", "unlabeled calibration presses"),
         ("unlabF", "force-only labels"), ("drop11", "drop indenter copy #11")]
    vals, ens = [], []
    for key, _ in V:
        r = R[key]
        vals.append(np.mean([r[(s, 5, False)][0][0] for s in TEST]))
        ens.append(np.mean([r[(s, 5, False)][1][0] for s in TEST]))
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    y = np.arange(len(V))[::-1]
    for yy, v, e in zip(y, vals, ens):
        ax.plot([e, v], [yy, yy], color="#cccccc", lw=1, zorder=1)
    ax.scatter(vals, y, color=[INK2] + [C[0]] * (len(V) - 1), s=36, zorder=3, label="single model (mean of seeds)")
    ax.scatter(ens, y, facecolor="white", edgecolor=C[1], lw=1.5, s=36, zorder=3, label="ensemble of seeds")
    ax.axvline(vals[0], color=INK2, lw=0.8, ls=":")
    for yy, v in zip(y, vals):
        ax.text(max(v, 0) + 0.012, yy, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [lab for _, lab in V]); ax.set_xlim(0.55, 0.92)
    ax.set_xlabel("location error at k = 5, mean of I75c–f (mm)"); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Overnight experiments: one change at a time vs base", fontsize=9)
    save(f, "fig_variants")


# ------------------------------------------------------------------ error map (headline ensembles, k=5)
def fig_errormap():
    cache = FIG / "errormap_data.csv"
    if cache.exists() and "fresh" not in sys.argv:
        d = pd.read_csv(cache)
    else:
        d = errormap_data(); d.to_csv(cache, index=False)
    errormap_plot(d)


def errormap_data():
    import overnight as ov
    from loc_force import COLS, G_TO_N
    T = ov.tests(); rows = []
    for h in TEST:
        Ms = [ov.load_model(f) for f in sorted(ov.OUT.glob(f"head_{h}_s*.pt"))]
        s, rest = T[h]; pr = np.array(sorted(s.press.unique())); g = np.random.default_rng(0)
        acc = {}
        for _ in range(20):
            cid = g.choice(pr, 5, replace=False); c, t = s[s.press.isin(cid)], s[~s.press.isin(cid)]
            Yc = np.column_stack([c.off_x_mm, c.off_y_mm, c.F_g_est * G_TO_N])
            P = np.mean([ov.predict(m, n, t[COLS].to_numpy(), c[COLS].to_numpy(), Yc, rest) for m, n, _ in Ms], 0)
            L = (t.phase == "load").to_numpy(); w = t.F_g_est.to_numpy(); tp = t.press.to_numpy()
            for p in np.unique(tp[L]):
                k = L & (tp == p)
                e = np.hypot(np.average(P[k, 0], weights=w[k]) - t.off_x_mm.to_numpy()[k][0],
                             np.average(P[k, 1], weights=w[k]) - t.off_y_mm.to_numpy()[k][0])
                acc.setdefault(p, []).append(e)
        meta = s.groupby("press")[["off_x_mm", "off_y_mm"]].first()
        for p, es in acc.items():
            rows.append((h, *meta.loc[p], np.sqrt(np.mean(np.square(es)))))
    return pd.DataFrame(rows, columns=["skin", "x", "y", "err"])


def errormap_plot(d):
    f, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.85))
    sc = ax[0].scatter(d.x, d.y, c=d.err.clip(0, 1.5), cmap="Blues", s=14, vmin=0, vmax=1.5, ec="#555", lw=0.3)
    plt.colorbar(sc, ax=ax[0], label="per-press error (mm)", pad=0.12, fraction=0.05)
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("y (mm)")
    ax[0].set_title("error per press (4 copies)", fontsize=9)
    r = np.hypot(d.x, d.y); bins = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    lab, val, n = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (r >= lo) & (r < hi); lab.append(f"{lo}–{hi}"); val.append(np.sqrt((d.err[m] ** 2).mean())); n.append(m.sum())
    ax[1].bar(range(len(lab)), val, 0.6, color=C[0])
    for i, (v, nn) in enumerate(zip(val, n)):
        ax[1].text(i, v + 0.01, f"{v:.2f}\n{nn}", ha="center", va="bottom", fontsize=5.8)
    ax[1].set_xticks(range(len(lab)), lab); ax[1].set_xlabel("distance from skin centre (mm)")
    ax[1].set_ylabel("per-press error, RMS (mm)"); ax[1].grid(axis="x", visible=False)
    ax[1].set_ylim(0, max(val) * 1.3); ax[1].set_title("by 1 mm ring (number = presses)", fontsize=9)
    save(f, "fig_errormap")


# ------------------------------------------------------------------ drift / temperature (I75g, live run)
def fig_drift():
    run = ROOT / "data/collect/20261207_014136"
    d = pd.read_csv(run / "samples.csv", usecols=["t_s", "press", "pos", "phase", "T_C"] + [f"Z_{c}_mT" for c in SITES])
    b = d[d.phase == "baseline"].groupby("press").mean(numeric_only=True)
    b.to_csv(FIG / "drift_data.csv")
    h = b.t_s / 3600
    f, ax = plt.subplots(3, 1, figsize=(7.0, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 0.7]))
    W = 72
    for i, c in enumerate(SITES):
        v = (b[f"Z_{c}_mT"] - b[f"Z_{c}_mT"].iloc[:30].mean()) * 1000
        ax[0].plot(h, v, color=C[i], lw=0.4, alpha=0.25)
        ax[0].plot(h, v.rolling(W, center=True, min_periods=6).mean(), color=C[i], lw=1.6, label=c)
        res = (b[f"Z_{c}_mT"] - b.groupby("pos")[f"Z_{c}_mT"].transform("mean")) * 1000
        ax[1].plot(h, res, color=C[i], lw=0.4, alpha=0.2)
        ax[1].plot(h, res.rolling(W, center=True, min_periods=6).mean(), color=C[i], lw=1.6, label=c)
    ax[0].set_title("(a) resting Bz versus the start (faint: raw, bold: 72-press moving average)", fontsize=9, loc="left")
    ax[1].set_title("(b) after removing each indenter position's own background (faint: raw, bold: 72-press average)",
                    fontsize=9, loc="left")
    for a_ in ax[:2]:
        a_.set_ylabel("µT"); a_.axhline(0, color="#999999", lw=0.6)
    lo, hi = np.nanpercentile(np.r_[[ (b[f"Z_{c}_mT"] - b.groupby("pos")[f"Z_{c}_mT"].transform("mean")) * 1000 for c in SITES]], [1, 99])
    ax[1].set_ylim(lo * 1.3, hi * 1.3)
    ax[2].plot(h, b.T_C, color=INK2, lw=0.5, alpha=0.35)
    ax[2].plot(h, b.T_C.rolling(W, center=True, min_periods=6).mean(), color=INK2, lw=1.6)
    ax[2].set_title("(c) chip temperature (mean of 5 chips)", fontsize=9, loc="left")
    ax[2].set_ylabel("°C"); ax[2].set_ylim(b.T_C.min() - 0.3, b.T_C.max() + 0.3); ax[2].set_xlabel("hours into run")
    ax[0].legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, title="chip", title_fontsize=7)
    f.suptitle(f"Skin I75g on board B, overnight run ({h.max():.1f} h, {len(b)} presses)", fontsize=10, y=1.0)
    f.tight_layout()
    save(f, "fig_drift")


if __name__ == "__main__":
    which = sys.argv[1:] or ["layout", "press", "motion", "bench", "kcurve", "variants", "drift", "errormap"]
    abl, scale = bench()
    if "layout" in which: fig_layout()
    if "press" in which: fig_press()
    if "motion" in which: fig_motion()
    if "bench" in which: fig_ablation(abl); fig_scaling(scale)
    if "kcurve" in which: fig_kcurve(abl)
    if "variants" in which: fig_variants()
    if "drift" in which: fig_drift()
    if "errormap" in which: fig_errormap()
