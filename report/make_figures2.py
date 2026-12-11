"""Report v2 figures (Dec 7 2026): diagrams (pipeline, architectures, skin search) + new results from
ml/out/report2_main.pkl / report2_scale.pkl.   python report/make_figures2.py [diagrams|results|png]"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "report" / "figures"; OUT = ROOT / "ml" / "out"
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "legend.frameon": False, "savefig.bbox": "tight", "font.family": "serif"})
SPH = ("sphere_d3", "sphere_d8")
TESTS = ["I75c", "I75d", "I75e", "I75f", "I75g"]


def save(f, name):
    f.savefig(FIG / f"{name}.pdf")
    if "png" in sys.argv:
        f.savefig(ROOT / "report" / "preview" / f"{name}.png", dpi=70)
    plt.close(f); print("wrote", name)


# ------------------------------------------------------------------ diagram helpers
def box(ax, x, y, w, h, txt, fc="#ffffff", ec=INK2, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")


def arrow(ax, p, q, txt=None, color=INK2, rad=0.0, fs=6.5, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if txt:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, ha="center", va="bottom",
                fontsize=fs, color=INK2, style="italic")


def blank(ax, w, h):
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); ax.set_aspect("equal")


LIGHT = {"in": "#eaf2fc", "sim": "#fdeee4", "model": "#e5f7f2", "out": "#fff6dc"}


def fig_pipeline():
    f, ax = plt.subplots(figsize=(7.0, 2.35)); blank(ax, 14, 4.7)
    box(ax, 1.5, 3.6, 2.6, 1.0, "real copies\n(7 skins, 4 test copies\nheld out)", LIGHT["in"], fs=6.0)
    box(ax, 1.5, 1.2, 2.6, 1.0, "single-magnet\nprobe skins\n(5 sites + 2 depths)", LIGHT["in"], fs=6.0)
    box(ax, 4.8, 1.2, 2.6, 1.0, "dipole fits:\nhow each magnet\nsinks / slides / tilts", LIGHT["sim"], fs=6.0)
    box(ax, 8.0, 1.2, 2.6, 1.0, "simulator:\nunlimited virtual copies\nwith random defects", LIGHT["sim"], fs=6.0)
    box(ax, 8.0, 3.6, 2.6, 1.0, "calibration model\n(attention, trained on\nreal + virtual copies)", LIGHT["model"], fs=6.0, bold=True)
    box(ax, 12.2, 3.6, 3.0, 1.0, "new physical copy:\nresting field + 5 presses\n→ location & force", LIGHT["out"], fs=6.0)
    box(ax, 12.2, 1.2, 3.0, 1.0, "0.6 mm / 14 g on\nunseen copies", LIGHT["out"], fs=6.2, bold=True)
    arrow(ax, (2.8, 3.6), (6.7, 3.6), "training episodes", fs=5.8)
    arrow(ax, (2.8, 1.2), (3.5, 1.2)); arrow(ax, (6.1, 1.2), (6.7, 1.2))
    arrow(ax, (8.0, 1.7), (8.0, 3.1), "virtual episodes", off=(0.95, -0.15), fs=5.8)
    arrow(ax, (9.3, 3.6), (10.7, 3.6)); arrow(ax, (12.2, 3.1), (12.2, 1.7))
    ax.text(1.5, 2.4, "superposition test:\nsum of probes ≈ full skin", ha="center", va="center", fontsize=5.8,
            color=INK2, style="italic")
    save(f, "fig_pipeline")


def fig_arch():
    f, ax = plt.subplots(figsize=(7.0, 5.7)); blank(ax, 10, 8.2)
    ax.text(0.1, 7.95, "(a) attention model (used for all headline results)", fontsize=8, weight="bold", color=INK)
    for i, x in enumerate((0.9, 2.1, 3.3)):
        box(ax, x, 6.8, 1.05, 0.8, f"cal. press {i+1}\nΔB(15)+x,y,F", LIGHT["in"], fs=5.8)
    ax.text(4.25, 6.8, "… k", fontsize=7, color=INK2, va="center")
    box(ax, 2.1, 5.55, 3.9, 0.7, "token MLP (+ resting field) → 128-number tokens", fs=6.3)
    box(ax, 2.1, 4.35, 3.9, 0.95, "self-attention × 2 layers\ncalibration presses compare notes", LIGHT["model"], fs=6.5)
    box(ax, 1.0, 2.9, 1.9, 0.75, "average →\nstyle vector z (32)", fs=6.2)
    box(ax, 7.4, 6.8, 2.4, 0.8, "query press\nΔB (15) + resting field", LIGHT["in"], fs=6.3)
    box(ax, 7.4, 5.55, 2.4, 0.7, "query MLP", fs=6.5)
    box(ax, 5.2, 2.9, 2.6, 0.95, "cross-attention:\nquery looks up the most\nsimilar calibration presses", LIGHT["model"], fs=6.0)
    box(ax, 3.5, 1.4, 5.4, 0.75, "decoder MLP  [query ΔB, z, looked-up c (128), resting field]", fs=6.4)
    box(ax, 8.4, 0.35, 2.6, 0.6, "x, y (mm), F (N)", LIGHT["out"], fs=6.8, bold=True)
    for x in (0.9, 2.1, 3.3):
        arrow(ax, (x, 6.4), (x if x == 2.1 else 2.1 + (x - 2.1) * 0.6, 5.9))
    arrow(ax, (2.1, 5.2), (2.1, 4.85)); arrow(ax, (1.6, 3.87), (1.1, 3.3))
    arrow(ax, (3.2, 3.87), (4.6, 3.4), "keys/values", off=(-0.55, 0.0))
    arrow(ax, (7.4, 6.4), (7.4, 5.9)); arrow(ax, (7.2, 5.2), (5.9, 3.4), "query", off=(0.55, -0.1))
    arrow(ax, (1.0, 2.5), (2.0, 1.8)); arrow(ax, (5.2, 2.4), (4.6, 1.8))
    arrow(ax, (8.6, 5.2), (6.0, 1.8), rad=-0.25)
    arrow(ax, (6.2, 1.1), (7.3, 0.5))
    save(f, "fig_arch")
    f, ax = plt.subplots(figsize=(5.6, 5.7)); blank(ax, 8, 8.2)
    ax.text(0.1, 7.95, "(b) mean-pool model (earlier version, ablation)", fontsize=8, weight="bold", color=INK)
    for i, x in enumerate((1.0, 2.4, 3.8)):
        box(ax, x, 6.8, 1.2, 0.8, f"cal. press {i+1}\nΔB+x,y,F", LIGHT["in"], fs=5.9)
        box(ax, x, 5.4, 1.2, 0.7, "same MLP", fs=6.0)
        arrow(ax, (x, 6.4), (x, 5.75))
        arrow(ax, (x, 5.05), (2.4 + (x - 2.4) * 0.3, 4.4))
    box(ax, 2.4, 4.0, 3.6, 0.7, "average (and max) → style z (32)", LIGHT["model"], fs=6.4)
    ax.text(2.4, 3.2, "each press is encoded alone;\nno comparison between presses,\nno look-up by the query", ha="center",
            fontsize=6.2, color=INK2, style="italic", va="center")
    box(ax, 6.6, 6.8, 2.0, 0.8, "query press\nΔB + resting field", LIGHT["in"], fs=6.0)
    box(ax, 4.0, 1.4, 5.6, 0.75, "decoder MLP  [query ΔB, z, resting field]", fs=6.4)
    box(ax, 6.6, 0.35, 2.4, 0.6, "x, y, F", LIGHT["out"], fs=6.8, bold=True)
    arrow(ax, (2.4, 3.65), (3.0, 1.8)); arrow(ax, (6.6, 6.4), (5.6, 1.8), rad=-0.15); arrow(ax, (5.6, 1.05), (6.3, 0.65))
    save(f, "fig_arch_mean")


def fig_skinsearch():
    """design path. x: lattice compliance relative to skin B (beam-model estimate; 75A scaled by the measured
    0.38x force). y: bending stiffness of the solid top layer relative to E/F/G's 0.6 mm sheet (plate ~ t^3)."""
    P = {"A": (0.7, 4.0), "B, C, D": (1.0, 4.0), "E": (3.0, 1.0), "F": (6.0, 1.0), "G": (13.0, 1.0),
         "H (thin top)": (13.0, 1 / 27), "I (tiles)": (13.0, 0.006), "I75 (75A)": (34.0, 0.0023)}
    notes = {"A": "first print:\n5 mm TPU, 1 mm deep magnet", "B, C, D": "10% slicer infill:\nsoftness set by slicer",
             "E": "woodpile lattice,\npitch 2.5 mm", "F": "pitch 2.8 mm", "G": "pitch 3.2 mm\n(measured only 2×\nsofter: sheet hides it)",
             "H (thin top)": "0.2 mm top layer", "I (tiles)": "separate 1.15 mm tiles:\nsizes still look alike,\nbest 95A (0.47 mm)",
             "I75 (75A)": "softer TPU: 2.6× signal,\n0.38× force; 0.32 mm"}
    f, ax = plt.subplots(figsize=(6.6, 3.4))
    order = ["A", "B, C, D", "E", "F", "G", "H (thin top)", "I (tiles)", "I75 (75A)"]
    for a, b in zip(order[:-1], order[1:]):
        if a == "H (thin top)":
            a = "G"
        ax.add_patch(FancyArrowPatch(P[a], P[b], arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK2,
                                     shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=0.15"))
    for i, n in enumerate(order):
        final = n.startswith("I")
        ax.scatter(*P[n], s=70 if final else 45, color=C[2] if final else C[0], zorder=3, ec="white", lw=0.8)
        dx, dy, ha = {"A": (0.75, 0.3, "right"), "B, C, D": (1.15, 2.6, "left"), "E": (1.0, 0.42, "center"),
                      "F": (1.0, 2.1, "center"), "G": (1.15, 1.6, "left"), "H (thin top)": (1.15, 1.0, "left"),
                      "I (tiles)": (0.8, 0.5, "right"), "I75 (75A)": (0.9, 2.6, "center")}[n]
        ax.annotate(f"{n}\n{notes[n]}", P[n], xytext=(P[n][0] * dx, P[n][1] * dy), fontsize=6.0, ha=ha, va="center",
                    color=INK, weight="normal",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#999999", shrinkA=0, shrinkB=4))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.12, 80); ax.set_ylim(0.001, 20)
    ax.set_xlabel("softness of the lattice under the surface (× skin B, estimate) →")
    ax.set_ylabel("← stiffness of the solid top layer\n(× E/F/G's 0.6 mm sheet, estimate)")
    ax.set_title("The skin design search, Nov 19 – Dec 5 (each arrow = one print-and-test round)", fontsize=8.5)
    ax.text(0.5, 0.0015, "goal: soft, local skin (bottom right)", fontsize=7, color=C[2], style="italic")
    save(f, "fig_skinsearch")


# ------------------------------------------------------------------ results (report2)
def load():
    R = {}
    for t in ("_main", "_scale"):
        p = OUT / f"report2{t}.pkl"
        if p.exists():
            R.update(pickle.load(open(p, "rb")))
    return R


def stat(d, nm, ens=False, metric="e"):
    d = d[d.member == nm] if ens else d[d.member < nm]
    v = d.groupby(["member", "draw"])[metric].apply(lambda x: np.sqrt((x ** 2).mean()))
    return v.groupby("member").mean().mean()


def within(d, nm):
    d = d[d.member < nm]
    return (d.e < 1).mean() * 100


GROUPS = [("no_sim", "real skins only (no simulator)", INK2), ("base", "base: 4 real skins + simulator", C[0]),
          ("head", "+ other careful copies", C[1]), ("long", "base, 3× training", C[3]),
          ("headlong", "+ copies, 3× training (best)", C[2])]


def fig_kcurve2(R):
    f, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for g, lab, col in GROUPS:
        ks = sorted({k for sk in TESTS if ("kcurve", g, sk) in R for k in R[("kcurve", g, sk)][0]})
        xs, ye, yf = [], [], []
        for k in ks:
            sks = [sk for sk in ("I75c", "I75d", "I75e", "I75g") if k in R.get(("kcurve", g, sk), ({},))[0]]
            if len(sks) < 4:
                continue
            xs.append(k)
            ye.append(np.mean([stat(R[("kcurve", g, sk)][0][k], R[("kcurve", g, sk)][1]) for sk in sks]))
            yf.append(np.mean([stat(R[("kcurve", g, sk)][0][k], R[("kcurve", g, sk)][1], metric="fe") for sk in sks]))
        ax[0].plot(xs, ye, "-o", color=col, ms=3.2, lw=1.6, label=lab)
        ax[1].plot(xs, yf, "-o", color=col, ms=3.2, lw=1.6)
    for a in ax:
        a.set_xscale("symlog", linthresh=1); a.set_xticks([0, 1, 2, 3, 5, 10, 20, 40], ["0", "1", "2", "3", "5", "10", "20", "40"])
        a.set_xlabel("calibration presses k")
    ax[0].set_ylabel("location error, RMS (mm)"); ax[1].set_ylabel("force error, RMS (g)"); ax[1].set_yscale("log")
    ax[1].set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    f.legend(*ax[0].get_legend_handles_labels(), fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    ax[0].set_title("location", fontsize=9); ax[1].set_title("force", fontsize=9)
    f.suptitle("Unseen copies I75c, I75d, I75e (board A) and I75g (board B); 20 random draws per k, mean of seeds",
               fontsize=8, y=1.02)
    f.tight_layout(); save(f, "fig_kcurve")


def fig_scaling2(R):
    f, ax = plt.subplots(figsize=(4.4, 2.8))
    for sim, col, lab in (("sim", C[0], "with simulator"), ("real", INK2, "real copies only")):
        xs, ys, pts = [], [], []
        for n in (0, 1, 2, 3, 5, 7):
            v = [stat(R[k][0][5], R[k][1]) for k in R if k[0] == "scale" and k[1].startswith(f"n{n}_{sim}_")]
            for vv in v:
                pts.append((n, vv))
            if v:
                xs.append(n); ys.append(np.mean(v))
        ax.plot(xs, ys, "-o", color=col, lw=1.8, ms=4, label=lab)
        if pts:
            p = np.array(pts); ax.scatter(p[:, 0] + (0.08 if sim == "sim" else -0.08), p[:, 1], s=8, color=col, alpha=0.35, lw=0)
    ax.set_xlabel("real copies in training"); ax.set_ylabel("location error, RMS (mm), k = 5")
    ax.set_xticks([0, 1, 2, 3, 5, 7]); ax.legend(fontsize=7)
    ax.set_title("Test: I75d (board A) + I75g (board B), never trained on", fontsize=8)
    save(f, "fig_scaling")


RING = [0, 1, 2, 3, 4, 5, 6, 7, 8]


def fig_regions(R):
    f, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    # (a) own-skin learning curve by ring (ml/out/where_test.txt, I75b own model, mean of 2 seeds)
    n = [100, 200, 400, 650, 1000]
    ring = {"centre 0–4 mm": [0.345, 0.27, 0.245, 0.23, 0.23], "middle 4–6 mm": [0.44, 0.35, 0.30, 0.285, 0.275],
            "edge 6–7.6 mm": [1.425, 1.005, 0.625, 0.75, 0.535]}
    for (lab, v), col in zip(ring.items(), (C[0], C[3], C[1])):
        ax[0].plot(n, v, "-o", color=col, ms=3, lw=1.6, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xticks(n, [str(x) for x in n])
    ax[0].set_xlabel("training presses (one skin, I75b)"); ax[0].set_ylabel("location error, RMS (mm)")
    ax[0].set_title("(a) more data: only the edge keeps improving", fontsize=8.5); ax[0].legend(fontsize=6.5)
    # (b) unseen copies, best model: error by ring vs k
    ks = (0, 5, 20); cols = (INK2, C[0], C[2])
    w = 0.26
    for j, (k, col) in enumerate(zip(ks, cols)):
        vals = []
        for lo, hi in zip(RING[:-1], RING[1:]):
            es = []
            for sk in ("I75c", "I75d", "I75e", "I75g"):
                d, nm = R[("kcurve", "headlong", sk)]
                if k in d:
                    dd = d[k]; dd = dd[(dd.member < nm) & (dd.r >= lo) & (dd.r < hi)]
                    es.append(dd.e.values)
            e = np.concatenate(es); vals.append(np.sqrt((e ** 2).mean()) if len(e) else np.nan)
        ax[1].bar(np.arange(len(vals)) + (j - 1) * w, vals, w * 0.92, color=col, label=f"k = {k}")
    ax[1].set_xticks(range(len(RING) - 1), [f"{a}–{b}" for a, b in zip(RING[:-1], RING[1:])])
    ax[1].set_xlabel("distance from skin centre (mm)"); ax[1].set_ylabel("location error, RMS (mm)")
    ax[1].set_title("(b) unseen copies: presses mainly help the outer rings", fontsize=8.5)
    ax[1].legend(fontsize=6.5, ncol=3, loc="upper left"); ax[1].grid(axis="x", visible=False)
    f.tight_layout(); save(f, "fig_regions")


def tables(R):
    """numbers for the LaTeX tables -> report/figures/report2_tables.txt"""
    L = []
    for g, lab, _ in GROUPS:
        for k in (0, 5, 20):
            cells = []
            for sk in TESTS:
                key = ("kcurve", g, sk)
                if key in R and k in R[key][0]:
                    d, nm = R[key][0][k], R[key][1]
                    cells.append(f"{sk} {stat(d, nm):.2f}/{stat(d, nm, True):.2f} {within(d, nm):.0f}% {stat(d, nm, metric='fe'):.0f}g")
            L.append(f"kcurve {g:9s} k={k:2d} " + " | ".join(cells))
    for kind in ("shapes", "core2"):
        for key in sorted(k for k in R if k[0] == kind):
            d, nm = R[key]
            for k in sorted(d):
                parts = []
                for lab in ("sphere_d3", "sphere_d8", "sphere_d5", "flat_d8"):
                    dd = d[k][d[k].label == lab]
                    if len(dd):
                        parts.append(f"{lab} {stat(dd, nm):.2f} mm {stat(dd, nm, metric='fe'):.0f} g")
                L.append(f"{kind} {key[1]:9s} {key[2]:11s} k={k:2d} " + " | ".join(parts))
    for key in sorted(k for k in R if k[0] == "ft"):
        d, nm = R[key]
        L.append(f"ft {key[1]:7s} {key[2]:5s} " + " | ".join(f"k{k} {stat(d[k], nm):.2f}/{stat(d[k], nm, metric='fe'):.0f}g" for k in sorted(d)))
    for key in sorted(k for k in R if k[0] == "scale"):
        d, nm = R[key]
        L.append(f"scale {key[1]:12s} {key[2]} " + " | ".join(f"k{k} {stat(d[k], nm):.2f}" for k in sorted(d)))
    (FIG / "report2_tables.txt").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    (ROOT / "report" / "preview").mkdir(exist_ok=True)
    if "diagrams" in sys.argv:
        fig_pipeline(); fig_arch(); fig_skinsearch()
    if "results" in sys.argv:
        R = load()
        if any(k[0] == "kcurve" for k in R):
            fig_kcurve2(R); fig_regions(R)
        if any(k[0] == "scale" for k in R):
            fig_scaling2(R)
        tables(R)
