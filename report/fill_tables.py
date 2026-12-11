"""Write LaTeX table rows from ml/out/report2_main.pkl -> report/figures/tab_*.tex (\\input by main.tex)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import make_figures2 as m2  # noqa: E402

FIG = m2.FIG; R = m2.load(); SPH = m2.SPH
COPIES = ["I75c", "I75d", "I75e", "I75f", "I75g"]
NAMES = [("no_sim", "Real skins only (no simulator)"), ("base", "Base (4 real skins + simulator)"),
         ("head", "+ other careful copies"), ("long", "Base, 3\\(\\times\\) training"),
         ("headlong", "+ other careful copies, 3\\(\\times\\) training")]


def cell(g, sk, k, ens=False, metric="e"):
    d, nm = R[("kcurve", g, sk)]
    return m2.stat(d[k], nm, ens, metric)


rows = []
for g, lab in NAMES:
    for ens in ((False, True) if g == "headlong" else (False,)):
        v = [cell(g, sk, 5, ens) for sk in COPIES]
        w = np.mean([(R[("kcurve", g, sk)][0][5].pipe(lambda d: d[d.member == R[("kcurve", g, sk)][1]] if ens else
                      d[d.member < R[("kcurve", g, sk)][1]]).e < 1).mean() * 100 for sk in COPIES])
        f = np.mean([cell(g, sk, 5, ens, "fe") for sk in COPIES])
        name = "\\quad ensemble of 2 seeds" if ens else lab
        pre = "\\rowcolor{best}" if g == "headlong" and not ens else ""
        rows.append(pre + name + " & " + " & ".join(f"{x:.2f}" for x in v) +
                    f" & \\textbf{{{np.mean(v):.2f}}} & {w:.0f}\\% & {f:.0f} \\\\" if g == "headlong" else
                    pre + name + " & " + " & ".join(f"{x:.2f}" for x in v) + f" & {np.mean(v):.2f} & {w:.0f}\\% & {f:.0f} \\\\")
(FIG / "tab_main.tex").write_text("\n".join(rows) + "\n")

# fine-tuning: copies with >= 50 sphere presses for every k (c, d, e, g)
FTC = ["I75c", "I75d", "I75e", "I75g"]; rows = []
for name, lab in (("none", "in-context only (no fine-tuning)"), ("light", "+ light fine-tune (20 steps)"),
                  ("scaled", "+ scaled fine-tune (3 steps per press)")):
    cs = []
    for k in (5, 10, 20, 40):
        if name == "none":
            e = np.mean([cell("headlong", sk, k) for sk in FTC]); f = np.mean([cell("headlong", sk, k, metric="fe") for sk in FTC])
        else:
            e = np.mean([m2.stat(R[("ft", name, sk)][0][k], R[("ft", name, sk)][1]) for sk in FTC])
            f = np.mean([m2.stat(R[("ft", name, sk)][0][k], R[("ft", name, sk)][1], metric="fe") for sk in FTC])
        cs.append(f"{e:.2f} / {f:.0f}")
    rows.append(lab + " & " + " & ".join(cs) + " \\\\")
(FIG / "tab_ft.tex").write_text("\n".join(rows) + "\n")

# generalisation: I75g CORE 1 vs CORE 2, k = 5
rows = []
for g, lab in (("no_sim", "no simulator"), ("base", "base"), ("headlong", "best")):
    for sk, sh in (("I75g_core1", "CORE~1"), ("I75g_core2", "CORE~2 (new sheet)")):
        d, nm = R[("core2", g, sk)]; d = d[5]
        cs = []
        for l in ("sphere_d3", "sphere_d8", "sphere_d5", "flat_d8"):
            dd = d[d.label == l]
            cs.append(f"{m2.stat(dd, nm):.2f} / {m2.stat(dd, nm, metric='fe'):.0f}")
        rows.append(("\\rowcolor{best}" if g == "headlong" else "") + f"{lab}, {sh} & " + " & ".join(cs) + " \\\\")
(FIG / "tab_gen.tex").write_text("\n".join(rows) + "\n")
import re
tex = (FIG.parent / "main.tex").read_text(encoding="utf-8")
for t in ("main", "ft", "gen"):
    body = (FIG / f"tab_{t}.tex").read_text()
    tex = re.sub(rf"%BEGIN_{t}\n.*?%END_{t}", lambda m: f"%BEGIN_{t}\n{body}%END_{t}", tex, flags=re.S)
(FIG.parent / "main.tex").write_text(tex, encoding="utf-8")
for t in ("main", "ft", "gen"):
    print(f"--- {t}\n" + (FIG / f"tab_{t}.tex").read_text())
