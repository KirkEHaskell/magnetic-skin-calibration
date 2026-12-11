"""Run several training experiments in one go and compare them in one table.

Each experiment is one run of trainSmallModelForQuick1IndenterSheet.py (its usual models/<time>/
folder is still made). The full output of all of them goes to models/suite_<time>.txt, and a
summary table is printed at the end.

Run (from the project folder):
  python ml/run_suite.py            # the default suite (C: skin C vs B, calibration)
  python ml/run_suite.py memorize   # seeds, augmentation
  python ml/run_suite.py orient     # ORIENT 1 and the window model
  python ml/run_suite.py B          # skin B vs skin A
  python ml/run_suite.py A          # the skin A suite
  python ml/run_suite.py --dry      # only print the commands
Edit SUITES to change what runs.
"""
import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "ml" / "trainSmallModelForQuick1IndenterSheet.py"
C = "data/collect/"

# Skin A (flipped lft magnet), VARIETY 3 runs: centered 200 g, offset 200 g, offset 300 g (fast)
V3_A = [C + "20261127_162007", C + "20261127_175217", C + "20261127_191427"]
QUICK1_A = C + "20261119_014003"

# Skin B (softer, all magnets the same way), VARIETY 3, offset 3 mm, 300 g, 120 presses
V3_B = C + "20261127_214251"

SUITES = {  # name -> [(experiment, arguments)]
    "A": [
        ("new run, unseen spots",               [V3_A[2], "--split", "spot"]),
        ("new run, unseen spots, no position",  [V3_A[2], "--split", "spot", "--pos-weight", "0"]),
        ("all 3 V3 runs, unseen spots",         V3_A + ["--split", "spot"]),
        ("all 3 V3 runs -> QUICK 1",            V3_A + ["--test", QUICK1_A]),
    ],
    # Skin B vs skin A, same sheet and settings (offset 3 mm, 300 g, 120 presses each)
    "B": [
        ("skin A, unseen spots (for comparison)", [V3_A[2], "--split", "spot"]),
        ("skin B, unseen spots",                  [V3_B, "--split", "spot"]),
        ("skin B, unseen spots, no position",     [V3_B, "--split", "spot", "--pos-weight", "0"]),
        ("train skin A -> test skin B",           [V3_A[2], "--test", V3_B]),
        ("train skin B -> test skin A",           [V3_B, "--test", V3_A[2]]),
    ],
}
# Skin B, ORIENT 1 (edge90 turned 0..150 deg, 2 copies), offset 3 mm, 300 g, 120 presses
ORIENT_B = C + "20261128_125820"
WIN = ["--window", "5", "--stride", "10"]  # last ~1 s of the press, 5 samples
SUITES["orient"] = [
    ("ORIENT, unseen spots",                 [ORIENT_B, "--split", "spot"]),
    ("ORIENT, unseen spots, 1 s window",     [ORIENT_B, "--split", "spot"] + WIN),
    ("V3 skin B, unseen spots",              [V3_B, "--split", "spot"]),
    ("V3 skin B, unseen spots, 1 s window",  [V3_B, "--split", "spot"] + WIN),
]
# Memorizing (Nov 28): how much do seeds move things, does augmentation or a smaller model help?
SUITES["memorize"] = (
    [(f"ORIENT, seed {k}",                [ORIENT_B, "--split", "spot", "--seed", str(k)]) for k in (0, 1, 2)]
    + [(f"ORIENT, augment, seed {k}",     [ORIENT_B, "--split", "spot", "--augment", "--seed", str(k)])
       for k in (0, 1, 2)]
    + [("ORIENT, small model (16)",       [ORIENT_B, "--split", "spot", "--hidden", "16"]),
       ("V3 skin B",                      [V3_B, "--split", "spot"]),
       ("V3 skin B, augment",             [V3_B, "--split", "spot", "--augment"])]
)
# Skin C (Nov 28), first run: chips were at the wrong gain (reset by a cable unplug), readings 10x too big
# and ~3x noisier. session.json has field_scale 0.1, so training sees true mT (signals then match B); still
# ~3x noisier than a normal run, so a rerun after a USB replug is the clean cross-skin test.
ORIENT_C_BAD = C + "20261128_164532"
# Clean skin C runs on ORIENT 1 (after a USB replug): 5 rounds (60 presses) + 9 presses of a run the
# load cell stopped. Together they are "skin C".
ORIENT_C = [C + "20261128_182801", C + "20261128_181044"]
CALIB = ROOT / "ml" / "calib_test.py"
SUITES["C"] = [
    ("ORIENT skin C, unseen spots",          ORIENT_C + ["--split", "spot"]),
    ("ORIENT skin C, unseen spots, augment", ORIENT_C + ["--split", "spot", "--augment"]),
    ("ORIENT skin B, unseen spots",          [ORIENT_B, "--split", "spot"]),
    ("train skin B -> test skin C",          [ORIENT_B, "--test"] + ORIENT_C),
    ("train skin C -> test skin B",          ORIENT_C + ["--test", ORIENT_B]),
    ("skin C wrong-gain run -> clean C",     [ORIENT_C_BAD, "--test"] + ORIENT_C),
    # calibration: model trained on B, then K presses of C to calibrate, tested on the rest of C
    ("calibrate B's model on C",             [ORIENT_B, "--target", ORIENT_C[0], "--k", "6", "12", "24"],
     CALIB),
]
# Skin C, ORIENT 2 (Nov 28, 5 rounds, 60 presses): 2 more printed copies of the same orientations.
# Pooled with ORIENT 1 the spot split leaves out one of 4 copies at a time (trains on 3, not 1).
ORIENT2_C = C + "20261128_190655"
ORIENT12_C = ORIENT_C + [ORIENT2_C]
SUITES["copies"] = [
    ("ORIENT 1 skin C (2 copies)",            ORIENT_C + ["--split", "spot"]),
    ("ORIENT 2 skin C (2 copies)",            [ORIENT2_C, "--split", "spot"]),
    ("ORIENT 1+2 skin C (4 copies)",          ORIENT12_C + ["--split", "spot"]),
    ("ORIENT 1+2 skin C, augment",            ORIENT12_C + ["--split", "spot", "--augment"]),
    ("ORIENT 1+2 skins B+C (4 copies)",       ORIENT12_C + [ORIENT_B, "--mix-skins", "--split", "spot"]),
    ("ORIENT 1 C -> ORIENT 2 C (new copies)", ORIENT_C + ["--test", ORIENT2_C]),
]
# Skin C, ORIENT 4 (Nov 28, 60 presses). Run as --sheet orient_3 by mistake with ORIENT 4 on the base;
# its files were relabeled to ORIENT 4 afterwards (see "relabeled" in its session.json).
ORIENT4_C = C + "20261128_194700"
ORIENT124_C = ORIENT12_C + [ORIENT4_C]
SUITES["copies"] += [
    ("ORIENT 4 skin C (2 copies)",            [ORIENT4_C, "--split", "spot"]),
    ("ORIENT 1+2+4 skin C (6 copies)",        ORIENT124_C + ["--split", "spot"]),
    ("ORIENT 1+2+4 skin C, augment",          ORIENT124_C + ["--split", "spot", "--augment"]),
    ("ORIENT 1+2 C -> ORIENT 4 C (new copies)", ORIENT12_C + ["--test", ORIENT4_C]),
]
# Skin C, ORIENT 3 (Nov 28, 60 presses, the real ORIENT 3 run). With it all 4 ORIENT sheets = 8 copies.
ORIENT3_C = C + "20261128_203305"
ORIENT_ALL_C = ORIENT124_C + [ORIENT3_C]
SUITES["copies"] += [
    ("ORIENT 3 skin C (2 copies)",            [ORIENT3_C, "--split", "spot"]),
    ("ORIENT 1-4 skin C (8 copies)",          ORIENT_ALL_C + ["--split", "spot"]),
    ("ORIENT 1-4 skin C, augment",            ORIENT_ALL_C + ["--split", "spot", "--augment"]),
    ("ORIENT 1+2+4 C -> ORIENT 3 C (new copies)", ORIENT124_C + ["--test", ORIENT3_C]),
]
# Skin C on the VARIETY sheets (Nov 28, offset 3 mm, 300 g, 5 rounds): the hard-skin baseline the
# soft skins (soft_p25/p28/p32) will be compared against on the same sheets. Add V5, V3 when run.
V4_C = C + "20261128_214631"
V5_C = C + "20261128_225015"
VARIETY_C = [V4_C, V5_C]
SUITES["variety"] = [
    ("VARIETY 4 skin C, unseen spots",       [V4_C, "--split", "spot"]),
    ("VARIETY 5 skin C, unseen spots",       [V5_C, "--split", "spot"]),
    ("VARIETY 4 C -> VARIETY 5 C (new copies)", [V4_C, "--test", V5_C]),
    ("VARIETY skin C, unseen spots",         VARIETY_C + ["--split", "spot"]),
    ("V3 skin B -> VARIETY 4 skin C",        [V3_B, "--test", V4_C]),
]
# ---- "all" (Nov 28 evening): one long run that answers the open questions with everything so far.
# Data check before it (rest field, saturation, signal per run): every run is usable; skin C's rest
# field was the same to 0.03 mT over all its runs (no drift over ~5 h of pressing); no saturation.
ORIENT_BY_SHEET = {1: ORIENT_C, 2: [ORIENT2_C], 3: [ORIENT3_C], 4: [ORIENT4_C]}  # skin C, 2 copies each


def orient(*sheets):
    return [f for s in sheets for f in ORIENT_BY_SHEET[s]]


SPOT = ["--split", "spot"]
SUITES["all"] = (
    # 1. How much do results move from the random start alone? (judge every other gap against this)
    [(f"Q1 ORIENT 1-4 C, 8 copies, seed {k}", orient(1, 2, 3, 4) + SPOT + ["--seed", str(k)]) for k in (0, 1, 2)]
    # 2. More printed copies -> better on copies never seen? Same test sheet, growing training set.
    + [("Q2 train O1 (2 copies) -> O3",        orient(1) + ["--test"] + orient(3)),
       ("Q2 train O1+2 (4) -> O3",             orient(1, 2) + ["--test"] + orient(3)),
       ("Q2 train O1+2+4 (6) -> O3",           orient(1, 2, 4) + ["--test"] + orient(3)),
       ("Q2 train O2 (2) -> O4",               orient(2) + ["--test"] + orient(4)),
       ("Q2 train O1+2 (4) -> O4",             orient(1, 2) + ["--test"] + orient(4)),
       ("Q2 train O1+2+3 (6) -> O4",           orient(1, 2, 3) + ["--test"] + orient(4))]
    # 3. More presses on the SAME copies (skin B and the wrong-gain C run, both ORIENT 1) -> does it help?
    + [("Q3 O1 C + O1 B + O1 C-badgain -> O3", orient(1) + [ORIENT_B, ORIENT_C_BAD, "--mix-skins", "--test"]
        + orient(3))]
    # 4. With 4x the data: do augment / the 1 s window / a smaller model help now?
    + [("Q4 ORIENT 1-4 C, augment",            orient(1, 2, 3, 4) + SPOT + ["--augment"]),
       ("Q4 ORIENT 1-4 C, 1 s window",         orient(1, 2, 3, 4) + SPOT + WIN),
       ("Q4 ORIENT 1-4 C, window + augment",   orient(1, 2, 3, 4) + SPOT + WIN + ["--augment"]),
       ("Q4 ORIENT 1-4 C, small model (16)",   orient(1, 2, 3, 4) + SPOT + ["--hidden", "16"])]
    # 5. Is a new skin as hard as new copies? Same unseen copies (ORIENT 1), same-skin vs other skin.
    + [("Q5 train C O2+3+4 -> C O1 (same skin)",  orient(2, 3, 4) + ["--test"] + orient(1)),
       ("Q5 train C O2+3+4 -> B O1 (new skin)",   orient(2, 3, 4) + ["--test", ORIENT_B])]
    # 6. Shapes (VARIETY: spheres 3 / 8 mm, flat, edge): skin C baseline for the soft skins
    + [("Q6 VARIETY 4 C, unseen spots",        [V4_C] + SPOT),
       ("Q6 VARIETY 3 B -> VARIETY 4 C",       [V3_B, "--test", V4_C]),
       ("Q6 VARIETY 4 C -> VARIETY 3 B",       [V4_C, "--test", V3_B])]
)
# ---- Soft skin G (soft_p32) vs skin C on the same sheets (Nov 29). Same sheets, same settings
# (offset 3 mm, 300 g, 5 rounds); the d3/d8 column is the point: can the soft skin tell the spheres apart?
V5_G = C + "20261129_001204"
V4_G = C + "20261129_123044"
SUITES["soft"] = [
    ("C  VARIETY 4+5 (6 copies), unseen spots", [V4_C, V5_C] + SPOT),
    ("G  VARIETY 4+5 (6 copies), unseen spots", [V4_G, V5_G] + SPOT),
    ("C  VARIETY 4 -> 5 (new copies)",          [V4_C, "--test", V5_C]),
    ("G  VARIETY 4 -> 5 (new copies)",          [V4_G, "--test", V5_G]),
    ("C  VARIETY 5 -> 4 (new copies)",          [V5_C, "--test", V4_C]),
    ("G  VARIETY 5 -> 4 (new copies)",          [V5_G, "--test", V4_G]),
    ("C  VARIETY 4+5, 1 s window",              [V4_C, V5_C] + SPOT + WIN),
    ("G  VARIETY 4+5, 1 s window",              [V4_G, V5_G] + SPOT + WIN),
    ("C -> G (other skin design)",              [V4_C, V5_C, "--test", V4_G, V5_G]),
]
DEFAULT_SUITE = "soft"


def grab(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


def sphere_size(text):
    """From the last confusion table: of the sphere presses the model called a sphere, % with the
    right size (sphere_d3 vs sphere_d8; chance 50%). None if the sheet has under 2 sphere sizes."""
    i = text.rfind("confusion (rows = true, columns = predicted):")
    if i < 0:
        return None
    lines = text[i:].splitlines()[1:]
    cols = lines[0].split()[1:]  # header: "pred <labels...>", then a "label" line
    rows = {}
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) != len(cols) + 1 or not all(p.isdigit() for p in parts[1:]):
            break
        rows[parts[0]] = dict(zip(cols, map(int, parts[1:])))
    s = [k for k in rows if k.startswith("sphere_") and k in cols]
    tot = sum(rows[k][c] for k in s for c in s)
    return 100.0 * sum(rows[k][k] for k in s) / tot if len(s) >= 2 and tot else None


def summary(text):
    return dict(
        sph=sphere_size(text),
        acc=grab(r"indenter accuracy \(contact samples, n=\d+\): ([\d.]+)%", text),
        press=grab(r"per-press accuracy \(average over the press\): ([\d.]+)%", text),
        base=grab(r"baseline \(nearest average pattern\)[^:]*: ([\d.]+)%", text),
        pos=grab(r"position \(where[^)]*\): mean error ([\d.]+) mm", text),
        pos_c=grab(r"\(guess center: ([\d.]+) mm\)", text),
        r2=grab(r"R\^2 (-?[\d.]+)", text),
        own=grab(r"accuracy on its own training data: ([\d.]+)%", text),
        folder=grab(r"saved model and report to (.+)", text, str),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", nargs="?", default=DEFAULT_SUITE, choices=sorted(SUITES),
                    help=f"which set of experiments (default {DEFAULT_SUITE})")
    ap.add_argument("--dry", action="store_true", help="print the commands, run nothing")
    args = ap.parse_args()
    SUITE = SUITES[args.suite]

    log_path = ROOT / "models" / f"suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    rows, extra = [], []
    for i, entry in enumerate(SUITE, 1):
        name, a = entry[0], entry[1]
        script = entry[2] if len(entry) > 2 else TRAIN  # another script: its own summary is shown at the end
        cmd = [sys.executable, str(script)] + a
        print(f"\n######## {i}/{len(SUITE)}: {name}\n  python {script.relative_to(ROOT)} {' '.join(a)}", flush=True)
        if args.dry:
            continue
        lines = []
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as p:
            for line in p.stdout:  # show it live and keep it
                print(line, end="", flush=True)
                lines.append(line)
        text = "".join(lines)
        log_path.parent.mkdir(exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"######## {name}\npython {script.name} {' '.join(a)}\n{text}\n")
        if script == TRAIN:
            rows.append((name, summary(text), p.returncode))
        else:
            tail = text[text.find("SUMMARY"):] if "SUMMARY" in text else f"FAILED (exit {p.returncode}), see the log"
            extra.append(f"\n{name}:\n{tail.rstrip()}")
    if args.dry:
        return

    def pct(v):
        return "   -" if v is None else f"{v:4.0f}%"
    head = (f"{'experiment':<38}{'samples':>8}{'presses':>8}{'baseline':>9}{'train':>7}"
            f"{'position err':>14}{'force R2':>9}{'d3/d8':>7}")
    table = ["", "=" * len(head), "SUMMARY (indenter accuracy on held-out data; position: model vs guessing the center)",
             head]
    for name, s, rc in rows:
        if rc != 0:
            table.append(f"{name:<38}  FAILED (exit {rc}), see the log")
            continue
        pos = "-" if s["pos"] is None else f"{s['pos']:.2f} vs {s['pos_c']:.2f}"
        r2 = "-" if s["r2"] is None else f"{s['r2']:.3f}"
        table.append(f"{name:<38}{pct(s['acc']):>8}{pct(s['press']):>8}{pct(s['base']):>9}"
                     f"{pct(s['own']):>7}{pos:>14}{r2:>9}{pct(s['sph']):>7}")
    table.append("(train = accuracy on its own training data; far above 'samples' means it memorizes;"
                 "\n d3/d8 = sphere presses called a sphere that got the right size, chance 50%)")
    table += extra
    table.append(f"\nfull output: {log_path}")
    print("\n".join(table))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(table) + "\n")


if __name__ == "__main__":
    main()
