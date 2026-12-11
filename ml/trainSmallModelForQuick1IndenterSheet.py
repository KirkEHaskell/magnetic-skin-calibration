"""Train a small PyTorch model on rig data (host/collect.py sessions).

Input:  15 numbers per sample = change in field (mT) on each chip axis, relative to the mean of
        that press's no-contact baseline (5 chips x Bx, By, Bz, board frame).
Output: (a) softmax over the 4 indenters of the sheet, (b) load cell force in grams,
        (c) where the indenter touches the skin: (cx, cy) in mm from the skin center, printer /
        sheet axes (+x right, +y toward the back). Known from collect.py's off-center presses:
        the indenter is at minus the offset. Centered presses teach (0, 0).

Window (--window W --stride S, Nov 28): instead of one instant, the model sees the last W
        samples of the same press, S samples apart (the skin streams ~45 samples/s, so
        --window 5 --stride 10 spans ~1 s). Answers are for the newest sample. W = 1 (default)
        is the one-instant model. A press's first (W-1)*S samples have no full window and are
        left out (they are before contact anyway).

Augment (--augment, Nov 28): while training, every sample's field is multiplied by a random
        gain (one for the whole skin, +-AUG_GAIN, and one per chip, +-AUG_CHIP_GAIN) and gets
        AUG_NOISE_MT of random noise. Labels stay the same. The model can't lean on exact field
        values, only on the pattern, which should memorize less (copy-to-copy print differences,
        and later skin-to-skin and aging differences). Test data is never augmented.
Seed (--seed N): which random start the model gets. Accuracy moves a few points between seeds,
        so compare changes against that.
Memorizing check: each fold also reports the accuracy on its own training data. A big gap to the
        unseen-spot accuracy means the model memorizes the training presses.

Model:  15*W -> 64 -> 64 (ReLU) -> three heads: 4 logits, 1 force value, 2 position values.
Loss:   cross entropy on contact samples (force >= CONTACT_MIN_G) + FORCE_WEIGHT * MSE on force
        (all samples, including no-contact ones, so the force head learns "zero" too)
        + POS_WEIGHT * MSE on the position (contact samples only; --pos-weight 0 turns it off,
        e.g. to see whether learning "where" helps the indenter accuracy).

Evaluation never mixes samples from one press between train and test: samples within a press
are nearly identical, so a random split would score falsely high.
  - default: leave-one-round-out cross validation over the given sessions (each round has one
    press per indenter), then a final model trained on everything
  - --test SESSION...: train on the positional sessions, test on these (e.g. a different day)

Run (from the project folder):
  python ml/train.py                                   # all sessions in data/collect
  python ml/train.py data/collect/20261119_014003       # just this one
  python ml/train.py data/collect/DAY1 --test data/collect/DAY2
Output: models/<date_time>/ model.pt, report.txt, confusion.png, force.png
Load a trained model elsewhere with load_model(path) and predict(model, dB) at the bottom.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
CHIPS = ["ctr", "rgt", "lft", "far", "near"]
CHANNELS = [f"{a}_{c}" for c in CHIPS for a in "XYZ"]

CFG = dict(
    CONTACT_MIN_G=20.0,   # samples below this are "no contact": no indenter label
    HIDDEN=64,
    EPOCHS=80,
    BATCH=256,
    LR=1e-3,
    WEIGHT_DECAY=1e-4,
    FORCE_SCALE=100.0,    # force target in units of 100 g, so both losses are similar size
    FORCE_WEIGHT=1.0,
    POS_SCALE=3.0,        # position target in units of 3 mm (the largest offset collected so far)
    POS_WEIGHT=1.0,
    WINDOW=1,             # samples the model sees (1 = just this instant)
    STRIDE=5,             # samples between them
    AUGMENT=False,
    AUG_GAIN=0.10,        # whole-skin gain, +-10 %
    AUG_CHIP_GAIN=0.10,   # extra per-chip gain, +-10 %
    AUG_NOISE_MT=0.02,    # random noise per value, mT (the skin's own noise is ~0.009)
    SEED=0,
)


def input_cols():
    """Model input columns: this sample's 15 values, then each earlier one in the window."""
    cols = ["d" + c for c in CHANNELS]
    for k in range(1, CFG["WINDOW"]):
        cols += [f"d{c}_lag{k}" for c in CHANNELS]
    return cols


def add_window(df):
    """Adds the earlier samples of each press as lag columns; drops rows without a full window."""
    if CFG["WINDOW"] <= 1:
        return df
    df = df.sort_values(["press", "t"]).copy()
    base = ["d" + c for c in CHANNELS]
    g = df.groupby("press", sort=False)[base]
    for k in range(1, CFG["WINDOW"]):
        lag = g.shift(k * CFG["STRIDE"])
        lag.columns = [f"d{c}_lag{k}" for c in CHANNELS]
        df = pd.concat([df, lag], axis=1)
    return df.dropna(subset=input_cols()).reset_index(drop=True)


# ---------------------------------------------------------------- data
def load_session(folder):
    """One row per sample: dB (15), force_g, label, group (session/round), press id, phase."""
    folder = Path(folder)
    sess = json.loads((folder / "session.json").read_text())
    sign = sess["settings"].get("FORCE_SIGN", 1)  # early runs stored force with the wrong sign
    skin = sess.get("skin") or "A"  # every run before --skin existed used skin A
    df = pd.read_csv(folder / "samples.csv")
    b_cols = [c + "_mT" for c in CHANNELS]
    base = df[df.phase == "baseline"].groupby("press")[b_cols].mean()
    df = df[df.phase != "baseline"].copy()
    db = df[b_cols].values - base.loc[df.press].values
    # Correction written into session.json after the run, e.g. 0.1 for a run whose chips were at
    # their default gain (readings exactly 10x too big; see collect.py check_board).
    db = db * sess.get("field_scale", 1.0)
    out = pd.DataFrame(db, columns=["d" + c for c in CHANNELS], index=df.index)
    out["force_g"] = df.F_g_est.values * sign
    out["label"] = df.label.values
    out["phase"] = df.phase.values
    out["press"] = folder.name + "/" + df.press.astype(str)
    out["group"] = folder.name + "/r" + df["round"].astype(str)
    out["session"] = folder.name
    out["skin"] = skin
    out["t"] = df.t_s.values
    # Sheets that repeat an indenter (VARIETY 3): which copy of its indenter each position is
    # (0, 1, 2 in position order), for --split spot.
    copy = {}
    for lab, g in df.groupby("label"):
        for k, p in enumerate(sorted(g["pos"].unique())):
            copy[(lab, p)] = k
    # Keyed by sheet, not session: two runs on the same sheet share their spots, so holding out
    # a spot holds it out of every run (no leak from the other run's presses at that spot).
    sheet = str(sess.get("sheet", folder.name)).replace(" ", "_")
    out["spot"] = [f"{sheet}/copy{copy[(l, p)]}" for l, p in zip(df.label, df["pos"])]
    out["pos"] = df["pos"].values
    # Off-center presses (collect.py OFFSET_MM): skin center minus indenter center, sheet mm.
    # Only for reporting; the model is never given it.
    ox = df["off_x_mm"].values if "off_x_mm" in df else np.zeros(len(df))
    oy = df["off_y_mm"].values if "off_y_mm" in df else np.zeros(len(df))
    out["off_x"], out["off_y"] = ox, oy
    out["offset_mm"] = np.hypot(ox, oy)
    # Where the indenter touches the skin, from the skin center (the offset moved the skin, so
    # the indenter is at minus the offset). The model learns this from the skin readings.
    out["cx"], out["cy"] = -ox, -oy
    return out


def load(folders):
    return add_window(pd.concat([load_session(f) for f in folders], ignore_index=True))


def find_sessions():
    return sorted(p for p in (ROOT / "data" / "collect").iterdir()
                  if (p / "samples.csv").exists())


# ---------------------------------------------------------------- model
class SkinNet(nn.Module):
    def __init__(self, n_in, n_cls, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.cls = nn.Linear(hidden, n_cls)
        self.force = nn.Linear(hidden, 1)
        self.pos = nn.Linear(hidden, 2)

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), self.force(h).squeeze(-1), self.pos(h)


def to_tensors(df, labels, mu, sd):
    x = torch.tensor((df[input_cols()].values - mu) / sd, dtype=torch.float32)
    y = torch.tensor([labels.index(v) for v in df.label], dtype=torch.long)
    f = torch.tensor(df.force_g.values / CFG["FORCE_SCALE"], dtype=torch.float32)
    contact = torch.tensor(df.force_g.values >= CFG["CONTACT_MIN_G"])
    p = torch.tensor(np.stack([df.cx.values, df.cy.values], 1) / CFG["POS_SCALE"], dtype=torch.float32)
    return x, y, f, contact, p


def train(df, labels):
    torch.manual_seed(CFG["SEED"])
    cols = input_cols()
    mu, sd = df[cols].values.mean(0), df[cols].values.std(0) + 1e-6
    x, y, f, contact, p = to_tensors(df, labels, mu, sd)
    if CFG["AUGMENT"]:
        mu_t, sd_t = torch.tensor(mu, dtype=torch.float32), torch.tensor(sd, dtype=torch.float32)
        xr = x * sd_t + mu_t  # back to mT
        chip_of = torch.tensor([(j % len(CHANNELS)) // 3 for j in range(len(cols))])  # column -> chip
    model = SkinNet(len(cols), len(labels), CFG["HIDDEN"])
    opt = torch.optim.Adam(model.parameters(), lr=CFG["LR"], weight_decay=CFG["WEIGHT_DECAY"])
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
    n = len(x)
    for _ in range(CFG["EPOCHS"]):
        model.train()
        for idx in torch.randperm(n).split(CFG["BATCH"]):
            if CFG["AUGMENT"]:
                b = len(idx)
                g = 1 + CFG["AUG_GAIN"] * (2 * torch.rand(b, 1) - 1)
                gc = 1 + CFG["AUG_CHIP_GAIN"] * (2 * torch.rand(b, len(CHIPS)) - 1)
                xb = xr[idx] * g * gc[:, chip_of] + CFG["AUG_NOISE_MT"] * torch.randn(b, len(cols))
                xb = (xb - mu_t) / sd_t
            else:
                xb = x[idx]
            logits, fp, pp = model(xb)
            m = contact[idx]
            loss = CFG["FORCE_WEIGHT"] * mse(fp, f[idx])
            if m.any():
                loss = loss + ce(logits[m], y[idx][m])
                if CFG["POS_WEIGHT"] > 0:
                    loss = loss + CFG["POS_WEIGHT"] * mse(pp[m], p[idx][m])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return dict(model=model, mu=mu, sd=sd, labels=labels, cols=cols)


@torch.no_grad()
def predict(bundle, db):
    """db: array (n, 15 * window) of field changes in mT, input_cols() order. Returns (probabilities (n, 4),
    force_g (n,), contact position (n, 2) in mm from the skin center)."""
    m = bundle["model"]
    m.eval()
    x = torch.tensor((np.asarray(db, dtype=float) - bundle["mu"]) / bundle["sd"], dtype=torch.float32)
    logits, fp, pp = m(x)
    return (torch.softmax(logits, -1).numpy(), fp.numpy() * CFG["FORCE_SCALE"],
            pp.numpy() * bundle.get("pos_scale", CFG["POS_SCALE"]))


def evaluate(bundle, df):
    """Per-sample predictions added as columns."""
    prob, fp, pp = predict(bundle, df[bundle.get("cols", ["d" + c for c in CHANNELS])].values)
    out = df.copy()
    out["pred"] = [bundle["labels"][i] for i in prob.argmax(1)]
    out["p_max"] = prob.max(1)
    out["force_pred"] = fp
    out["cx_pred"], out["cy_pred"] = pp[:, 0], pp[:, 1]
    for i, lab in enumerate(bundle["labels"]):
        out["p_" + lab] = prob[:, i]
    return out


# ---------------------------------------------------------------- report
def centroid_baseline(train_df, test_df, labels):
    """Nearest average pattern (direction only): the simplest possible classifier."""
    cols = ["d" + c for c in CHANNELS]
    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    tr = train_df[train_df.force_g >= CFG["CONTACT_MIN_G"]]
    te = test_df[test_df.force_g >= CFG["CONTACT_MIN_G"]]
    cents = np.stack([unit(tr[tr.label == lab][cols].values).mean(0) for lab in labels])
    pred = (unit(te[cols].values) @ unit(cents).T).argmax(1)
    return (np.array(labels)[pred] == te.label.values).mean()


def summarize(res, labels, title):
    lines = [f"== {title}"]
    c = res[res.force_g >= CFG["CONTACT_MIN_G"]]
    acc = (c.pred == c.label).mean()
    lines.append(f"indenter accuracy (contact samples, n={len(c)}): {acc:.1%}   (chance {1 / len(labels):.0%})")
    # one vote per press: average the softmax over its contact samples
    pp = c.groupby("press").agg({**{"p_" + l: "mean" for l in labels}, "label": "first"})
    press_pred = pp[["p_" + l for l in labels]].values.argmax(1)
    lines.append(f"per-press accuracy (average over the press): "
                 f"{(np.array(labels)[press_pred] == pp.label.values).mean():.1%} of {len(pp)} presses")
    bins = [20, 60, 120, 180, 1e9]
    names = ["20-60 g", "60-120 g", "120-180 g", "180+ g"]
    by = c.groupby(pd.cut(c.force_g, bins, labels=names), observed=False).apply(
        lambda g: f"{(g.pred == g.label).mean():.0%} (n={len(g)})" if len(g) else "-", include_groups=False)
    lines.append("accuracy by force: " + ", ".join(f"{k} {v}" for k, v in by.items()))
    if "offset_mm" in c and c.offset_mm.max() > 0.05:
        ob = [-0.01, 0.05, 1, 2, 3, 1e9]
        on = ["centered", "0-1 mm", "1-2 mm", "2-3 mm", "3+ mm"]
        by_off = c.groupby(pd.cut(c.offset_mm, ob, labels=on), observed=False).apply(
            lambda g: f"{(g.pred == g.label).mean():.0%} (n={len(g)})" if len(g) else "-", include_groups=False)
        lines.append("accuracy by offset: " + ", ".join(f"{k} {v}" for k, v in by_off.items() if v != "-"))
    by_phase = c.groupby("phase").apply(lambda g: f"{(g.pred == g.label).mean():.0%}", include_groups=False)
    lines.append("accuracy by phase: " + ", ".join(f"{k} {v}" for k, v in by_phase.items()))
    err = res.force_pred - res.force_g
    ss = ((res.force_g - res.force_g.mean()) ** 2).sum()
    lines.append(f"force: mean abs error {err.abs().mean():.1f} g, RMS {np.sqrt((err ** 2).mean()):.1f} g, "
                 f"R^2 {1 - (err ** 2).sum() / ss:.3f} (all samples, {res.force_g.min():.0f} to {res.force_g.max():.0f} g)")
    lines += position_lines(c)
    cm = pd.crosstab(c.label, c.pred).reindex(index=labels, columns=labels, fill_value=0)
    lines.append("confusion (rows = true, columns = predicted):\n" + cm.to_string())
    return "\n".join(lines), cm


def position_lines(c):
    """Contact position error (contact samples). 'guess center' = always answering (0, 0), the
    score to beat. For centered-only test data the truth is (0, 0) everywhere."""
    if CFG["POS_WEIGHT"] <= 0 or "cx_pred" not in c:
        return []
    err = np.hypot(c.cx_pred - c.cx, c.cy_pred - c.cy)
    center = np.hypot(c.cx, c.cy)
    pp = c.groupby("press")[["cx", "cy", "cx_pred", "cy_pred"]].mean()
    perr = np.hypot(pp.cx_pred - pp.cx, pp.cy_pred - pp.cy)
    out = [f"position (where the indenter touches, mm from the skin center): mean error {err.mean():.2f} mm "
           f"(guess center: {center.mean():.2f} mm), per press (averaged) {perr.mean():.2f} mm; "
           f"x RMS {np.sqrt(((c.cx_pred - c.cx) ** 2).mean()):.2f}, y RMS {np.sqrt(((c.cy_pred - c.cy) ** 2).mean()):.2f}"]
    bins, names = [20, 60, 120, 180, 1e9], ["20-60 g", "60-120 g", "120-180 g", "180+ g"]
    by = pd.Series(err.values, index=c.index).groupby(pd.cut(c.force_g, bins, labels=names), observed=False).mean()
    out.append("position error by force: " + ", ".join(f"{k} {v:.2f} mm" for k, v in by.items() if v == v))
    by_lab = pd.Series(err.values, index=c.index).groupby(c.label).mean()
    out.append("position error by indenter: " + ", ".join(f"{k} {v:.2f} mm" for k, v in by_lab.items()))
    return out


def plots(res, cm, out, labels):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plots skipped:", e)
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm.values / cm.values.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Indenter (held-out samples)")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=120)

    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.scatter(res.force_g, res.force_pred, s=3, alpha=0.3)
    lim = [min(res.force_g.min(), res.force_pred.min()), max(res.force_g.max(), res.force_pred.max())]
    ax.plot(lim, lim, color="0.4", lw=1)
    ax.set_xlabel("load cell (g)")
    ax.set_ylabel("predicted from skin (g)")
    ax.set_title("Force (held-out samples)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "force.png", dpi=120)

    c = res[res.force_g >= CFG["CONTACT_MIN_G"]]
    if CFG["POS_WEIGHT"] > 0 and "cx_pred" in c:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.4))
        for ax, a in zip(axs, ("cx", "cy")):
            ax.scatter(c[a], c[a + "_pred"], s=3, alpha=0.2)
            ax.plot([-4, 4], [-4, 4], color="0.4", lw=1)
            ax.set_xlabel(f"true {a[1]} (mm from skin center)")
            ax.set_ylabel(f"predicted {a[1]} (mm)")
            ax.set_xlim(-4, 4)
            ax.set_ylim(-5, 5)
            ax.grid(alpha=0.3)
        fig.suptitle("Where the indenter touches the skin (held-out contact samples)")
        fig.tight_layout()
        fig.savefig(out / "position.png", dpi=120)


# ---------------------------------------------------------------- save / load
def save_model(bundle, path):
    torch.save({"state": bundle["model"].state_dict(), "mu": bundle["mu"], "sd": bundle["sd"],
                "labels": bundle["labels"], "cfg": CFG, "channels": CHANNELS,
                "pos_scale": CFG["POS_SCALE"], "cols": bundle["cols"]}, path)


def load_model(path):
    d = torch.load(path, weights_only=False)
    cols = d.get("cols", ["d" + c for c in d["channels"]])
    m = SkinNet(len(cols), len(d["labels"]), d["cfg"]["HIDDEN"])
    missing, _ = m.load_state_dict(d["state"], strict=False)  # models before Nov 27 have no position head
    if missing:
        print("note: this model has no position head; its position output is meaningless")
    return dict(model=m, mu=d["mu"], sd=d["sd"], labels=d["labels"], pos_scale=d.get("pos_scale", 3.0),
                cols=cols)


def contact_acc(res):
    c = res[res.force_g >= CFG["CONTACT_MIN_G"]]
    return (c.pred == c.label).mean()


def own_line(own, test):
    return (f"accuracy on its own training data: {own:.1%} (unseen: {test:.1%}; "
            f"gap {100 * (own - test):.0f} points = how much it memorizes)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="training session folders (default: all in data/collect)")
    ap.add_argument("--test", nargs="+", help="test on these sessions instead of cross validation")
    ap.add_argument("--epochs", type=int, default=CFG["EPOCHS"])
    ap.add_argument("--window", type=int, default=CFG["WINDOW"],
                    help="samples the model sees: this one and W-1 earlier ones of the same press")
    ap.add_argument("--stride", type=int, default=CFG["STRIDE"],
                    help="samples between the ones in the window (~45 samples/s)")
    ap.add_argument("--seed", type=int, default=CFG["SEED"], help="random start of the model")
    ap.add_argument("--hidden", type=int, default=CFG["HIDDEN"], help="neurons per hidden layer")
    ap.add_argument("--augment", action="store_true",
                    help="random gain and noise on the training data (memorizes less)")
    ap.add_argument("--mix-skins", action="store_true", help="allow training on several skins together")
    ap.add_argument("--pos-weight", type=float, default=CFG["POS_WEIGHT"],
                    help="weight of the contact position loss (0 = don't predict position)")
    ap.add_argument("--split", choices=["round", "spot"], default="round",
                    help="cross validation: leave out one round, or one spot per indenter (sheets that "
                         "repeat indenters, e.g. VARIETY 3: tests on spots the model never saw)")
    args = ap.parse_args()
    CFG["EPOCHS"] = args.epochs
    CFG["POS_WEIGHT"] = args.pos_weight
    CFG["WINDOW"], CFG["STRIDE"] = args.window, args.stride
    CFG["SEED"], CFG["HIDDEN"], CFG["AUGMENT"] = args.seed, args.hidden, args.augment

    sessions = [Path(s) for s in args.sessions] or find_sessions()
    df = load(sessions)
    skins = sorted(df.skin.unique())
    if len(skins) > 1 and not args.mix_skins:
        raise SystemExit(f"these sessions come from different skins {skins}: each skin is its own sensor. "
                         "Train on one skin, or add --mix-skins on purpose")
    labels = sorted(df.label.unique())
    print(f"{len(df)} samples, {df.press.nunique()} presses, {df.group.nunique()} rounds from "
          f"{len(sessions)} session(s): {', '.join(s.name for s in sessions)}")
    print("indenters:", ", ".join(labels))
    n_par = sum(p.numel() for p in SkinNet(len(input_cols()), len(labels), CFG["HIDDEN"]).parameters())
    print(f"model: {n_par} parameters; seed {CFG['SEED']}; augment {'on' if CFG['AUGMENT'] else 'off'}")

    out = ROOT / "models" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    report = [f"sessions: {[s.name for s in sessions]}", f"config: {CFG}"]
    try:  # what the skins are (notes/skins.json)
        reg = json.loads((ROOT / "notes" / "skins.json").read_text(encoding="utf-8"))
    except Exception:
        reg = {}
    for sk in skins:
        e = reg.get(sk)
        line = (f"skin {sk}: not in notes/skins.json" if e is None else
                f"skin {sk}: {e.get('tpu')} TPU, infill {e.get('infill_pct')} %, {e.get('polarity')}"
                + (f", copy of {e['copy_of']}" if e.get("copy_of") else ""))
        print(line)
        report.append(line)

    if args.test:
        test_df = load(args.test)
        if sorted(test_df.skin.unique()) != skins:
            print(f"note: training on skin {skins}, testing on skin {sorted(test_df.skin.unique())} "
                  "(a cross-skin test: expect it to be much worse)")
        bundle = train(df, labels)
        res = evaluate(bundle, test_df)
        own = contact_acc(evaluate(bundle, df))
        text, cm = summarize(res, labels, f"train {len(sessions)} session(s), test on {[Path(t).name for t in args.test]}")
        text += f"\nbaseline (nearest average pattern): {centroid_baseline(df, test_df, labels):.1%}"
        text += f"\n{own_line(own, contact_acc(res))}"
    else:
        parts, base, own = [], [], []
        col = "spot" if args.split == "spot" else "group"
        groups = sorted(df[col].unique())
        if args.split == "spot" and len(groups) < 2:
            raise SystemExit("--split spot needs a sheet that repeats indenters (e.g. VARIETY 3)")
        for g in groups:
            tr, te = df[df[col] != g], df[df[col] == g]
            b = train(tr, labels)
            parts.append(evaluate(b, te))
            own.append(contact_acc(evaluate(b, tr)))
            base.append(centroid_baseline(tr, te, labels))
            held = [int(v) for v in sorted(te["pos"].unique())] if args.split == "spot" else ""
            print(f"  fold {g} {'(test positions ' + str(held) + ')' if held else ''}: "
                  f"{contact_acc(parts[-1]):.0%} (on its own training data {own[-1]:.0%})")
        res = pd.concat(parts)
        what = ("leave-one-spot-out (each fold tests one copy of every indenter, at spots never trained on)"
                if args.split == "spot" else "leave-one-round-out cross validation")
        text, cm = summarize(res, labels, f"{what} ({len(groups)} folds)")
        text += f"\nbaseline (nearest average pattern), same folds: {np.mean(base):.1%}"
        text += f"\n{own_line(np.mean(own), contact_acc(res))}"
        bundle = train(df, labels)  # final model on everything

    print("\n" + text)
    report.append(text)
    (out / "report.txt").write_text("\n\n".join(report))
    res.to_csv(out / "predictions.csv", index=False)
    plots(res, cm, out, labels)
    save_model(bundle, out / "model.pt")
    print(f"\nsaved model and report to {out}")


if __name__ == "__main__":
    main()
