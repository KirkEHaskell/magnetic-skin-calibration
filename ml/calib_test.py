"""A model trained on one skin, used on another skin after a short calibration: how many
calibration presses does the new skin need, and which kind of calibration works best?

Source: the skin (sessions) the model is trained on. Target: a session of another skin (or the
same skin remounted, aged, ...) on the same sheet. From the target, K presses (spread evenly over
the indenters) are the calibration set; every other target press is the test set.

Methods, each scored on the same test presses:
  none      the source model as is (no calibration)
  gain      source model frozen; only 15 numbers are learned from the calibration presses, one
            gain per chip axis (the new skin's magnets may be a bit stronger, weaker, offset...)
  finetune  the source model trained a little more on the calibration presses
  gain+ft   gain first, then finetune
  scratch   a new model trained only on the calibration presses (what the source data is worth)

Run (from the project folder):
  python ml/calib_test.py data/collect/<source run> --target data/collect/<target run>
  python ml/calib_test.py SRC1 SRC2 --target TGT --k 6 12 24 48 --seeds 3
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trainSmallModelForQuick1IndenterSheet as T  # noqa: E402

CE, MSE = nn.CrossEntropyLoss(), nn.MSELoss()
GAIN_PENALTY = 0.01  # keeps the gains near 1 when there are only a few calibration presses


def loss_fn(model, x, y, f, contact, p):
    logits, fp, pp = model(x)
    loss = T.CFG["FORCE_WEIGHT"] * MSE(fp, f)
    if contact.any():
        loss = loss + CE(logits[contact], y[contact])
        if T.CFG["POS_WEIGHT"] > 0:
            loss = loss + T.CFG["POS_WEIGHT"] * MSE(pp[contact], p[contact])
    return loss


def tensors(bundle, df):
    return T.to_tensors(df, bundle["labels"], bundle["mu"], bundle["sd"])


def fit_gain(bundle, cal, steps=300):
    """One gain per input column (chip axis), model frozen. Returns the gains."""
    cols = bundle["cols"]
    xr = torch.tensor(cal[cols].values, dtype=torch.float32)
    mu = torch.tensor(bundle["mu"], dtype=torch.float32)
    sd = torch.tensor(bundle["sd"], dtype=torch.float32)
    _, y, f, contact, p = tensors(bundle, cal)
    lg = torch.zeros(len(cols), requires_grad=True)
    opt = torch.optim.Adam([lg], lr=0.05)
    model = bundle["model"]
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    for _ in range(steps):
        loss = loss_fn(model, (xr * lg.exp() - mu) / sd, y, f, contact, p) + GAIN_PENALTY * (lg ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p_ in model.parameters():
        p_.requires_grad_(True)
    return lg.detach().exp().numpy()


def scaled(df, cols, g):
    out = df.copy()
    out[cols] = df[cols].values * g
    return out


def finetune(bundle, cal, epochs=30, lr=3e-4):
    b = dict(bundle, model=copy.deepcopy(bundle["model"]))
    x, y, f, contact, p = tensors(b, cal)
    opt = torch.optim.Adam(b["model"].parameters(), lr=lr, weight_decay=T.CFG["WEIGHT_DECAY"])
    for _ in range(epochs):
        b["model"].train()
        for idx in torch.randperm(len(x)).split(T.CFG["BATCH"]):
            loss = loss_fn(b["model"], x[idx], y[idx], f[idx], contact[idx], p[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return b


def score(bundle, test):
    res = T.evaluate(bundle, test)
    c = res[res.force_g >= T.CFG["CONTACT_MIN_G"]]
    pp = c.groupby("press").agg({**{"p_" + l: "mean" for l in bundle["labels"]}, "label": "first"})
    per_press = (np.array(bundle["labels"])[pp[["p_" + l for l in bundle["labels"]]].values.argmax(1)]
                 == pp.label.values).mean()
    return dict(acc=(c.pred == c.label).mean(), press=per_press,
                force=(res.force_pred - res.force_g).abs().mean())


def pick_cal(df, k, rng):
    """k presses from the target, spread evenly over the indenters."""
    labels = sorted(df.label.unique())
    per = max(1, k // len(labels))
    presses = []
    for lab in labels:
        ids = sorted(df[df.label == lab].press.unique())
        presses += list(rng.choice(ids, size=min(per, len(ids)), replace=False))
    return set(presses)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="session folders the model is trained on")
    ap.add_argument("--target", required=True, help="session folder of the new skin")
    ap.add_argument("--k", nargs="+", type=int, default=[6, 12, 24, 48],
                    help="calibration presses to try (spread over the indenters)")
    ap.add_argument("--seeds", type=int, default=2, help="repeats with different calibration presses")
    ap.add_argument("--epochs", type=int, default=T.CFG["EPOCHS"], help="source model training epochs")
    args = ap.parse_args()
    T.CFG["EPOCHS"] = args.epochs

    src = T.load([Path(s) for s in args.sources])
    tgt = T.load([Path(args.target)])
    labels = sorted(src.label.unique())
    if sorted(tgt.label.unique()) != labels:
        raise SystemExit(f"source and target have different indenters: {labels} vs {sorted(tgt.label.unique())}")
    print(f"source: {src.press.nunique()} presses, skin {sorted(src.skin.unique())}; "
          f"target: {tgt.press.nunique()} presses, skin {sorted(tgt.skin.unique())}; "
          f"chance {1 / len(labels):.0%}")
    print("training the source model...", flush=True)
    base = T.train(src, labels)
    cols = base["cols"]

    methods = ["none", "gain", "finetune", "gain+ft", "scratch"]
    rows = []
    for k in args.k:
        acc = {m: [] for m in methods}
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            cal_ids = pick_cal(tgt, k, rng)
            cal, test = tgt[tgt.press.isin(cal_ids)], tgt[~tgt.press.isin(cal_ids)]
            torch.manual_seed(seed)
            g = fit_gain(base, cal)
            results = {
                "none": score(base, test),
                "gain": score(base, scaled(test, cols, g)),
                "finetune": score(finetune(base, cal), test),
                "gain+ft": score(finetune(base, scaled(cal, cols, g)), scaled(test, cols, g)),
                "scratch": score(T.train(cal, labels), test),
            }
            for m in methods:
                acc[m].append(results[m])
            print(f"  k={k} seed {seed}: " + ", ".join(f"{m} {results[m]['acc']:.0%}" for m in methods)
                  + "   (gains per chip " + " ".join(f"{v:.2f}" for v in g.reshape(-1, 3).mean(1)) + ")", flush=True)
        rows.append((k, len(cal_ids), {m: {key: np.mean([r[key] for r in acc[m]]) for key in acc[m][0]}
                                       for m in methods}))

    print(f"\nSUMMARY: indenter accuracy on the target's other presses (per press in brackets), "
          f"force error in g; mean of {args.seeds} picks of calibration presses")
    print(f"{'calibration':<14}" + "".join(f"{m:>17}" for m in methods))
    for k, n, r in rows:
        print(f"{str(n) + ' presses':<14}" + "".join(
            f"{r[m]['acc']:>6.0%} ({r[m]['press']:.0%}) {r[m]['force']:3.0f}g" for m in methods))
    print("\nnone = source model as is; gain = 15 gains fitted, model frozen; finetune = source model "
          "trained more on the calibration presses; scratch = new model from the calibration presses only")


if __name__ == "__main__":
    main()
