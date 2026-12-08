#!/usr/bin/env python3
"""
Linear-probe sanity check of the cached CS-AttnNet input features (no PyTorch needed).

For each input representation (raw RGB, Stream A, Stream B, A+B) the 224 x 224 maps are average-pooled to
16 x 16 and a multinomial logistic regression is cross-validated with StratifiedGroupKFold (groups = font, so
no font appears in both train and test).  Labels: digits 0-9 plus NULL (synthetic Null plates) = 11 classes.  Null plates are re-rendered, so
the cache also holds 'redrawn-real' control plates (re-rendered, glyph intact, true digit label):
'Null FA' = Null plates predicted as a digit; 'redrawn->NULL' = control plates wrongly predicted NULL.
A classifier that detects 're-rendered' instead of 'no glyph' scores low FA *and* high redrawn->NULL.

    python probe_features.py --cache cache/ --size 224

This is NOT a CS-AttnNet result - it only measures how much digit information survives in each
representation under the simplest possible classifier.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


def pool(x, g=16):
    n, c, s, _ = x.shape
    k = s // g
    return x[:, :, :g * k, :g * k].reshape(n, c, g, k, g, k).mean((3, 5)).reshape(n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, S = Path(a.cache), a.size
    meta = list(csv.DictReader(open(d / f"meta_{S}.csv")))
    y = np.array([m["label"] for m in meta])
    groups = np.array([m["font"] for m in meta])
    strat = np.array([m["label"] + m["type"] for m in meta])
    redrawn_real = np.array([m.get("redrawn", "0") == "1" and m["label"] != "NULL" for m in meta])

    feats = {}
    for name, fn in [("raw RGB", f"rgb_{S}.npy"), ("Stream A (chromatic)", f"A_{S}.npy"), ("Stream B (spatial)", f"B_{S}.npy")]:
        arr = np.load(d / fn, mmap_mode="r")
        out = []
        for i in range(0, len(arr), 200):
            blk = np.asarray(arr[i:i + 200], dtype=np.float32)
            if fn.startswith("rgb"):
                blk /= 255.0
            out.append(pool(blk))
        feats[name] = np.concatenate(out)
    feats["Stream A + B"] = np.concatenate([feats["Stream A (chromatic)"], feats["Stream B (spatial)"]], 1)

    cv = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    splits = list(cv.split(np.zeros(len(y)), strat, groups))
    print(f"{len(y)} samples ({(y == 'NULL').sum()} Null), {len(set(groups))} fonts, {a.folds}-fold grouped CV; chance = 1/11 = 9.1%\n")
    print(f"{'input':24s} {'accuracy':>10s} {'macro-F1':>10s} {'Null FA':>9s} {'redrawn->NULL':>14s}   (mean over folds)")
    for name, X in feats.items():
        accs, f1s, fas, fns = [], [], [], []
        for tr, te in splits:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.05, max_iter=300).fit(sc.transform(X[tr]), y[tr])
            p = clf.predict(sc.transform(X[te]))
            accs.append(accuracy_score(y[te], p))
            f1s.append(f1_score(y[te], p, average="macro"))
            nm = y[te] == "NULL"
            fas.append(np.mean(p[nm] != "NULL") if nm.any() else np.nan)
            rr = redrawn_real[te]
            fns.append(np.mean(p[rr] == "NULL") if rr.any() else np.nan)
        print(f"{name:24s} {np.mean(accs):10.1%} {np.mean(f1s):10.3f} {np.nanmean(fas):9.1%} {np.nanmean(fns):14.1%}")


if __name__ == "__main__":
    main()
