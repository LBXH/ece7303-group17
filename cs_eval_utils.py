"""
Framework-free utilities for the CS-AttnNet experiments (no PyTorch): label space, cross-validation folds,
metrics and result summaries.  Kept separate so they can be unit-tested anywhere.
"""
from __future__ import annotations

import csv
import string
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = list("0123456789") + list(string.ascii_uppercase) + ["NULL"]      # 37-way label space
NULL_INDEX = len(CLASSES) - 1
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_meta(cache: Path, size: int = 224):
    """Rows of meta_<S>.csv plus integer arrays: y (class index), t (plate type 0..), group (font)."""
    rows = list(csv.DictReader(open(Path(cache) / f"meta_{size}.csv")))
    y = np.array([CLASS_TO_IDX[r["label"]] for r in rows])
    t = np.array([int(r["type"]) - 1 for r in rows])
    fonts = sorted({r["font"] for r in rows})
    group = np.array([fonts.index(r["font"]) for r in rows])
    return rows, y, t, group


def make_folds(y, t, group, k: int = 5, seed: int = 0):
    """Stratified (class x plate type), GROUPED (font) k-fold.  Plates of the same font - hence of the same
    glyph shapes, in every colour theme, plus their Null / redrawn variants - never straddle train and test,
    which is the proposal's 'split by plate category to avoid leakage between visually similar plates'."""
    strat = y * 10 + t
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(y)), strat, group))
    for tr, te in folds:                                   # leakage guard
        assert not (set(group[tr]) & set(group[te])), "font leaked across train/test"
    return folds


def compute_metrics(y_true, y_pred) -> dict:
    """Top-1 accuracy, macro-F1, and the Null-class error rates.

    null_fa   : fraction of true-Null plates for which a character was predicted ('false alarm');
    null_miss : fraction of real plates predicted Null ('false Null')."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_null = y_true == NULL_INDEX
    out = dict(acc=float((y_true == y_pred).mean()),
               macro_f1=float(f1_score(y_true, y_pred, labels=sorted(set(y_true.tolist())), average="macro",
                                       zero_division=0)))
    out["null_fa"] = float((y_pred[is_null] != NULL_INDEX).mean()) if is_null.any() else float("nan")
    out["null_miss"] = float((y_pred[~is_null] == NULL_INDEX).mean()) if (~is_null).any() else float("nan")
    return out


def summarise(rows: list[dict], path: Path | None = None) -> str:
    """Markdown table: per model, mean +- std over folds of every numeric column."""
    models = list(dict.fromkeys(r["model"] for r in rows))
    skip = {"model", "fold"}
    cols = [c for c in rows[0] if c not in skip]
    hdr = "| model | folds | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols)
    lines = [hdr]
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        cells = []
        for c in cols:
            v = np.array([float(r[c]) for r in rs if r[c] not in ("", None)], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                cells.append("-")
            elif c in ("params", "n_train"):
                cells.append(f"{int(v[0]):,}")
            elif c.startswith(("acc", "dacc", "macro", "null")):
                cells.append(f"{100 * v.mean():.1f} ± {100 * v.std():.1f}")
            else:
                cells.append(f"{v.mean():.1f} ± {v.std():.1f}")
        lines.append(f"| {m} | {len(rs)} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    if path:
        Path(path).write_text(txt)
    return txt
