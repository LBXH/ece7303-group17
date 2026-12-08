#!/usr/bin/env python3
"""
Evaluate pip_traditional.PIPRecognizer on the Kaggle "Ishihara blind-test cards" dataset.

Filenames look like  "<digit>_<Font>theme_<1-4> type_<1-3>.png"; the ground-truth digit is
the leading character.  The full set is 1400 images (~4 s each on one CPU core), so by
default a stratified subset is drawn: `--per-cell` images for every (digit, theme, type)
cell, each from a different font where possible.

    python evaluate_kaggle.py data/ --per-cell 1 --seed 0 --out kaggle_dev
    python evaluate_kaggle.py data/ --per-cell 1 --seed 1 --exclude kaggle_dev/rows.csv --out kaggle_test
    python evaluate_kaggle.py data/ --all --out kaggle_full

Results are appended to <out>/rows.csv after every plate (safe to interrupt and resume) and
<out>/summary.md is rewritten at the end.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2

from benchmark_synthetic import raw_tesseract
from pip_traditional import NULL_LABEL, PIPRecognizer

PAT = re.compile(r"^(\d)_(.+)theme_(\d) type_(\d)\.png$")
FIELDS = ["file", "digit", "theme", "type", "pred", "ok", "score", "ocr_conf", "source",
          "base_pred", "base_ok", "runtime_s"]


def list_plates(folder: Path):
    out = []
    for f in sorted(folder.iterdir()):
        m = PAT.match(f.name)
        if m:
            out.append(dict(file=f.name, digit=m[1], font=m[2], theme=m[3], type=m[4]))
    return out


def sample(plates, per_cell: int, seed: int, exclude: set[str]):
    rng = random.Random(seed)
    cells = defaultdict(list)
    for p in plates:
        if p["file"] not in exclude:
            cells[(p["digit"], p["theme"], p["type"])].append(p)
    chosen = []
    for key in sorted(cells):
        items = cells[key][:]
        rng.shuffle(items)
        seen_fonts, picked = set(), []
        for p in items:                       # prefer distinct fonts within a cell
            if p["font"] not in seen_fonts:
                picked.append(p); seen_fonts.add(p["font"])
            if len(picked) == per_cell:
                break
        chosen += picked
    rng.shuffle(chosen)
    return chosen


def summarise(rows, out: Path):
    def acc(sel, key="ok"):
        r = [x for x in rows if sel(x)]
        return (sum(int(x[key]) for x in r) / len(r) if r else float("nan")), len(r)

    L = []
    a, n = acc(lambda r: True); b, _ = acc(lambda r: True, "base_ok")
    L.append(f"**Overall: {a:.1%}** (n = {n}) vs raw-Tesseract baseline {b:.1%}\n")
    nulls = sum(r["pred"] == NULL_LABEL for r in rows)
    L.append(f"Plates answered NULL (no digit accepted): {nulls} / {len(rows)}\n")
    L.append("| Digit | n | Accuracy |\n|---|---|---|")
    for d in "0123456789":
        a, n = acc(lambda r, d=d: r["digit"] == d); L.append(f"| {d} | {n} | {a:.1%} |")
    L.append("\n| Theme | n | Accuracy |\n|---|---|---|")
    for t in "1234":
        a, n = acc(lambda r, t=t: r["theme"] == t); L.append(f"| {t} | {n} | {a:.1%} |")
    L.append("\n| Type | n | Accuracy |\n|---|---|---|")
    for t in "123":
        a, n = acc(lambda r, t=t: r["type"] == t); L.append(f"| {t} | {n} | {a:.1%} |")
    L.append("\n| Theme x Type | n | Accuracy |\n|---|---|---|")
    for th in "1234":
        for ty in "123":
            a, n = acc(lambda r, th=th, ty=ty: r["theme"] == th and r["type"] == ty)
            if n:
                L.append(f"| {th} x {ty} | {n} | {a:.1%} |")
    rt = sorted(float(r["runtime_s"]) for r in rows)
    L.append(f"\nLatency per plate (CPU, 1 core): median {rt[len(rt)//2]:.2f} s, "
             f"p95 {rt[int(0.95*(len(rt)-1))]:.2f} s")
    wrong = defaultdict(int)
    for r in rows:
        if r["ok"] == "0":
            wrong[(r["digit"], r["pred"])] += 1
    top = sorted(wrong.items(), key=lambda kv: -kv[1])[:12]
    L.append("\nMost common errors (truth -> prediction): " + ", ".join(f"{k[0]}->{k[1]} x{v}" for k, v in top))
    (out / "summary.md").write_text("\n".join(L))
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="results/kaggle_rerun")
    ap.add_argument("--per-cell", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--exclude", help="rows.csv of an earlier run whose files must not be reused")
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    plates = list_plates(Path(a.folder))
    excl = set()
    if a.exclude:
        excl = {r["file"] for r in csv.DictReader(open(a.exclude))}
    chosen = plates if a.all else sample(plates, a.per_cell, a.seed, excl)

    rows_path = out / "rows.csv"
    done = {}
    if rows_path.exists():
        done = {r["file"]: r for r in csv.DictReader(open(rows_path))}
    new = not rows_path.exists()
    f = open(rows_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    rec = PIPRecognizer()
    print(f"{len(chosen)} plates selected, {len(done)} already done", flush=True)
    for i, p in enumerate(chosen):
        if p["file"] in done:
            continue
        img = cv2.imread(str(Path(a.folder) / p["file"]))
        t0 = time.perf_counter()
        try:
            r = rec.recognize(img)
            pred, score = r.text, r.confidence
            conf = r.best.ocr_conf if r.best else 0.0
            src = r.best.source if r.best else ""
        except ValueError:
            pred, score, conf, src = NULL_LABEL, 0.0, 0.0, "detect-failed"
        dt = time.perf_counter() - t0
        base = "" if a.no_baseline else raw_tesseract(img)
        row = dict(file=p["file"], digit=p["digit"], theme=p["theme"], type=p["type"], pred=pred,
                   ok=int(pred == p["digit"]), score=round(score, 3), ocr_conf=round(conf, 1),
                   source=src, base_pred=base, base_ok=int(base == p["digit"]) if base else 0,
                   runtime_s=round(dt, 2))
        w.writerow(row); f.flush(); done[p["file"]] = row
        print(f"[{len(done)}/{len(chosen)}] {p['file'][:42]:42s} truth={p['digit']} pred={pred:4s} "
              f"{'OK ' if row['ok'] else 'ERR'} {dt:.1f}s", flush=True)
    f.close()
    summarise([done[p["file"]] for p in chosen if p["file"] in done], out)


if __name__ == "__main__":
    main()
