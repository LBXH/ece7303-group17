#!/usr/bin/env python3
"""
Synthetic Ishihara-style plate generator + benchmark for pip_traditional.PIPRecognizer.

The three datasets named in the proposal (BCGSC Ishihara, Kaggle Ishihara cards,
MM-Hallu ColorBlindnessEval) need network access, so this script builds plates with
the same construction principle - a packed lattice of discs of varying size whose
glyph/background colours are *isoluminant* (same L* distribution) and differ only in
(a*, b*) - and evaluates:

  * clean plates      : single digits 0-9, two-digit numbers
  * null plates       : no hidden glyph (the "Null / Invisible" class)
  * robustness        : illuminant shift, sensor noise, JPEG, 50 % downsampling
  * baseline          : plain Tesseract on the raw plate (the proposal's claim that
                        off-the-shelf OCR fails on isoluminant plates)

    python benchmark_synthetic.py --out results/synthetic_rerun   # full run (several minutes)
    python benchmark_synthetic.py --quick --out results/synthetic_rerun   # smaller run
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from skimage.color import lab2rgb

from pip_traditional import NULL_LABEL, PIPRecognizer

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
]

# (a*, b*) palette families; both classes share the same L* distribution (isoluminance).
FG_PALETTES = [
    [(25, 40), (18, 45), (30, 32)],     # orange / salmon  (classic protan-deutan plate)
    [(30, 15), (22, 22), (38, 10)],     # pink / red
    [(-28, 30), (-22, 38), (-34, 24)],  # green
]
BG_PALETTES = [
    [(-8, 22), (-3, 12), (-10, 30), (-5, 5)],   # olive / grey-green
    [(-4, 8), (2, 2), (-8, 14), (0, -4)],       # neutral greys
    [(6, 28), (12, 20), (2, 34)],               # khaki / tan
]


# --------------------------------------------------------------------------------------
def _font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def glyph_mask(text: str, size: int) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    fs = int(size * (0.62 if len(text) == 1 else 0.50))
    f = _font(fs)
    box = d.textbbox((0, 0), text, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    d.text(((size - w) / 2 - box[0], (size - h) / 2 - box[1]), text, fill=255, font=f)
    return np.asarray(img) > 127


def pack_discs(size: int, rng: np.random.Generator, radii=((7, 10), (5, 7), (3, 5)), tries=(9000, 14000, 14000)):
    """Random sequential packing of non-overlapping discs inside the plate circle."""
    R = size / 2 - 6
    c = size / 2
    cell = 24
    grid: dict[tuple[int, int], list[int]] = {}
    xs, ys, rs = [], [], []
    for (rlo, rhi), n_try in zip(radii, tries):
        for _ in range(n_try):
            r = rng.uniform(rlo, rhi)
            ang, rad = rng.uniform(0, 2 * np.pi), R * np.sqrt(rng.uniform())
            x, y = c + rad * np.cos(ang), c + rad * np.sin(ang)
            if np.hypot(x - c, y - c) + r > R:
                continue
            gx, gy = int(x // cell), int(y // cell)
            ok = True
            for ix in (gx - 1, gx, gx + 1):
                for iy in (gy - 1, gy, gy + 1):
                    for j in grid.get((ix, iy), ()):
                        if np.hypot(x - xs[j], y - ys[j]) < r + rs[j] + 1.2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                grid.setdefault((gx, gy), []).append(len(xs))
                xs.append(x); ys.append(y); rs.append(r)
    return np.array(xs), np.array(ys), np.array(rs)


def make_plate(text: str | None, seed: int, size: int = 480, distractor_frac: float = 0.04,
               fg_idx: int | None = None, bg_idx: int | None = None, return_truth: bool = False):
    """Return a BGR plate.  text=None -> null plate (no hidden glyph).
    With return_truth=True also returns (xs, ys, is_fg) for hypothesis-quality diagnostics."""
    rng = np.random.default_rng(seed)
    xs, ys, rs = pack_discs(size, rng)
    fg_pal = FG_PALETTES[rng.integers(len(FG_PALETTES)) if fg_idx is None else fg_idx]
    bg_pal = BG_PALETTES[rng.integers(len(BG_PALETTES)) if bg_idx is None else bg_idx]

    if text is None:                                   # null plate: random, spatially unstructured split
        is_fg = rng.random(len(xs)) < 0.35
        fg_pal = bg_pal
    else:
        m = glyph_mask(text, size)
        is_fg = m[np.clip(ys.astype(int), 0, size - 1), np.clip(xs.astype(int), 0, size - 1)]
    flip = rng.random(len(xs)) < distractor_frac      # a few wrongly coloured discs (as in real plates)
    is_fg = np.where(flip, ~is_fg, is_fg)

    L = rng.normal(72, 6, len(xs)).clip(45, 92)       # SAME L* distribution for both classes
    ab = np.zeros((len(xs), 2))
    for i, f in enumerate(is_fg):
        pal = fg_pal if f else bg_pal
        ab[i] = np.array(pal[rng.integers(len(pal))]) + rng.normal(0, 2.2, 2)
    lab = np.stack([L, ab[:, 0], ab[:, 1]], 1).reshape(-1, 1, 3)
    rgb = (lab2rgb(lab).reshape(-1, 3) * 255).clip(0, 255)

    ss = 3                                             # supersample for anti-aliased edges
    canvas = np.full((size * ss, size * ss, 3), 255, np.uint8)
    for x, y, r, col in zip(xs, ys, rs, rgb):
        cv2.circle(canvas, (int(x * ss), int(y * ss)), int(r * ss),
                   tuple(int(v) for v in col[::-1]), -1, cv2.LINE_AA)
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return (img, xs, ys, is_fg) if return_truth else img


# --------------------------------------------------------------------------------------
# Perturbations (robustness)
# --------------------------------------------------------------------------------------
def perturb(img: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "clean":
        return img
    if kind == "illuminant":          # warm illuminant shift (von-Kries-like channel gains)
        gains = np.array([0.80, 0.95, 1.12])      # B, G, R
        return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if kind == "noise":
        n = rng.normal(0, 8, img.shape)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "downsample":
        h, w = img.shape[:2]
        return cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    raise ValueError(kind)


def raw_tesseract(img: np.ndarray) -> str:
    """Baseline: off-the-shelf Tesseract on the raw plate (grey + Otsu), digits only."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out = ""
    for psm in (7, 8, 6):
        t = pytesseract.image_to_string(b, config=f"--psm {psm} -c tessedit_char_whitelist=0123456789").strip()
        if t:
            out = t
            break
    return out or NULL_LABEL


# --------------------------------------------------------------------------------------
def run(out: Path, quick: bool):
    out.mkdir(parents=True, exist_ok=True)
    rec = PIPRecognizer()
    rows = []

    def evaluate(img, truth, split, cond, name):
        t0 = time.perf_counter()
        try:
            pred = rec.recognize(img).text
        except ValueError:
            pred = NULL_LABEL
        dt = time.perf_counter() - t0
        base = raw_tesseract(img) if cond == "clean" else ""
        rows.append(dict(name=name, split=split, cond=cond, truth=truth, pred=pred, ok=int(pred == truth),
                         base_pred=base, base_ok=int(base == truth) if cond == "clean" else "",
                         runtime_s=round(dt, 2)))
        print(f"{split:8s} {cond:10s} truth={truth:5s} pred={pred:5s} {'OK ' if pred == truth else 'ERR'} {dt:.1f}s", flush=True)

    seeds_digit = 2 if quick else 4
    n_two, n_null = (6, 4) if quick else (20, 10)

    # clean single digits
    plates = []
    for d in range(10):
        for s in range(seeds_digit):
            plates.append((str(d), "digit", 1000 + 31 * d + s))
    rng = np.random.default_rng(7)
    for i in range(n_two):
        plates.append((str(rng.integers(10, 100)), "2-digit", 5000 + i))
    for i in range(n_null):
        plates.append((NULL_LABEL, "null", 9000 + i))

    for truth, split, seed in plates:
        img = make_plate(None if truth == NULL_LABEL else truth, seed)
        cv2.imwrite(str(out / f"{split}_{truth}_{seed}.png"), img)
        evaluate(img, truth, split, "clean", f"{split}_{truth}_{seed}")

    # robustness: digits 0-9, one seed each, four perturbations
    for d in range(10):
        base = make_plate(str(d), 1000 + 31 * d)
        for cond in ("illuminant", "noise", "jpeg", "downsample"):
            evaluate(perturb(base, cond, seed=d), str(d), "digit", cond, f"robust_{cond}_{d}")

    with open(out / "benchmark_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    summarise(rows, out)


def summarise(rows, out: Path):
    def acc(sel, key="ok"):
        sel = [r for r in rows if sel(r) and r[key] != ""]
        return (sum(int(r[key]) for r in sel) / len(sel) if sel else float("nan"), len(sel))

    lines = []
    lines.append("| Subset | n | Traditional pipeline | Raw Tesseract baseline |")
    lines.append("|---|---|---|---|")
    for label, f in [("single digits (clean)", lambda r: r["split"] == "digit" and r["cond"] == "clean"),
                     ("two-digit numbers (clean)", lambda r: r["split"] == "2-digit" and r["cond"] == "clean"),
                     ("null plates (clean)", lambda r: r["split"] == "null" and r["cond"] == "clean")]:
        a, n = acc(f); b, _ = acc(f, "base_ok")
        lines.append(f"| {label} | {n} | {a:.1%} | {b:.1%} |")
    a, n = acc(lambda r: r["cond"] == "clean"); b, _ = acc(lambda r: r["cond"] == "clean", "base_ok")
    lines.append(f"| **all clean** | {n} | **{a:.1%}** | **{b:.1%}** |")
    lines.append("")
    lines.append("| Robustness (digits 0-9) | n | Accuracy | dAcc vs clean |")
    lines.append("|---|---|---|---|")
    # clean reference = the SAME 10 plates (seed 1000+31*d) that the perturbations are applied to
    same = lambda r: r["split"] == "digit" and r["cond"] == "clean" and r["name"].endswith(f"_{1000 + 31 * int(r['truth'])}")
    clean_d, n_c = acc(same)
    lines.append(f"| clean (same plates) | {n_c} | {clean_d:.1%} | - |")
    for cond in ("illuminant", "noise", "jpeg", "downsample"):
        a, n = acc(lambda r, c=cond: r["cond"] == c)
        lines.append(f"| {cond} | {n} | {a:.1%} | {a - clean_d:+.1%} |")
    rt = np.array([r["runtime_s"] for r in rows])
    lines.append("")
    lines.append(f"Latency per plate (CPU, 1 core): median {np.median(rt):.2f} s, p95 {np.percentile(rt, 95):.2f} s")
    txt = "\n".join(lines)
    (out / "summary.md").write_text(txt)
    print("\n" + txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic_rerun")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(Path(a.out), a.quick)
