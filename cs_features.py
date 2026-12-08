#!/usr/bin/env python3
"""
Input features for the Dual-Stream Chromatic-Spatial Attention Network (CS-AttnNet),
Section 2.2 of the Group 17 proposal.  NumPy / OpenCV / scikit-image only (no PyTorch).

Per plate this produces three aligned S x S tensors:

  rgb : (3, S, S) uint8      colour-normalised, white-balanced RGB  -> baselines (ResNet-50, ViT-B/16)
  A   : (3, S, S) float16    Stream A, "chromatic opponency":
                               ch0  d a*   robust-normalised a* residual   (red-green)
                               ch1  d b*   robust-normalised b* residual   (blue-yellow)
                               ch2  d H    hue-angle residual (wrapped, in [-1, 1])
                             Residuals are taken w.r.t. the plate's own median chroma / circular-mean
                             hue, so absolute palette (protan/deutan/tritan simulation, theme) is removed.
                             L* is deliberately NOT used: on isoluminant plates it is only a distractor.
  B   : (6, S, S) float16    Stream B, "spatial topology":
                               ch0-2  multi-scale edge-density maps (scales 7, 15, 31 px at S = 224)
                               ch3    circular-Hough disc-centre density
                               ch4    circular-Hough local mean radius
                               ch5    circular-Hough local radius std (dot-size variation)

CLI
---
    python cs_features.py build  <kaggle data dir> --out cache/ [--size 224] [--nulls 150] [--limit N]
    python cs_features.py figure <plate.png> --out feats.png      # visual check of every channel
    python cs_features.py selftest <kaggle data dir>              # Hough precision/recall + timing
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.color import rgb2lab

BG_TOL = 18.0
EDGE_SCALES = (7, 15, 31)          # box-filter sizes in pixels at S = 224 (scaled for other S)
FILENAME_RE = re.compile(r"^(\d)_(.+)theme_(\d) type_(\d)\.png$")


# ----------------------------------------------------------------------------------------
# Pre-processing: white balance + plate mask
# ----------------------------------------------------------------------------------------
def estimate_background(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    p = max(3, min(h, w) // 40)
    patches = [bgr[:p, :p], bgr[:p, -p:], bgr[-p:, :p], bgr[-p:, -p:]]
    return np.median(np.concatenate([q.reshape(-1, 3) for q in patches]), axis=0)


def white_balance(bgr: np.ndarray) -> np.ndarray:
    """von-Kries scaling so that the (paper-white) background maps to pure white.  Removes
    illuminant casts and global brightness changes before any feature is computed."""
    bg = np.maximum(estimate_background(bgr).astype(np.float32), 1.0)
    out = bgr.astype(np.float32) * (255.0 / bg)
    return np.clip(out, 0, 255).astype(np.uint8)


def plate_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of the plate disc (gaps between dots included)."""
    d = np.linalg.norm(bgr.astype(np.float32) - estimate_background(bgr).astype(np.float32), axis=2)
    m = (d > BG_TOL).astype(np.uint8)
    k = max(5, (min(bgr.shape[:2]) // 40) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    # fill interior holes
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    m = m | (1 - ff)
    return m.astype(bool)


# ----------------------------------------------------------------------------------------
# Stream A: chromatic opponency residuals
# ----------------------------------------------------------------------------------------
def chroma_residual_channels(rgb: np.ndarray, mask: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """(d a*, d b*, d H) of a plate, each in [-1, 1]; zero outside the plate mask."""
    lab = rgb2lab(rgb.astype(np.float32) / 255.0).astype(np.float32)
    a, b = lab[..., 1], lab[..., 2]
    am, bm = a[mask], b[mask]
    a0, b0 = np.median(am), np.median(bm)
    sa = 1.4826 * np.median(np.abs(am - a0)) + 1e-3          # robust scale (MAD)
    sb = 1.4826 * np.median(np.abs(bm - b0)) + 1e-3
    da = np.clip((a - a0) / sa, -clip, clip) / clip
    db = np.clip((b - b0) / sb, -clip, clip) / clip

    chroma = np.hypot(a, b)
    hue = np.arctan2(b, a)
    w = chroma[mask]
    h0 = np.arctan2((w * np.sin(hue[mask])).sum(), (w * np.cos(hue[mask])).sum())   # circular mean
    dh = np.angle(np.exp(1j * (hue - h0))) / np.pi                                   # wrapped, [-1, 1]
    dh *= np.clip(chroma / 10.0, 0.0, 1.0)         # hue of near-grey pixels is meaningless -> damp
    out = np.stack([da, db, dh]).astype(np.float32)
    out[:, ~mask] = 0.0
    return out


# ----------------------------------------------------------------------------------------
# Stream B: edge density + circular Hough features
# ----------------------------------------------------------------------------------------
def edge_density_maps(rgb: np.ndarray, mask: np.ndarray, scales=EDGE_SCALES) -> np.ndarray:
    """Multi-scale edge density.  Canny is run per CIELAB channel (L*, a*, b*) and OR-ed, so
    dot boundaries are found from chromatic as well as lightness contrast."""
    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    edges = np.zeros(mask.shape, np.uint8)
    for c, (lo, hi) in enumerate([(0, 100), (-60, 60), (-60, 60)]):
        ch8 = np.clip((lab[..., c] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        edges |= cv2.Canny(cv2.GaussianBlur(ch8, (3, 3), 0), 20, 60)
    e = (edges > 0).astype(np.float32)
    S = mask.shape[0]
    out = []
    for s in scales:
        k = max(3, int(round(s * S / 224.0)) | 1)
        d = cv2.boxFilter(e, -1, (k, k), normalize=True)
        d = d / (np.percentile(d[mask], 99) + 1e-6)
        out.append(np.clip(d, 0, 1) * mask)
    return np.stack(out).astype(np.float32)


def hough_circles(bgr: np.ndarray, param2: float = 11.0) -> np.ndarray:
    """Circular Hough transform on the (blurred) grey plate.  Returns (n, 3) = x, y, r in the
    pixel units of `bgr`.  Dots are small (r ~ 2-10 px at 531 px), so radii are restricted and
    the minimum centre distance is set to ~ the smallest dot diameter."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    scale = 531.0 / max(bgr.shape[:2])                       # parameters tuned for ~ 531 px plates
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=max(3.0, 5.0 / scale),
                         param1=60, param2=param2,
                         minRadius=max(1, int(round(2 / scale))), maxRadius=int(round(14 / scale)))
    return np.zeros((0, 3), np.float32) if c is None else c[0].astype(np.float32)


def hough_feature_maps(circles: np.ndarray, src_size: int, S: int, mask: np.ndarray) -> np.ndarray:
    """Rasterise Hough circles into three dense maps on the S x S grid:
         density (circles per area), local mean radius, local radius std.
    Using smoothed density maps (instead of raw detections) makes the representation tolerant to
    the Hough transform's missed / duplicate circles."""
    f = S / float(src_size)
    C = np.zeros((S, S), np.float32)
    R1, R2 = np.zeros_like(C), np.zeros_like(C)
    if len(circles):
        x = np.clip((circles[:, 0] * f).astype(int), 0, S - 1)
        y = np.clip((circles[:, 1] * f).astype(int), 0, S - 1)
        r = circles[:, 2] * f
        np.add.at(C, (y, x), 1.0)
        np.add.at(R1, (y, x), r)
        np.add.at(R2, (y, x), r * r)
    sig_d, sig_r = 3.0 * S / 224.0, 6.0 * S / 224.0
    dens = cv2.GaussianBlur(C, (0, 0), sig_d)
    dens = np.clip(dens / (np.percentile(dens[mask], 99) + 1e-6), 0, 1)
    c = cv2.GaussianBlur(C, (0, 0), sig_r) + 1e-6
    mean_r = cv2.GaussianBlur(R1, (0, 0), sig_r) / c
    var_r = np.maximum(cv2.GaussianBlur(R2, (0, 0), sig_r) / c - mean_r ** 2, 0)
    mean_r = np.clip(mean_r / (8.0 * S / 224.0), 0, 2) / 2       # ~[0, 1]
    std_r = np.clip(np.sqrt(var_r) / (4.0 * S / 224.0), 0, 2) / 2
    out = np.stack([dens, mean_r, std_r]) * mask
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------
# Full extraction for one plate
# ----------------------------------------------------------------------------------------
def extract_features(bgr: np.ndarray, S: int = 224) -> dict:
    """bgr (any size, square-ish) -> dict(rgb uint8 (3,S,S), A float32 (3,S,S), B float32 (6,S,S))."""
    wb = white_balance(bgr)
    circles = hough_circles(wb)                                     # Hough on the full-res plate
    h, w = wb.shape[:2]
    if h != w:                                                      # centre-pad to a square
        side = max(h, w)
        pad = np.full((side, side, 3), 255, np.uint8)
        pad[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = wb
        circles[:, 0] += (side - w) / 2
        circles[:, 1] += (side - h) / 2
        wb, h, w = pad, side, side
    small = cv2.resize(wb, (S, S), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    mask = plate_mask(small)
    A = chroma_residual_channels(rgb, mask)
    B = np.concatenate([edge_density_maps(rgb, mask),
                        hough_feature_maps(circles, h, S, mask)], axis=0)
    return dict(rgb=np.ascontiguousarray(rgb.transpose(2, 0, 1)), A=A, B=B, n_circles=len(circles))


# ----------------------------------------------------------------------------------------
# Perturbations (robustness score) and Null-plate synthesis
# ----------------------------------------------------------------------------------------
def perturb_image(bgr: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    """Synthetic illuminant shift / sensor noise / JPEG / resolution loss (applied BEFORE features)."""
    rng = np.random.default_rng(seed)
    if kind == "clean":
        return bgr
    if kind == "illuminant":
        gains = np.array([0.80, 0.95, 1.12])                       # warm cast (B, G, R gains)
        return np.clip(bgr.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if kind == "noise":
        return np.clip(bgr.astype(np.float32) + rng.normal(0, 8, bgr.shape), 0, 255).astype(np.uint8)
    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 30])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "downsample":
        h, w = bgr.shape[:2]
        return cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    raise ValueError(kind)


def make_null_plate(bgr: np.ndarray, seed: int = 0, permute: bool = True) -> np.ndarray:
    """A plate with NO hidden character, built from a real one: detect all dots, randomly permute
    their colours, redraw.  Dot geometry, palette and colour statistics are unchanged; only the
    spatial arrangement that encodes the glyph is destroyed (the 'Null / Invisible' class).

    permute=False redraws the plate with its colours in place (glyph preserved).  This is the
    *rendering control*: Null plates are re-rendered, real plates are not, so a network could learn
    "re-rendered => Null" instead of "no glyph => Null".  Redrawn-but-unpermuted real plates put the
    same rendering artefacts into the non-Null class and remove that shortcut."""
    from pip_traditional import detect_discs            # reuse the distance-transform dot detector
    d = detect_discs(bgr)
    rng = np.random.default_rng(seed)
    cols = d.rgb[rng.permutation(len(d))] if permute else d.rgb
    ss = 2
    h, w = bgr.shape[:2]
    bg = tuple(int(v) for v in estimate_background(bgr))
    canvas = np.full((h * ss, w * ss, 3), bg, np.uint8)
    for (x, y), r, c in zip(d.xy, d.r, cols):
        cv2.circle(canvas, (int(round(x * ss)), int(round(y * ss))), max(1, int(round(r * ss))),
                   (int(c[2]), int(c[1]), int(c[0])), -1, cv2.LINE_AA)
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------------------
# Cache builder
# ----------------------------------------------------------------------------------------
def build_cache(data_dir: Path, out: Path, S: int = 224, n_nulls: int = 150, limit: int | None = None, seed: int = 0):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in data_dir.iterdir() if FILENAME_RE.match(f.name))
    if limit:
        rng = np.random.default_rng(seed)
        files = [files[i] for i in sorted(rng.choice(len(files), min(limit, len(files)), replace=False))]
    rng = np.random.default_rng(seed)
    null_src = set(rng.choice(len(files), min(n_nulls, len(files)), replace=False).tolist()) if n_nulls else set()
    N = len(files) + 2 * len(null_src)        # each selected source -> one Null + one redrawn-real control
    rgb_m = np.lib.format.open_memmap(out / f"rgb_{S}.npy", "w+", np.uint8, (N, 3, S, S))
    A_m = np.lib.format.open_memmap(out / f"A_{S}.npy", "w+", np.float16, (N, 3, S, S))
    B_m = np.lib.format.open_memmap(out / f"B_{S}.npy", "w+", np.float16, (N, 6, S, S))
    meta = []
    t0 = time.time()

    def put(i, img, **kw):
        ft = extract_features(img, S)
        rgb_m[i], A_m[i], B_m[i] = ft["rgb"], ft["A"].astype(np.float16), ft["B"].astype(np.float16)
        meta.append(dict(idx=i, n_circles=ft["n_circles"], **kw))

    i = 0
    for k, f in enumerate(files):
        m = FILENAME_RE.match(f.name)
        img = cv2.imread(str(f))
        base = dict(file=f.name, label=m[1], font=m[2], theme=m[3], type=m[4], is_null=0, redrawn=0)
        put(i, img, **base); i += 1
        if k in null_src:
            put(i, make_null_plate(img, seed=k), **{**base, "file": f"NULL<{f.name}>", "label": "NULL", "is_null": 1, "redrawn": 1}); i += 1
            put(i, make_null_plate(img, seed=k, permute=False), **{**base, "file": f"REDRAWN<{f.name}>", "redrawn": 1}); i += 1
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(files)} plates, {time.time() - t0:.0f}s", flush=True)
    for m_ in (rgb_m, A_m, B_m):
        m_.flush()
    with open(out / f"meta_{S}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(meta[0]))
        w.writeheader(); w.writerows(meta)
    print(f"wrote {N} samples ({len(null_src)} synthetic Null + {len(null_src)} redrawn-real control plates) to {out}  [{time.time() - t0:.0f}s]")


# ----------------------------------------------------------------------------------------
# Visual check + self test
# ----------------------------------------------------------------------------------------
def save_feature_figure(bgr: np.ndarray, path: str, S: int = 224):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ft = extract_features(bgr, S)
    names = ["input (white-balanced)", "Stream A: d a*", "Stream A: d b*", "Stream A: d H",
             "Stream B: edge density s=7", "Stream B: edge density s=31",
             "Stream B: Hough density", "Stream B: Hough mean radius", "Stream B: Hough radius std"]
    imgs = [ft["rgb"].transpose(1, 2, 0), ft["A"][0], ft["A"][1], ft["A"][2],
            ft["B"][0], ft["B"][2], ft["B"][3], ft["B"][4], ft["B"][5]]
    fig, ax = plt.subplots(3, 3, figsize=(10, 10.4))
    for a, im, n in zip(ax.ravel(), imgs, names):
        if im.ndim == 3:
            a.imshow(im)
        else:
            sym = n.startswith("Stream A")
            a.imshow(im, cmap="RdBu_r" if sym else "viridis", vmin=-1 if sym else 0, vmax=1)
        a.set_title(n, fontsize=9); a.axis("off")
    plt.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def selftest(data_dir: Path, n: int = 12):
    from scipy.spatial import cKDTree
    from pip_traditional import detect_discs
    files = sorted(f for f in data_dir.iterdir() if FILENAME_RE.match(f.name))[::max(1, 1400 // n)][:n]
    P, R, T = [], [], []
    for f in files:
        img = cv2.imread(str(f))
        ref = detect_discs(img)
        t = time.time(); ft = extract_features(img, 224); T.append(time.time() - t)
        c = hough_circles(white_balance(img))
        d, i = cKDTree(ref.xy).query(c[:, :2])
        P.append(np.mean((d < 0.6 * ref.r[i]) & (np.abs(c[:, 2] - ref.r[i]) < 0.4 * ref.r[i])))
        R.append(np.mean(cKDTree(c[:, :2]).query(ref.xy)[0] < 0.6 * ref.r))
        assert ft["A"].shape == (3, 224, 224) and ft["B"].shape == (6, 224, 224)
        assert np.isfinite(ft["A"]).all() and np.isfinite(ft["B"]).all()
        assert np.abs(ft["A"]).max() <= 1.0 + 1e-6 and ft["B"].min() >= -1e-6
    print(f"{len(files)} plates | Hough precision {np.mean(P):.2f}, recall {np.mean(R):.2f} (vs distance-transform dots) | "
          f"feature extraction {np.mean(T):.2f} s/plate | shapes & ranges OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("data"); b.add_argument("--out", default="cache")
    b.add_argument("--size", type=int, default=224); b.add_argument("--nulls", type=int, default=150)
    b.add_argument("--limit", type=int); b.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("figure"); f.add_argument("plate"); f.add_argument("--out", default="feats.png")
    s = sub.add_parser("selftest"); s.add_argument("data")
    a = ap.parse_args()
    if a.cmd == "build":
        build_cache(Path(a.data), Path(a.out), a.size, a.nulls, a.limit, a.seed)
    elif a.cmd == "figure":
        save_feature_figure(cv2.imread(a.plate), a.out)
    else:
        selftest(Path(a.data))
