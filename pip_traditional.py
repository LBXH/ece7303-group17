#!/usr/bin/env python3
"""
Traditional pipeline for character recognition on pseudoisochromatic plates (PIPs).

Implements Section 2.1 of the Group 17 proposal:

  a. Colour-space transformation  : RGB -> CIELAB / HSV; the luminance-like channels
                                    (L*, V) are detached, only chromatic channels are used.
  b. Colour opponency + clustering: disc centroids are sampled; k-means (k in {2,3,4})
                                    and adaptive (Otsu) thresholding on the a*, b* and
                                    principal chromatic axes produce candidate foregrounds.
  c. Topological reconstruction   : adaptive elliptical morphological closing + dilation,
                                    supplemented by an alpha-shape-style Delaunay
                                    triangulation over the disc centroids.
  d. OCR character extraction     : skeletonisation (+ stroke-width normalisation) and
                                    Tesseract 5.  A candidate foreground is accepted only
                                    if OCR is confident; otherwise the plate is "NULL".

Usage
-----
    python pip_traditional.py plate.png                 # prints the prediction
    python pip_traditional.py plate.png --debug out.png # also saves a diagnostic figure
    python pip_traditional.py folder/ --json results.json

As a library
------------
    from pip_traditional import PIPRecognizer
    result = PIPRecognizer().recognize(bgr_image)
    print(result.text, result.confidence)

Dependencies: numpy, scipy, opencv-python, scikit-image, scikit-learn, pytesseract
(+ the `tesseract` binary).  CRAFT (mentioned in the proposal as an alternative text
detector) is not used here: the foreground mask is already a clean, cropped glyph
image, so a text *detector* is unnecessary and only Tesseract's recogniser is needed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from scipy.spatial import Delaunay, cKDTree
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu
from skimage.feature import peak_local_max
from skimage.morphology import skeletonize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

NULL_LABEL = "NULL"


# --------------------------------------------------------------------------------------
# Data containers
# --------------------------------------------------------------------------------------
@dataclass
class Discs:
    """Detected discs of a plate."""
    xy: np.ndarray        # (N, 2) float, (x, y) centroids in pixels
    r: np.ndarray         # (N,)   float, radii in pixels
    rgb: np.ndarray       # (N, 3) float in [0, 255], median colour per disc
    lab: np.ndarray       # (N, 3) float, CIELAB (D65)
    spacing: float        # median nearest-neighbour centre distance (lattice scale)

    def __len__(self):
        return len(self.r)


@dataclass
class Candidate:
    """A candidate foreground = subset of discs, plus how it was generated."""
    sel: np.ndarray       # (N,) bool
    source: str           # e.g. "kmeans k=3 cluster {1}" / "otsu a*"
    separation: float = 0.0   # chromatic separation (Fisher-like) of fg vs rest
    coherence: float = 0.0    # spatial homogeneity of the selected discs
    frac: float = 0.0         # fraction of discs selected (= chance level of coherence)
    prior: float = 1.0        # glyph plausibility of the reconstructed mask (0..1)
    text: str = ""
    ocr_conf: float = 0.0     # 0..100
    score: float = 0.0
    mask: np.ndarray | None = None
    ocr_input: np.ndarray | None = None
    variant: str = ""
    base_source: str = ""

    def __post_init__(self):
        self.base_source = self.base_source or self.source


@dataclass
class Result:
    text: str                       # predicted string, or "NULL"
    confidence: float               # 0..1
    best: Candidate | None
    discs: Discs | None
    candidates: list[Candidate] = field(default_factory=list)
    runtime_s: float = 0.0
    cluster_labels: dict = field(default_factory=dict)   # for debugging figure


# --------------------------------------------------------------------------------------
# (0) Disc detection
# --------------------------------------------------------------------------------------
def _estimate_background(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    p = max(3, min(h, w) // 40)
    patches = [rgb[:p, :p], rgb[:p, -p:], rgb[-p:, :p], rgb[-p:, -p:]]
    return np.median(np.concatenate([q.reshape(-1, 3) for q in patches]), axis=0)


def detect_discs(bgr: np.ndarray, bg_tol: float = 18.0, min_radius: float = 1.5) -> Discs:
    """Locate the coloured discs (centroid, radius, median colour).

    Non-background pixels -> Euclidean distance transform -> local maxima = disc
    centres (value = radius).  Greedy suppression removes duplicate maxima inside one
    disc.  Works for discs on a (near-)uniform background, as in Ishihara/HRR plates.
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    bg = _estimate_background(rgb)
    fg = (np.linalg.norm(rgb.astype(np.float32) - bg.astype(np.float32), axis=2) > bg_tol)
    fg_u8 = fg.astype(np.uint8)

    dt = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 5)
    dt_s = cv2.GaussianBlur(dt, (0, 0), 0.7)
    peaks = peak_local_max(dt_s, min_distance=2, threshold_abs=min_radius, exclude_border=False)
    if len(peaks) == 0:
        raise ValueError("No discs found - is this a pseudoisochromatic plate on a plain background?")

    radii = dt[peaks[:, 0], peaks[:, 1]]
    order = np.argsort(-radii)
    peaks, radii = peaks[order], radii[order]

    keep_xy, keep_r = [], []
    for (y, x), r in zip(peaks, radii):
        if keep_xy:
            kxy = np.asarray(keep_xy)
            kr = np.asarray(keep_r)
            d = np.hypot(kxy[:, 0] - x, kxy[:, 1] - y)
            if np.any(d < 0.9 * np.maximum(kr, r)):
                continue
        keep_xy.append((float(x), float(y)))
        keep_r.append(float(r))
    xy = np.asarray(keep_xy)
    r = np.asarray(keep_r)

    # Median colour of each disc, sampled from its inner 60 % (avoids edge blending).
    h, w = rgb.shape[:2]
    cols = np.empty((len(r), 3), np.float32)
    for i, ((x, y), rr) in enumerate(zip(xy, r)):
        ir = max(1, int(round(0.6 * rr)))
        x0, x1 = max(0, int(x) - ir), min(w, int(x) + ir + 1)
        y0, y1 = max(0, int(y) - ir), min(h, int(y) + ir + 1)
        patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
        cols[i] = np.median(patch, axis=0)
    lab = rgb2lab((cols / 255.0).reshape(-1, 1, 3)).reshape(-1, 3)

    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return Discs(xy=xy, r=r, rgb=cols, lab=lab, spacing=float(np.median(nn)))


# --------------------------------------------------------------------------------------
# (a, b) Chromatic features, clustering and candidate generation
# --------------------------------------------------------------------------------------
def chromatic_features(discs: Discs) -> np.ndarray:
    """Chromatic-only features.  L* (and HSV V) are deliberately discarded: on an
    isoluminant plate they carry only the adversarial lightness/size jitter.

    Returns (N, 2) = (a*, b*).  Hue/chroma are rotations of these two channels so they
    are not added as extra dimensions to k-means.
    """
    return discs.lab[:, 1:3].copy()


def _hsv_hue_deg(discs: Discs) -> np.ndarray:
    """HSV hue (degrees) per disc - used only for diagnostics / secondary axis."""
    hsv = cv2.cvtColor(discs.rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV)
    return hsv.reshape(-1, 3)[:, 0].astype(np.float32) * 2.0


def _fisher_separation(feat: np.ndarray, sel: np.ndarray) -> float:
    """Distance between the fg/bg chromatic means, in units of the pooled std along the
    separating direction (a 1-D Fisher criterion)."""
    if sel.sum() < 3 or (~sel).sum() < 3:
        return 0.0
    mu1, mu0 = feat[sel].mean(0), feat[~sel].mean(0)
    d = mu1 - mu0
    n = np.linalg.norm(d)
    if n < 1e-6:
        return 0.0
    u = d / n
    s1, s0 = (feat[sel] @ u).std(), (feat[~sel] @ u).std()
    return float(n / (np.sqrt(0.5 * (s1 ** 2 + s0 ** 2)) + 1e-6))


def _spatial_coherence(discs: Discs, sel: np.ndarray, k: int = 6) -> float:
    """Mean fraction of a selected disc's k nearest neighbours that are also selected.
    Real glyph discs are spatially clumped; chance level equals the area fraction."""
    if sel.sum() < 3:
        return 0.0
    _, idx = cKDTree(discs.xy).query(discs.xy[sel], k=k + 1)
    return float(sel[idx[:, 1:]].mean())


def generate_candidates(discs: Discs, ks=(2, 3, 4), max_area_frac=0.55, min_area_frac=0.03,
                        seed=0) -> tuple[list[Candidate], dict]:
    """Foreground hypotheses from k-means clusters (and unions of clusters) and from
    adaptive (Otsu) thresholds along the a*, b*, principal and 12 intermediate chromatic
    axes (the figure/ground direction need not coincide with a*, b* or PC1 when the
    background palette itself is spread out)."""
    feat = chromatic_features(discs)
    area = np.pi * discs.r ** 2
    area_frac = area / area.sum()
    cands: dict[bytes, Candidate] = {}
    labels_by_k: dict[int, np.ndarray] = {}

    def add(sel: np.ndarray, source: str):
        frac = area_frac[sel].sum()
        if not (min_area_frac <= frac <= max_area_frac):
            return
        key = np.packbits(sel).tobytes()
        if key in cands:
            return
        c = Candidate(sel=sel.copy(), source=source)
        c.separation = _fisher_separation(feat, sel)
        c.coherence = _spatial_coherence(discs, sel)
        c.frac = float(sel.mean())
        cands[key] = c

    # --- k-means on (a*, b*) -------------------------------------------------------
    for k in ks:
        if len(feat) < k * 5:
            continue
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(feat)
        lab = km.labels_
        labels_by_k[k] = lab
        for i in range(k):
            add(lab == i, f"kmeans k={k} cluster {{{i}}}")
        if k >= 3:    # the glyph may be coloured with >1 hue family (e.g. orange+salmon)
            for i in range(k):
                for j in range(i + 1, k):
                    add((lab == i) | (lab == j), f"kmeans k={k} clusters {{{i},{j}}}")

    # --- adaptive (Otsu) thresholds along chromatic axes -----------------------------
    pca_axis = PCA(n_components=1).fit(feat).components_[0]
    axes = {"PC1(a*,b*)": feat @ pca_axis}
    for deg in range(0, 180, 15):          # 0 deg = a* axis, 90 deg = b* axis
        th = np.deg2rad(deg)
        axes[f"axis {deg}deg" + (" (a*)" if deg == 0 else " (b*)" if deg == 90 else "")] = \
            feat @ np.array([np.cos(th), np.sin(th)])
    for name, v in axes.items():
        if np.ptp(v) < 1e-3:
            continue
        t = threshold_otsu(v)
        add(v > t, f"otsu {name} >")
        add(v <= t, f"otsu {name} <=")

    return list(cands.values()), {"labels_by_k": labels_by_k}


# --------------------------------------------------------------------------------------
# (c) Topological reconstruction
# --------------------------------------------------------------------------------------
def _odd(n: float, lo: int = 3) -> int:
    n = int(round(n))
    n = max(lo, n)
    return n if n % 2 == 1 else n + 1


def despeckle_discs(discs: Discs, sel: np.ndarray, radius_factor: float = 1.7, min_neighbors: int = 2) -> np.ndarray:
    """Drop selected discs that have fewer than `min_neighbors` other selected discs within
    radius_factor x lattice-spacing.  Real glyph strokes are spatially clumped; the few
    wrongly-coloured *distractor* discs scattered over the plate are not."""
    idx = np.flatnonzero(sel)
    if len(idx) < 4:
        return sel
    pts = discs.xy[idx]
    cnt = np.array([len(n) - 1 for n in cKDTree(pts).query_ball_point(pts, radius_factor * discs.spacing)])
    out = np.zeros_like(sel)
    out[idx[cnt >= min_neighbors]] = True
    return out


def reconstruct_mask(discs: Discs, sel: np.ndarray, shape: tuple[int, int],
                     alpha: float = 2.2, close_factor: float = 1.3,
                     dilate_factor: float = 0.35, min_blob_discs: float = 3.0,
                     min_rel_area: float = 0.2) -> np.ndarray:
    """Turn a disconnected set of foreground discs into continuous strokes.

    1. rasterise the selected discs;
    2. Delaunay triangulation of the selected centroids; triangles whose longest edge is
       <= alpha * lattice spacing are filled (alpha-shape style interpolation);
    3. morphological closing with an elliptical structuring element whose size adapts to
       the lattice spacing (itself a function of local disc diameter), then a light
       dilation;
    4. isolated (distractor) discs are removed beforehand, and connected components smaller
       than `min_blob_discs` discs or than `min_rel_area` x the largest component are
       discarded afterwards.
    """
    h, w = shape
    sel = despeckle_discs(discs, sel)
    canvas = np.zeros((h, w), np.uint8)
    pts = discs.xy[sel]
    rad = discs.r[sel]
    for (x, y), r in zip(pts, rad):
        cv2.circle(canvas, (int(round(x)), int(round(y))), int(np.ceil(r)), 255, -1)

    if len(pts) >= 4:
        try:
            tri = Delaunay(pts)
            thr = alpha * discs.spacing
            for s in tri.simplices:
                p = pts[s]
                e = max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[1] - p[2]),
                        np.linalg.norm(p[2] - p[0]))
                if e <= thr:
                    cv2.fillConvexPoly(canvas, np.round(p).astype(np.int32), 255)
        except Exception:      # degenerate (collinear) point set
            pass

    k = _odd(close_factor * discs.spacing)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, ker)
    kd = _odd(dilate_factor * discs.spacing)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kd, kd)))

    # drop speckle
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    min_area = min_blob_discs * np.pi * (0.5 * discs.spacing) ** 2
    if n > 1:                      # also drop components much smaller than the largest one
        min_area = max(min_area, min_rel_area * stats[1:, cv2.CC_STAT_AREA].max())
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    # fill tiny holes only (keep real counters of 0, 6, 8, 9 ...)
    inv = cv2.bitwise_not(out)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((inv > 0).astype(np.uint8), 4)
    hole_max = 2.0 * np.pi * (0.5 * discs.spacing) ** 2
    for i in range(1, n):
        x, y, ww, hh, a = stats[i]
        touches_border = x == 0 or y == 0 or x + ww >= w or y + hh >= h
        if not touches_border and a < hole_max:
            out[lab == i] = 255
    return out


# --------------------------------------------------------------------------------------
# (d) Skeletonisation + OCR
# --------------------------------------------------------------------------------------
def _crop_pad(mask: np.ndarray, pad_frac: float = 0.25) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1]
    p = int(max(crop.shape) * pad_frac) + 2
    return np.pad(crop, p, constant_values=0)



def prune_skeleton(sk: np.ndarray, min_branch: int) -> np.ndarray:
    """Remove terminal branches shorter than `min_branch` pixels (spurs created by the
    ragged disc boundary), keeping the main strokes."""
    sk = (sk > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    for _ in range(3):
        nb = cv2.filter2D(sk, -1, k, borderType=cv2.BORDER_CONSTANT) - sk
        nb = nb * sk
        ends = np.argwhere((nb == 1))
        removed = False
        for y, x in ends:
            path, cur, prev = [(y, x)], (y, x), None
            hit_junction = False
            while len(path) <= min_branch:
                cy, cx = cur
                nxt = [(cy + dy, cx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                       if (dy or dx) and 0 <= cy + dy < sk.shape[0] and 0 <= cx + dx < sk.shape[1]
                       and sk[cy + dy, cx + dx] and (cy + dy, cx + dx) not in path]
                if len(nxt) == 0:
                    break                     # isolated segment: keep
                if len(nxt) > 1 or nb[nxt[0]] >= 3:
                    hit_junction = True
                    break
                cur = nxt[0]
                path.append(cur)
            if hit_junction and len(path) < min_branch:
                for p in path:
                    sk[p] = 0
                removed = True
        if not removed:
            break
    return sk * 255


def glyph_prior(mask: np.ndarray, max_len: int = 3) -> float:
    """0..1 plausibility that the reconstructed mask is a line-drawn glyph string rather
    than a blob / confetti.  Uses (i) stroke width relative to glyph height, (ii) number
    of connected components, (iii) bounding-box aspect."""
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return 0.0
    H = ys.max() - ys.min() + 1
    W = xs.max() - xs.min() + 1
    sk = skeletonize(m > 0)
    stroke = m.sum() / max(sk.sum(), 1)          # mean stroke width in px
    r = stroke / H
    p_stroke = 1.0 if 0.06 <= r <= 0.30 else float(np.clip(1 - (min(abs(r - 0.06), abs(r - 0.30)) / 0.15), 0, 1))
    n_cc = cv2.connectedComponents(m, connectivity=8)[0] - 1
    p_cc = 1.0 if n_cc <= max_len else max_len / n_cc
    aspect = W / H
    p_asp = 1.0 if 0.15 <= aspect <= 0.95 * max_len else 0.5
    return float(p_stroke * p_cc * p_asp)


def make_ocr_image(mask: np.ndarray, variant: str = "skeleton", target_h: int = 120) -> np.ndarray | None:
    """Black glyph on white background, ~target_h px tall.

    variant == "skeleton": 1-px skeleton, re-thickened to a uniform stroke width
                           (Tesseract cannot read 1-px lines reliably);
    variant == "solid"   : the reconstructed mask itself.
    """
    crop = _crop_pad(mask)
    if crop is None:
        return None
    ys, xs = np.nonzero(crop)
    gh = ys.max() - ys.min() + 1
    scale = target_h / max(gh, 1)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    crop = (crop > 127).astype(np.uint8) * 255
    crop = cv2.GaussianBlur(crop, (0, 0), 0.035 * target_h)      # smooth the ragged disc boundary
    crop = (crop > 127).astype(np.uint8) * 255
    if variant == "skeleton":
        sk = skeletonize(crop > 0).astype(np.uint8) * 255
        sk = prune_skeleton(sk, min_branch=int(0.2 * target_h))
        sw = _odd(0.11 * target_h)      # ~ stroke width of a bold sans-serif glyph
        crop = cv2.dilate(sk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sw, sw)))
    else:
        crop = cv2.medianBlur(crop, 5)
    return cv2.bitwise_not(crop)


# Tesseract reads a lone ring as the letter "O", a bar as "I"/"l", etc.  When the target
# alphabet is digits-only, these look-alikes are whitelisted and mapped back to digits.
DIGIT_LOOKALIKES = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1",
                    "Z": "2", "S": "5", "s": "5", "G": "6", "B": "8", "g": "9", "q": "9"}


def run_ocr(img: np.ndarray, charset: str = "0123456789", max_len: int = 3,
            psms: tuple[int, ...] = (7, 8, 10)) -> tuple[str, float]:
    """Tesseract (LSTM) with a character whitelist.  Returns (text, mean confidence 0..100)."""
    best_text, best_conf = "", 0.0
    digits_only = set(charset) <= set("0123456789")
    wl = charset + "".join(DIGIT_LOOKALIKES) if digits_only else charset
    for psm in psms:
        cfg = f"--oem 1 --psm {psm} -c tessedit_char_whitelist={wl}"
        try:
            d = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractError:
            continue
        toks = [(t.strip(), float(c)) for t, c in zip(d["text"], d["conf"])
                if t.strip() and float(c) >= 0]
        if not toks:
            continue
        text = "".join(t for t, _ in toks)
        if digits_only:
            text = "".join(DIGIT_LOOKALIKES.get(ch, ch) for ch in text)
            if not text.isdigit():
                continue
        conf = float(np.mean([c for _, c in toks]))
        if not (1 <= len(text) <= max_len):
            continue
        if conf > best_conf:
            best_text, best_conf = text, conf
    return best_text, best_conf


# --------------------------------------------------------------------------------------
# Full recogniser
# --------------------------------------------------------------------------------------
class PIPRecognizer:
    """Traditional PIP recogniser.

    Parameters
    ----------
    charset        : characters Tesseract may output (digits by default; use
                     "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" for alphanumeric plates).
    max_len        : maximum string length accepted.
    ks             : k values for k-means (proposal: {2, 3, 4}).
    accept_score   : minimum combined evidence score (OCR conf x chromatic separation x
                     chance-corrected spatial coherence x glyph prior) for a prediction;
                     below it the plate is labelled NULL ("Null / Invisible" plates must not
                     produce hallucinated digits).
    min_ocr_conf   : minimum raw Tesseract confidence (0..100) for any prediction.
    n_first        : number of hypotheses (after the OCR-free pre-filter) sent to OCR.
    top_refine     : number of best first-pass candidates for which the reconstruction
                     scale / OCR-variant sweep is run.
    """

    def __init__(self, charset="0123456789", max_len=3, ks=(2, 3, 4), accept_score=0.10, min_ocr_conf=20.0,
                 top_refine=2, n_first=6, use_skeleton=True, verbose=False):
        self.charset, self.max_len, self.ks = charset, max_len, tuple(ks)
        self.accept_score, self.min_ocr_conf = accept_score, min_ocr_conf
        self.top_refine, self.n_first = top_refine, n_first
        self.use_skeleton = use_skeleton
        self.verbose = verbose

    # score used to rank hypotheses: OCR confidence, damped by weak evidence that the
    # hypothesis is a genuine chromatic + spatial figure/ground split
    @staticmethod
    def _score(c: Candidate) -> float:
        """OCR confidence x chromatic separation x chance-corrected spatial coherence x
        glyph plausibility.  Tesseract happily hallucinates digits on blobs (high
        confidence), so confidence alone is a poor ranking signal."""
        if not c.text:
            return 0.0
        sep = float(np.clip(c.separation / 2.0, 0.05, 1.0))
        excess = (c.coherence - c.frac) / max(1.0 - c.frac, 1e-6)    # 0 = random, 1 = perfectly clumped
        coh = float(np.clip(excess, 0.05, 1.0))
        return (c.ocr_conf / 100.0) * sep * coh * c.prior

    def _evaluate(self, discs, c, shape, close_factor, variants, label, psms=(7, 8, 10)):
        mask = reconstruct_mask(discs, c.sel, shape, close_factor=close_factor)
        best = None
        for v in variants:
            img = make_ocr_image(mask, v)
            if img is None:
                continue
            text, conf = run_ocr(img, self.charset, self.max_len, psms)
            if best is None or conf > best[1]:
                best = (text, conf, img, v)
        out = Candidate(sel=c.sel, source=f"{c.base_source} | closing x{close_factor}",
                        separation=c.separation, coherence=c.coherence, frac=c.frac, mask=mask,
                        prior=glyph_prior(mask, self.max_len))
        out.base_source = c.base_source
        if best:
            out.text, out.ocr_conf, out.ocr_input, out.variant = best[0], best[1], best[2], best[3]
        out.score = self._score(out)
        return out

    @staticmethod
    def _prefilter(c: Candidate) -> float:
        """OCR-free ranking of a hypothesis: chromatic separation x chance-corrected
        spatial coherence.  Cheap, and removes most hopeless hypotheses before OCR."""
        sep = float(np.clip(c.separation / 2.0, 0.05, 1.0))
        excess = (c.coherence - c.frac) / max(1.0 - c.frac, 1e-6)
        return sep * float(np.clip(excess, 0.0, 1.0))

    @staticmethod
    def _diverse_top(cands: list[Candidate], n: int, max_iou: float = 0.8) -> list[Candidate]:
        """Greedy top-n that skips near-duplicate hypotheses (IoU > max_iou), so the OCR
        budget is spent on genuinely different figure/ground splits."""
        kept: list[Candidate] = []
        for c in cands:
            if all((c.sel & k.sel).sum() / max(1, (c.sel | k.sel).sum()) <= max_iou for k in kept):
                kept.append(c)
            if len(kept) == n:
                break
        return kept

    def recognize(self, bgr: np.ndarray) -> Result:
        t0 = time.perf_counter()
        discs = detect_discs(bgr)
        shape = bgr.shape[:2]
        cands, info = generate_candidates(discs, ks=self.ks)
        cands.sort(key=lambda c: -self._prefilter(c))
        cands = self._diverse_top(cands, self.n_first)

        # pass 1 - top hypotheses at the default scale (skeleton variant, single-glyph OCR)
        first = [self._evaluate(discs, c, shape, 1.3, ("skeleton",), "pass1", psms=(7,)) for c in cands]
        # OCR may return nothing for a correct-but-awkward reconstruction, so ties at
        # score 0 fall back to the OCR-free pre-filter instead of discarding the hypothesis
        first.sort(key=lambda c: (-c.score, -self._prefilter(c)))

        # pass 2 - sweep closing scale and OCR variants for the best few hypotheses
        refined = []
        variants = ("skeleton", "solid") if self.use_skeleton else ("solid",)
        for c in first[: self.top_refine]:
            for cf, vs in ((0.9, variants[:1]), (1.3, variants[1:]), (1.8, variants[:1])):
                if vs:
                    refined.append(self._evaluate(discs, c, shape, cf, vs, "pass2", psms=(7, 10)))
        pool = refined + first
        pool.sort(key=lambda c: -c.score)

        best = pool[0] if pool else None
        text, conf = NULL_LABEL, 0.0
        if best is not None and best.text and best.ocr_conf >= self.min_ocr_conf \
                and best.score >= self.accept_score:
            text, conf = best.text, best.score
        if self.verbose:
            for c in pool[:5]:
                print(f"  {c.score:.3f} '{c.text}' conf={c.ocr_conf:.0f} sep={c.separation:.2f} "
                      f"coh={c.coherence:.2f}  {c.source}", file=sys.stderr)
        return Result(text=text, confidence=conf, best=best, discs=discs, candidates=pool,
                      runtime_s=time.perf_counter() - t0, cluster_labels=info["labels_by_k"])


# --------------------------------------------------------------------------------------
# Diagnostics figure
# --------------------------------------------------------------------------------------
def save_debug_figure(bgr: np.ndarray, res: Result, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, b = res.discs, res.best
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.6))
    ax = ax.ravel()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ax[0].imshow(rgb); ax[0].set_title("1  input plate")

    feat = chromatic_features(d)
    ax[1].scatter(feat[:, 0], feat[:, 1], c=d.rgb / 255.0, s=10, edgecolors="none")
    if b is not None:
        ax[1].scatter(feat[b.sel, 0], feat[b.sel, 1], facecolors="none", edgecolors="k", s=22, lw=.6,
                      label="selected foreground")
        ax[1].legend(loc="best", fontsize=8)
    ax[1].set_xlabel("a*  (green - red)"); ax[1].set_ylabel("b*  (blue - yellow)")
    ax[1].set_title(f"2  chromatic space (L* discarded), {len(d)} discs")

    ax[2].imshow(np.full_like(rgb, 255))
    if b is not None:
        ax[2].scatter(d.xy[~b.sel, 0], d.xy[~b.sel, 1], s=4, c="0.75")
        ax[2].scatter(d.xy[b.sel, 0], d.xy[b.sel, 1], s=7, c="tab:red")
        ax[2].set_title("3  selected disc centroids\n" + b.source, fontsize=8)
    if b is not None and b.mask is not None:
        ax[3].imshow(b.mask, cmap="gray"); ax[3].set_title("4  reconstructed mask (Delaunay + closing)")
    if b is not None and b.ocr_input is not None:
        ax[4].imshow(b.ocr_input, cmap="gray")
        ax[4].set_title(f"5  OCR input ({b.variant})")
    ax[5].axis("off")
    ax[5].text(0, 0.9, f"Prediction: {res.text}", fontsize=22, weight="bold", va="top")
    ax[5].text(0, 0.65, f"OCR conf: {b.ocr_conf:.0f}/100\nscore: {res.confidence:.2f}\n"
                        f"runtime: {res.runtime_s:.2f} s" if b else "", fontsize=12, va="top")
    for a in ax[:5]:
        a.set_xticks([]) if a not in (ax[1],) else None
        if a is not ax[1]:
            a.set_yticks([])
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="plate image or a folder of images")
    ap.add_argument("--debug", help="save a diagnostic figure (single image only)")
    ap.add_argument("--json", help="write predictions to this JSON file")
    ap.add_argument("--charset", default="0123456789")
    ap.add_argument("--max-len", type=int, default=3)
    ap.add_argument("--accept-score", type=float, default=0.10)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    rec = PIPRecognizer(charset=a.charset, max_len=a.max_len, accept_score=a.accept_score, verbose=a.verbose)
    p = Path(a.path)
    files = sorted(q for q in p.iterdir() if q.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif"}) \
        if p.is_dir() else [p]
    out = {}
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"{f}: unreadable", file=sys.stderr)
            continue
        try:
            r = rec.recognize(img)
        except ValueError as e:
            print(f"{f.name}: {e}")
            out[f.name] = {"text": NULL_LABEL, "error": str(e)}
            continue
        print(f"{f.name}: {r.text}   (score {r.confidence:.2f}, {r.runtime_s:.2f}s)")
        out[f.name] = {"text": r.text, "score": r.confidence, "runtime_s": r.runtime_s}
        if a.debug and len(files) == 1:
            save_debug_figure(img, r, a.debug)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
