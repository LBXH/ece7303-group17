#!/usr/bin/env python3
"""
Train / evaluate CS-AttnNet and the baselines following Section 4 of the proposal.

Protocol
--------
* 5-fold cross-validation, stratified by (class x plate type) and GROUPED by font so visually similar
  plates never straddle train and test (cs_eval_utils.make_folds).
* Models:  cs_attnnet | cs_attnnet_noA | cs_attnnet_noB (ablations) | resnet50 | vit_b16
* Metrics: top-1 accuracy, macro-F1, Null false-alarm / false-Null rate, inference latency (feature
  extraction + forward, batch 1), robustness (accuracy change under illuminant shift, sensor noise, JPEG and
  2x downsampling applied to the RAW image before feature extraction), parameter count.
* No early stopping and no model selection on the test fold: every model is trained for a fixed
  number of epochs and the final weights are evaluated.

Usage
-----
    python cs_features.py build data/ --out cache/ --size 224 --nulls 150      # once (~2 min, CPU)
    python train_cs_attnnet.py --smoke                                         # forward/backward check, no data
    python train_cs_attnnet.py --cache cache/ --data data/ --out runs/ --models cs_attnnet resnet50 vit_b16 \
        --epochs 30 --folds 0 1 2 3 4
    python train_cs_attnnet.py --cache cache/ --data data/ --out runs/ \
        --models cs_attnnet cs_attnnet_noA cs_attnnet_noB                        # ablation

A GPU is strongly recommended (ResNet-50 / ViT-B/16 at 224 x 224 on CPU takes hours per fold).
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cs_attnnet import CSAttnNet, MODEL_NAMES, build_model, count_params
from cs_eval_utils import CLASSES, NULL_INDEX, compute_metrics, load_meta, make_folds, summarise
from cs_features import extract_features, perturb_image, white_balance

DEFAULT_LR = {"cs_attnnet": 2e-3, "cs_attnnet_noA": 2e-3, "cs_attnnet_noB": 2e-3, "resnet50": 1e-3, "vit_b16": 1e-4}
ROBUST_CONDITIONS = ("illuminant", "noise", "jpeg", "downsample")
NULL_WEIGHT = 2.0              # up-weight Null targets: false alarms on Null plates are penalised strictly
AUX_WEIGHT = 0.3               # weight of the auxiliary plate-type loss


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
class CachedPlates(Dataset):
    """Reads the memory-mapped arrays written by `cs_features.py build` (opened lazily per worker)."""

    def __init__(self, cache: Path, size: int, idx, y, t):
        self.cache, self.size, self.idx, self.y, self.t = Path(cache), size, np.asarray(idx), y, t
        self._arr = None

    def _open(self):
        S = self.size
        self._arr = [np.load(self.cache / f"{n}_{S}.npy", mmap_mode="r") for n in ("rgb", "A", "B")]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self._arr is None:
            self._open()
        j = int(self.idx[i])
        rgb = torch.from_numpy(np.ascontiguousarray(self._arr[0][j])).float() / 255.0
        A = torch.from_numpy(np.asarray(self._arr[1][j], dtype=np.float32))
        B = torch.from_numpy(np.asarray(self._arr[2][j], dtype=np.float32))
        return rgb, A, B, int(self.y[j]), int(self.t[j])


def random_affine(rgb, A, B, max_rot=10.0, scale=(0.92, 1.08), max_shift=0.04):
    """The SAME random rotation / scale / shift for the three aligned tensors of every sample."""
    n, dev = rgb.shape[0], rgb.device
    ang = (torch.rand(n, device=dev) * 2 - 1) * max_rot * math.pi / 180
    sc = torch.empty(n, device=dev).uniform_(*scale)
    tx = (torch.rand(n, device=dev) * 2 - 1) * max_shift * 2
    ty = (torch.rand(n, device=dev) * 2 - 1) * max_shift * 2
    cos, sin = ang.cos() / sc, ang.sin() / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)     # (n, 2, 3)
    grid = F.affine_grid(theta, list(rgb.shape), align_corners=False)
    warp = lambda x: F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return 1.0 - warp(1.0 - rgb), warp(A), warp(B)            # rgb: pad with white (paper), A/B: pad with 0


# --------------------------------------------------------------------------------------
# Model interface
# --------------------------------------------------------------------------------------
def is_cs(model) -> bool:
    return isinstance(model, CSAttnNet)


def forward_batch(model, rgb, A, B):
    """-> (character logits, plate-type logits or None)."""
    if is_cs(model):
        return model(A, B)
    return model(rgb), None


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def make_amp(device, enabled: bool):
    use = enabled and device.type == "cuda"
    ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use)
    return ctx, scaler


# --------------------------------------------------------------------------------------
# Training / prediction
# --------------------------------------------------------------------------------------
def train_model(model, ds, args, device, lr):
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=len(ds) > args.bs,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps, warm = args.epochs * len(loader), max(1, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    cw = torch.ones(len(CLASSES), device=device)
    cw[NULL_INDEX] = NULL_WEIGHT
    amp_ctx, scaler = make_amp(device, not args.no_amp)
    model.train()
    for ep in range(args.epochs):
        tot, n = 0.0, 0
        for rgb, A, B, y, t in loader:
            rgb, A, B, y, t = (x.to(device, non_blocking=True) for x in (rgb, A, B, y, t))
            rgb, A, B = random_affine(rgb, A, B)
            with amp_ctx():
                logits, tlog = forward_batch(model, rgb, A, B)
                loss = F.cross_entropy(logits, y, weight=cw, label_smoothing=0.05)
                if tlog is not None:
                    loss = loss + AUX_WEIGHT * F.cross_entropy(tlog, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * y.numel(); n += y.numel()
        if (ep + 1) % max(1, args.epochs // 10) == 0 or ep == 0:
            print(f"    epoch {ep + 1:3d}/{args.epochs}  loss {tot / n:.4f}", flush=True)


@torch.no_grad()
def predict_loader(model, ds, device, bs=64):
    model.eval()
    preds = []
    for rgb, A, B, _, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0):
        logits, _ = forward_batch(model, rgb.to(device), A.to(device), B.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def images_to_tensors(imgs_bgr, S, cs: bool):
    """Raw BGR images -> model inputs (feature extraction happens HERE, after any perturbation)."""
    rgbs, As, Bs = [], [], []
    for im in imgs_bgr:
        if cs:
            ft = extract_features(im, S)
            As.append(ft["A"]); Bs.append(ft["B"])
        else:
            wb = cv2.resize(white_balance(im), (S, S), interpolation=cv2.INTER_AREA)
            rgbs.append(cv2.cvtColor(wb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0)
    if cs:
        return None, torch.from_numpy(np.stack(As)), torch.from_numpy(np.stack(Bs))
    return torch.from_numpy(np.stack(rgbs)), None, None


@torch.no_grad()
def predict_images(model, imgs_bgr, S, device, bs=32):
    model.eval()
    out = []
    for i in range(0, len(imgs_bgr), bs):
        rgb, A, B = images_to_tensors(imgs_bgr[i:i + bs], S, is_cs(model))
        rgb = rgb.to(device) if rgb is not None else None
        A = A.to(device) if A is not None else None
        B = B.to(device) if B is not None else None
        logits, _ = forward_batch(model, rgb, A, B)
        out.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(out)


def robustness(model, files, labels, S, device):
    """Accuracy on clean vs perturbed RAW images (features recomputed after the perturbation)."""
    imgs = [cv2.imread(str(f)) for f in files]
    res = {"acc_clean_raw": float((predict_images(model, imgs, S, device) == labels).mean())}
    for k, cond in enumerate(ROBUST_CONDITIONS):
        pimgs = [perturb_image(im, cond, seed=k * 1000 + i) for i, im in enumerate(imgs)]
        acc = float((predict_images(model, pimgs, S, device) == labels).mean())
        res[f"acc_{cond}"] = acc
        res[f"dacc_{cond}"] = acc - res["acc_clean_raw"]
    return res


@torch.no_grad()
def latency_ms(model, files, S, device, n=30):
    """Per-plate latency, batch 1, INCLUDING feature extraction (the A/B features are not free)."""
    model.eval()
    imgs = [cv2.imread(str(f)) for f in files[:n]]
    for im in imgs[:3]:                                                  # warm-up
        predict_images(model, [im], S, device, 1)
    times = []
    for im in imgs:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        predict_images(model, [im], S, device, 1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


# --------------------------------------------------------------------------------------
# Smoke test (no data needed)
# --------------------------------------------------------------------------------------
def smoke(args):
    S, B = args.size, 2
    dev = torch.device("cpu")
    for name in MODEL_NAMES:
        try:
            m = build_model(name, num_types=3, pretrained=False).to(dev)
        except Exception as e:
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        rgb, A, Bm = torch.rand(B, 3, S, S), torch.randn(B, 3, S, S).clamp(-1, 1), torch.rand(B, 6, S, S)
        y, t = torch.tensor([3, NULL_INDEX]), torch.tensor([0, 2])
        m.train()
        logits, tlog = forward_batch(m, rgb, A, Bm)
        assert logits.shape == (B, len(CLASSES)), logits.shape
        loss = F.cross_entropy(logits, y)
        if tlog is not None:
            assert tlog.shape == (B, 3)
            loss = loss + AUX_WEIGHT * F.cross_entropy(tlog, t)
        loss.backward()
        dead = [n for n, p in m.named_parameters() if p.grad is None]
        extra = ""
        if is_cs(m):
            m.eval()
            with torch.no_grad():
                _, _, (c_a, s_b) = m(A, Bm, return_maps=True)
            extra = f" | guidance maps {tuple(c_a.shape)} in [{c_a.min():.2f},{c_a.max():.2f}]"
        print(f"[ok] {name:15s} params {count_params(m):>11,} | logits {tuple(logits.shape)} | loss {loss.item():.3f}"
              f" | params without grad: {len(dead)}{extra}")
        if dead and name == "cs_attnnet":
            print("     WARNING no gradient reached:", dead[:6])
    # augmentation keeps shapes and keeps the three tensors aligned
    r2, A2, B2 = random_affine(rgb, A, Bm)
    assert r2.shape == rgb.shape and A2.shape == A.shape and B2.shape == Bm.shape
    print("[ok] random_affine shapes")


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--data", default="data", help="folder with the original PNGs (robustness / latency)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--models", nargs="+", default=["cs_attnnet"], choices=MODEL_NAMES)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, help="override the per-model default learning rate")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random-init ViT-B/16")
    ap.add_argument("--robust-n", type=int, default=150, help="held-out plates used for the robustness test")
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="forward/backward check on random tensors, then exit")
    args = ap.parse_args()

    if args.smoke:
        return smoke(args)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    print("device:", device)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows_meta, y, t, group = load_meta(args.cache, args.size)
    folds = make_folds(y, t, group, args.n_folds, args.seed)
    results, csv_path = [], out / "results.csv"

    for name in args.models:
        for f in args.folds:
            tr, te = folds[f]
            print(f"\n=== {name} | fold {f} | train {len(tr)} / test {len(te)} ===", flush=True)
            seed_everything(args.seed + f)
            model = build_model(name, num_types=int(t.max()) + 1, pretrained=not args.no_pretrained,
                                grid=args.size // 16).to(device)
            t0 = time.time()
            train_model(model, CachedPlates(args.cache, args.size, tr, y, t), args, device,
                        args.lr or DEFAULT_LR[name])
            train_s = time.time() - t0
            pred = predict_loader(model, CachedPlates(args.cache, args.size, te, y, t), device)
            row = dict(model=name, fold=f, **compute_metrics(y[te], pred), params=count_params(model),
                       train_s=round(train_s, 1))

            # raw-image experiments: held-out real (non-Null, non-redrawn) plates that exist as files
            real = [i for i in te if rows_meta[i]["is_null"] == "0" and rows_meta[i].get("redrawn", "0") == "0"]
            rng = np.random.default_rng(args.seed + f)
            real = list(rng.permutation(real)[:args.robust_n])
            files = [Path(args.data) / rows_meta[i]["file"] for i in real]
            if not args.skip_robustness and files and all(p.exists() for p in files):
                row.update(robustness(model, files, y[real], args.size, device))
            if f == args.folds[0] and files and all(p.exists() for p in files):
                row["latency_ms"] = latency_ms(model, files, args.size, device)
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            torch.save(model.state_dict(), out / f"{name}_fold{f}.pt")
            results.append(row)

            keys = list(dict.fromkeys(k for r in results for k in r))
            with open(csv_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in keys} for r in results)
            print(summarise([{k: r.get(k, "") for k in keys} for r in results], out / "summary.md"))


if __name__ == "__main__":
    main()
