# Robust Character Recognition on Pseudoisochromatic Test Plates
Group 17 – Lawrence Binxi Han, Roslan Rayan Zerguerras, Theo Yiran Huangfu

Code for the project proposal in `docs/Project_Proposal_Group_17.pdf`: reading the hidden digit on
Ishihara-style plates, where figure and background are isoluminant, so ordinary OCR fails.

Two methods are implemented:

| Method | Proposal section | Status |
|---|---|---|
| **Traditional pipeline**: chromatic clustering → Delaunay + morphology → skeleton → Tesseract | 2.1 | Implemented, run and measured |
| **CS-AttnNet** (dual-stream chromatic-spatial attention network) + ResNet-50 / ViT-B/16 baselines | 2.2 | Written, **not yet trained or run** (see [Status](#status-read-this-first)) |

---

## Status (read this first)

**Measured (run in the authoring sandbox on CPU):**
- The traditional pipeline, on a synthetic benchmark and on 280 of the 1,400 Kaggle plates.
- The Stream A/B feature extraction, the Null-plate synthesis, the CV splits/metrics, and a linear-probe
  check of the features.

**Not run:** `cs_attnnet.py` and `train_cs_attnnet.py`. The authoring environment had no PyTorch, no network and
no GPU, so these files were only syntax-checked (and scanned for undefined names). **Expect to fix a few small
bugs.** Start with `python train_cs_attnnet.py --smoke`. There are therefore no CS-AttnNet, ResNet-50 or ViT-B/16
accuracy numbers in this project yet; the ablation, robustness and latency comparisons from Section 4 of the proposal
are implemented but unproduced.

Not used: the BCGSC clinical Ishihara plates and MM-Hallu ColorBlindnessEval (no network access). EasyOCR/CRAFT were
not available, so the traditional pipeline uses Tesseract's recogniser only.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Tesseract 5 binary (needed by the traditional pipeline only):
#   Ubuntu/Debian: sudo apt install tesseract-ocr     macOS: brew install tesseract
```

The traditional pipeline and feature code need only the first block of `requirements.txt`. PyTorch/torchvision are needed
only for `cs_attnnet.py` / `train_cs_attnnet.py`.

---

## Quick start

```bash
# 1. Traditional pipeline on one plate (+ diagnostic figure)
python pip_traditional.py "data/0_Asap-MediumItalictheme_1 type_1.png" --debug debug.png -v

# 2. ... on the Kaggle data: a stratified subset (digit x theme/type x font), ~4 s per plate on one CPU core
python evaluate_kaggle.py data/ --per-cell 6 --seed 1 --out results/kaggle_rerun
python evaluate_kaggle.py data/ --all --out results/kaggle_full          # all 1,400 plates (~1.5 h), resumable

# 3. Synthetic isoluminant benchmark (does not need the dataset)
python benchmark_synthetic.py --quick --out results/synthetic_rerun

# 4. Advanced method: build the feature cache (~2 min, ~1.7 GB), then check the model, then train
python cs_features.py build data/ --out cache/ --size 224 --nulls 150
python probe_features.py --cache cache/                                  # runnable feature sanity check
python train_cs_attnnet.py --smoke                                       # RUN THIS FIRST (needs PyTorch)
python train_cs_attnnet.py --cache cache/ --data data/ --out runs/ \
    --models cs_attnnet cs_attnnet_noA cs_attnnet_noB resnet50 vit_b16 --epochs 30
```

---

## Files

| File | Purpose |
|---|---|
| `pip_traditional.py` | **Traditional pipeline** (proposal 2.1). CLI + `PIPRecognizer` class |
| `evaluate_kaggle.py` | Evaluates the traditional pipeline on the Kaggle plates (stratified subset, resumable) |
| `benchmark_synthetic.py` | Synthetic isoluminant plate generator + benchmark (clean, Null, perturbations, raw-Tesseract baseline) |
| `cs_features.py` | Stream A (Δa\*, Δb\*, ΔH) and Stream B (edge density + circular Hough) inputs; Null-plate synthesis; perturbations; cache builder |
| `cs_attnnet.py` | **CS-AttnNet** model, plus ResNet-50 / ViT-B/16 wrappers (PyTorch) |
| `train_cs_attnnet.py` | 5-fold training, ablations, robustness, latency, `--smoke` test |
| `cs_eval_utils.py` | Label space, font-grouped stratified folds, metrics, summary table (no PyTorch) |
| `probe_features.py` | Linear-probe check of the cached features (no PyTorch) |
| `results/` | Outputs shipped with the project (see below) |
| `docs/` | The project proposal |

### How the traditional pipeline works
1. **Dots:** distance-transform detection of every coloured disc (centre, radius, median colour).
2. **Chromatic space:** CIELAB with L\* discarded; only (a\*, b\*) is used.
3. **Hypotheses:** k-means (k ∈ {2,3,4}) and unions of clusters, plus Otsu thresholds along 15 chromatic axes
   → candidate foreground sets. Ranked cheaply by chromatic separation × chance-corrected spatial coherence.
4. **Reconstruction:** isolated "distractor" dots removed; Delaunay triangles with short edges filled; adaptive elliptical
   closing + dilation; small components dropped.
5. **OCR:** skeletonise (spur-pruned, re-thickened), Tesseract 5 with a digit whitelist; look-alike letters
   (O→0, l→1 …) are mapped back to digits. A prediction is accepted only if the combined evidence score is high enough;
   otherwise the plate is `NULL`.

### How CS-AttnNet is built (unrun)
Stream A (chromatic residuals) and Stream B (edge/Hough maps) each go through a small CNN (stride 16 → 14×14 tokens).
Two guided cross-attention blocks exchange information in both directions; the attention logits get a per-key
`log(confidence)` gate (chromatic confidence map for A→B, spatial-reliability map for B→A) and a learnable Gaussian
locality prior. A learnable-query attention pool feeds two heads: character (0–9, A–Z, NULL = 37 classes) and an auxiliary
plate-type head. The guidance formulation is my interpretation of the proposal's wording.

---

## Results shipped in `results/`

All numbers are for the **traditional pipeline** on CPU (1 core), Tesseract 5.3.

**Kaggle plates** (`results/kaggle/`), 280 of 1,400 plates; no tuning was done on them:

| Subset | n | Traditional pipeline | Raw Tesseract |
|---|---|---|---|
| Dev run | 40 | 95.0% | 2.5% |
| Held-out run (different plates) | 240 | **88.8%** | 2.9% |
| Combined | 280 | 89.6% | – |

By digit (held-out run): 2, 3, 5 → 100%; 7 → 95.8%; 4, 6 → 91.7%; 1, 8 → 83.3%; 0 → 79.2%; **9 → 62.5%**. 9 of 240 plates were
answered `NULL`. Median latency 2.45 s per plate. In this dataset theme and type are confounded
(theme 1→type 1, 2→2, 3→3, 4→3), so they cannot be analysed separately.

**Synthetic benchmark** (`results/synthetic/`): all clean 77.1% (n=70; single digits 75%, two-digit 70%, Null plates
100%) vs 0% for raw Tesseract. Robustness on 10 digit plates: clean 70%, illuminant shift 80%, noise 70%, JPEG 80%,
2× downsample 90%. With 10 plates per condition, one plate is 10 points. Thresholds were tuned on this generator, so these
numbers are optimistic.

**Feature linear probe** (`results/advanced/linear_probe.txt`; 16×16 inputs, font-grouped 5-fold CV, chance 9%):

| Input | Accuracy |
|---|---|
| Raw RGB | 39.0% |
| **Stream A (chromatic)** | **67.4%** |
| Stream B (spatial) | 20.7% |
| A + B | 45.4% |

Stream A carries the glyph; Stream B adds almost nothing on these synthetic plates. Also: re-rendered Null plates allow a
shortcut (Stream B flags *any* redrawn plate as Null), so the cache includes "redrawn-real" control plates with true digit
labels. Keep them in training.

`results/traditional_pipeline_figure1_debug.png` shows every stage of the traditional pipeline on the proposal's Figure 1
plate (reads "0"). `results/advanced/features_*.png` show the Stream A/B channels.

---

## Known limitations
- Traditional pipeline is weakest on "9" and "8" (loops merged by the morphological closing, ragged skeletons) and
  sometimes reads a wide "0" as "00". Fixing these would be tuning on the test set, so it was left alone; use a fresh sample
  (`--seed 2 --exclude results/kaggle/test_rows.csv`) if you change the code.
- Everything is single-digit except the synthetic two-digit plates; Kaggle plates are synthetic, so none of this says how well
  the methods do on real clinical plates.
- Kaggle has 3 plate types (not the proposal's 4 categories), so the auxiliary head has 3 outputs. The 26 letter outputs are
  never trained on this dataset. Null plates are synthetic.
- CS-AttnNet settings (learning rates, 30 epochs, 2× Null-class weight, augmentations) are untuned defaults.
- `vit_b16` downloads ImageNet weights on first use; offline it falls back to random initialisation with a printed warning.
- ResNet-50 / ViT-B/16 at 224×224 need a GPU (hours per fold on CPU).

## Troubleshooting
- `TesseractNotFoundError`: install the Tesseract binary (see Setup) or set `pytesseract.pytesseract.tesseract_cmd`.
- `No discs found`: the image is not a dot-pattern plate on a plain background.
- Empty `data/`: see "Where to put the dataset" above.
