# POSAS — Multimodal football player classification

Binary classification of football players (`Target` ∈ {0, 1}) from two modalities:

- **Positional heatmaps**: 64×64 grayscale occupancy maps (`data/processed/heat_maps/*.npy`), one per player.
- **Season statistics**: FBref-style tabular features (minutes, goals, xG, progressive actions, …) in `data/processed/players.csv`.

The dataset contains **140 players** (81 negative / 59 positive).

> **TODO (dataset owner):** document the exact criterion that defines `Target`.
> Every downstream conclusion depends on it.

## Honest results (out-of-fold, 5×5 repeated stratified CV)

All metrics are **OOF** (each prediction comes from a model that never saw that
player), aggregated over 5 repeats with different seeds (mean ± std). Thresholded
metrics use a **leave-one-fold-out threshold** (tuned on the other folds' OOF
predictions, never on the fold being scored).

| Model | ROC-AUC | PR-AUC | F1 (LOFO thr.) |
|---|---|---|---|
| **Logistic regression (tabular only)** | **0.888 ± 0.014** | 0.893 | 0.758 |
| Tabular NN (MLP + embeddings) | 0.850 ± 0.025 | 0.841 | 0.745 |
| HistGradientBoosting (tabular only) | 0.821 ± 0.011 | 0.817 | 0.690 |
| Fusion NN (CNN + tabular, gated) | 0.749 ± 0.050 | 0.701 | 0.609 |
| Image NN (CNN only) | 0.746 ± 0.043 | 0.686 | 0.664 |

**Takeaways at n = 140:**

1. The signal is predominantly **tabular**. A plain logistic regression on the
   scaled features is the best model and should be the reference.
2. The heatmaps carry real signal on their own (AUC 0.75 ≫ 0.5 chance), but the
   gated fusion fails to combine modalities: it performs like the image branch
   alone and clearly below its own tabular branch (0.75 vs 0.85).
3. If the multimodal direction matters, the way forward is **more data** and/or
   a simpler combination (e.g., stacking the CNN's OOF probability as one extra
   feature into the logistic model) — not a bigger end-to-end network.

`reports/figures/gradcam.png` shows what the CNN attends to
(`scripts/gradcam.py`, computed on validation players only).

### A note on the old metrics (pre-overhaul)

Metrics committed before 2026-07 (ROC-AUC ≈ 0.87 for the fusion model) were
**not valid**: the pipeline applied random augmentation during validation and
inference, silently fed the network unscaled features (a column-name collision
bypassed the `StandardScaler`), used a focal loss that broke under label
smoothing/mixup, and evaluated on training data for the "global" reports. All
four issues are fixed; the numbers above are the trustworthy baseline.

## Setup

Python ≥ 3.10. On Apple Silicon, training uses MPS automatically when available.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

All commands run from the repo root with `PYTHONPATH=.`.

```bash
# 1) Audit the dataset (columns, target balance, missing/corrupt heatmaps)
PYTHONPATH=. python scripts/prepare_data.py --cfg config/config.yaml

# 2) Train (5-fold CV; --repeats N for repeated CV; artifacts from repeat 0)
PYTHONPATH=. python scripts/train.py --cfg config/config.yaml --repeats 5

# 3) Ablations: tabular-only / image-only / fusion under the same protocol
PYTHONPATH=. python scripts/ablations.py --cfg config/config.yaml --repeats 5 --mode all

# 4) Classical tabular baselines (logistic regression + gradient boosting)
PYTHONPATH=. python scripts/baseline_tabular.py --cfg config/config.yaml --repeats 5

# 5) Inference on a CSV (fold ensemble; deterministic)
PYTHONPATH=. python scripts/infer.py --cfg config/config.yaml \
  --csv data/processed/players.csv --out reports/preds.csv --use_threshold

# 6) Evaluate a predictions CSV against its Target column
PYTHONPATH=. python scripts/eval_preds.py --preds reports/preds.csv \
  --out_json reports/metrics_preds.json

# 7) Grad-CAM on validation players of a fold
PYTHONPATH=. python scripts/gradcam.py --cfg config/config.yaml --fold 0

# 8) Optional: hyperparameter search (pip install optuna)
PYTHONPATH=. python scripts/optuna_search.py --cfg config/config.yaml --trials 20
```

Training outputs:

- `models/fold_k/` — `best_model.pth`, `preprocessor.pkl` (scaler + category
  maps + engineered-feature list), `features.json` (feature names, per-fold
  heatmap normalization stats, backbone, mode).
- `models/threshold_global.txt` — deployment threshold chosen on repeat-0 OOF.
- `reports/oof.csv`, `reports/metrics_oof.json` — OOF predictions and metrics.

## Design decisions that keep the evaluation honest

- **Strict train/eval separation in transforms.** Random augmentation (shift,
  affine, coarse dropout, mixup) applies only during training; validation and
  inference are deterministic.
- **No preprocessing leakage.** The scaler, category maps and heatmap
  normalization stats are fit per fold on the training split only, and the
  exact same serialized preprocessor is used at inference.
- **Feature semantics are consistent.** Ratios (`Gls/xG`, `PrgP/PrgC`) are
  computed on raw totals; per-90 rates are *added* as extra columns
  (`<col>_per90`) instead of overwriting totals.
- **Thresholds are never tuned on the data they score.** Reported F1 uses
  leave-one-fold-out threshold selection; deployment uses the OOF-global one.
- **Mild class imbalance (59/81)** is handled with `BCEWithLogitsLoss(pos_weight)`
  computed per training fold. Focal loss remains available and is now correct
  for soft targets (`loss.type: focal_loss`).

## Project layout

```
config/config.yaml            # main configuration (64px, BCE, ROC-AUC monitoring)
config/experiments/           # alternative configs kept for provenance
data/processed/players.csv    # tabular features + Target + heatmap filename
data/processed/heat_maps/     # 64×64 .npy heatmaps
scripts/                      # train / infer / ablations / baseline / eval / gradcam / audit
src/config.py                 # typed config loader
src/data/                     # preprocessor, transforms, dataset
src/models/                   # CNN backbone, tabular MLP, gated fusion (3 modes)
src/train/                    # fold runner, repeated CV, engine, trainer, losses
src/eval/                     # OOF metrics with LOFO thresholding
src/interpretation/           # Grad-CAM
tests/                        # pytest suite (runs in CI)
```

## Tests

```bash
PYTHONPATH=. pytest tests/ -q
```

The suite includes regression tests for every bug fixed in the 2026-07 overhaul
(eval-time augmentation, scaler bypass, focal loss with soft targets, train/serve
normalization skew). CI runs on every push (`.github/workflows/ci.yml`).

## Data & artifact versioning

The dataset (~3 MB) is versioned intentionally so results are reproducible from
a clean clone. Trained weights are **not** versioned (`models/` is gitignored);
regenerate them with `scripts/train.py`. Note: weights committed before the
overhaul still exist in git history — run `git filter-repo` if you want to slim
the repository.

## License

MIT — see `LICENSE`.
