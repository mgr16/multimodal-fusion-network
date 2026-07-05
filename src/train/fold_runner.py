"""Entrenamiento de un fold: única fuente de verdad para train, ablations y optuna.

Garantías que centraliza este módulo (antes rotas por duplicación):
- El modelo recibe SIEMPRE las features escaladas del preprocesador
  (build_model_frame evita la colisión de nombres del join antiguo).
- Validación usa transforms deterministas (train=False).
- Las stats de normalización del heatmap se calculan SOLO con el split de train.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.data.datasets import MultimodalDataset, build_model_frame
from src.data.tabular import TabularPreprocessor
from src.data.transforms import HeatmapTransforms
from src.models.fusion import FusionModel
from src.train.losses import build_loss
from src.train.trainer import Trainer, TrainerConfig

TARGET_COL = "Target"
HEATMAP_COL = "heatmap_filename"


@dataclass
class FoldResult:
    probs: np.ndarray        # probabilidades de validación (mejor estado, eval determinista)
    ys: np.ndarray
    index: np.ndarray        # índice original de las filas de validación
    threshold: float         # umbral F1-óptimo del fold (informativo)
    best_epoch: int


def compute_heatmap_stats(df: pd.DataFrame, hm_dir: str, size: int) -> Tuple[float, float]:
    """Media/std de los heatmaps del split dado (vectorizado, sin fuga train->val)."""
    total, total_sq, n = 0.0, 0.0, 0
    for fname in df[HEATMAP_COL].astype(str):
        p = os.path.join(hm_dir, fname.replace(".jpg", ".npy"))
        if os.path.exists(p):
            arr = np.array(np.load(p, mmap_mode="r"), dtype=np.float32)
        else:
            img = cv2.imread(os.path.join(hm_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            arr = img.astype(np.float32)
        if arr.shape[:2] != (size, size):
            arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
        total += float(arr.sum())
        total_sq += float((arr.astype(np.float64) ** 2).sum())
        n += arr.size
    if n == 0:
        return None, None
    mean = total / n
    var = max(total_sq / n - mean ** 2, 0.0)
    return float(mean), float(np.sqrt(var))


def make_loaders(cfg: Config, df_tr_model: pd.DataFrame, df_va_model: pd.DataFrame,
                 numeric_features, cat_idx_cols, hm_stats: Tuple[float, float],
                 device: str, seed: int):
    tfm_train = HeatmapTransforms.from_config(cfg.image.as_dict(), train=True,
                                              mean=hm_stats[0], std=hm_stats[1])
    tfm_eval = HeatmapTransforms.from_config(cfg.image.as_dict(), train=False,
                                             mean=hm_stats[0], std=hm_stats[1])
    ds_tr = MultimodalDataset(df_tr_model, tfm_train, cfg.paths.heatmaps_dir,
                              numeric_features, cat_idx_cols, TARGET_COL)
    ds_va = MultimodalDataset(df_va_model, tfm_eval, cfg.paths.heatmaps_dir,
                              numeric_features, cat_idx_cols, TARGET_COL)

    nw = 0 if device == "mps" else 2
    pin = (device == "cuda")
    g = torch.Generator()
    g.manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.training.batch_size, shuffle=True,
                       num_workers=nw, pin_memory=pin,
                       persistent_workers=nw > 0, generator=g)
    dl_va = DataLoader(ds_va, batch_size=cfg.training.batch_size, shuffle=False,
                       num_workers=nw, pin_memory=pin,
                       persistent_workers=nw > 0)
    return dl_tr, dl_va


def resolve_pos_weight(loss_cfg, y_train: np.ndarray) -> Optional[float]:
    pw = getattr(loss_cfg, "pos_weight", None)
    if pw is None:
        return None
    if isinstance(pw, str):
        if pw.lower() == "auto":
            pos = int((y_train == 1).sum())
            neg = int((y_train == 0).sum())
            return neg / max(pos, 1)
        return None
    return float(pw)


def run_fold(cfg: Config, df_tr: pd.DataFrame, df_va: pd.DataFrame, device: str,
             fold: int = 0, mode: str = "fusion", seed: Optional[int] = None,
             fold_dir: Optional[str] = None, log_dir: Optional[str] = None,
             run_name: Optional[str] = None) -> FoldResult:
    seed = cfg.seed if seed is None else seed

    # ---- Preprocesado tabular por fold (sin fuga) ----
    tab = TabularPreprocessor(cfg.features.numeric, cfg.features.categorical)
    tab.fit(df_tr)
    X_tr, emb_cards = tab.transform(df_tr)
    X_va, _ = tab.transform(df_va)
    numeric_features = tab.numeric
    cat_idx_cols = tab.cat_idx_cols

    df_tr_model = build_model_frame(df_tr, X_tr, target_col=TARGET_COL)
    df_va_model = build_model_frame(df_va, X_va, target_col=TARGET_COL)

    # ---- Stats de heatmap SOLO con train ----
    hm_stats = compute_heatmap_stats(df_tr, cfg.paths.heatmaps_dir, cfg.image.size)

    dl_tr, dl_va = make_loaders(cfg, df_tr_model, df_va_model, numeric_features,
                                cat_idx_cols, hm_stats, device, seed + fold)

    # ---- Modelo, pérdida, optimizador ----
    model = FusionModel(num_features=len(numeric_features),
                        emb_cardinalities=emb_cards,
                        dropout=cfg.training.dropout,
                        backbone=cfg.training.backbone,
                        pretrained=cfg.training.pretrained,
                        mode=mode)
    if cfg.training.compile and hasattr(torch, "compile") and device == "cuda":
        model = torch.compile(model)
    model = model.to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr,
                              weight_decay=cfg.training.weight_decay)

    scheduler = None
    if cfg.training.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optim, max_lr=cfg.training.lr,
            steps_per_epoch=len(dl_tr), epochs=cfg.training.epochs)
    elif cfg.training.scheduler == "reduce_on_plateau":
        plateau_mode = "min" if cfg.training.monitor == "val_loss" else "max"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode=plateau_mode, factor=0.5, patience=3)

    pos_weight = resolve_pos_weight(cfg.loss, df_tr[TARGET_COL].values)
    loss_fn = build_loss(cfg.loss, pos_weight=pos_weight, device=device)

    trainer = Trainer(
        model=model,
        optimizer=optim,
        loss_fn=loss_fn,
        cfg=TrainerConfig(
            epochs=cfg.training.epochs,
            device=device,
            amp=cfg.training.amp and device == "cuda",
            clip_grad_norm=cfg.training.clip_grad_norm,
            mixup_alpha=(cfg.image.augment or {}).get("mixup_alpha", 0.0),
            early_stopping_patience=cfg.training.early_stopping_patience,
            monitor=cfg.training.monitor,
            log_dir=log_dir,
            use_wandb=bool(os.environ.get("WANDB_PROJECT")),
            use_mlflow=bool(os.environ.get("MLFLOW_TRACKING_URI")),
        ),
        scheduler=scheduler,
        run_name=run_name or f"fold_{fold}",
    )

    result = trainer.fit(dl_tr, dl_va)
    best_state = result.get("best_state")
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ---- Probs de validación con el mejor estado (eval determinista) ----
    model.load_state_dict(best_state)
    model.eval()
    probs, ys = predict_loader(model, dl_va, device)

    # Umbral F1-óptimo del fold (informativo; el despliegue usa el global OOF)
    from sklearn.metrics import f1_score
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.1, 0.9, 33):
        f1 = f1_score(ys, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)

    # ---- Artefactos ----
    if fold_dir is not None:
        os.makedirs(fold_dir, exist_ok=True)
        tab.save(os.path.join(fold_dir, "preprocessor.pkl"))
        torch.save(best_state, os.path.join(fold_dir, "best_model.pth"))
        with open(os.path.join(fold_dir, "features.json"), "w") as f:
            json.dump({
                "numeric": numeric_features,
                "categorical": cfg.features.categorical,
                "target": TARGET_COL,
                "mode": mode,
                "backbone": cfg.training.backbone,
                "emb_cardinalities": emb_cards,
                "heatmap_mean": hm_stats[0],
                "heatmap_std": hm_stats[1],
                "image_size": cfg.image.size,
                "threshold_fold": best_t,
            }, f, indent=2)

    return FoldResult(probs=probs, ys=ys, index=df_va.index.values,
                      threshold=best_t, best_epoch=result.get("best_epoch", -1))


@torch.no_grad()
def predict_loader(model: torch.nn.Module, loader: DataLoader, device: str):
    model.eval()
    probs_all, ys_all = [], []
    for batch in loader:
        img = batch["img"].to(device)
        tab = batch["tab"].to(device).float()
        cats = batch.get("cats", {})
        cats_dict = {k: v.to(device).long() for k, v in cats.items()} if isinstance(cats, dict) else {}
        logits = model(img, tab, cats_dict)
        probs_all.append(torch.sigmoid(logits).cpu().numpy())
        ys_all.append(batch["y"].numpy())
    return np.concatenate(probs_all), np.concatenate(ys_all)
