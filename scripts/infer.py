#!/usr/bin/env python3
# scripts/infer.py — Inferencia por ensemble de folds con el MISMO camino de
# preprocesado que el entrenamiento (preprocessor.pkl + stats por fold).

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.data.datasets import MultimodalDataset, build_model_frame
from src.data.tabular import TabularPreprocessor
from src.data.transforms import HeatmapTransforms
from src.models.fusion import FusionModel
from src.train.fold_runner import HEATMAP_COL, predict_loader
from src.utils.device import resolve_device


def require(path: str, what: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No se encontró {what}: {path}. ¿Ejecutaste scripts/train.py?")
    return path


def resolve_threshold(args, cfg: Config) -> float:
    if args.threshold is not None:
        return float(args.threshold)
    p = os.path.join(cfg.paths.artifacts_dir, "threshold_global.txt")
    if os.path.exists(p):
        with open(p) as f:
            return float(f.read().strip())
    return float(cfg.threshold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--csv", required=True, help="CSV de entrada para inferencia")
    ap.add_argument("--out", default="preds.csv", help="CSV de salida con probabilidades")
    ap.add_argument("--use_threshold", action="store_true",
                    help="Añade columna 'pred' usando el umbral global (o --threshold)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Umbral explícito (tiene prioridad sobre el global)")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    device = resolve_device(cfg.training.device)

    df = pd.read_csv(args.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")
    needed = list(cfg.features.numeric) + list(cfg.features.categorical) + [HEATMAP_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV de inferencia: {missing}")

    folds_root = cfg.paths.artifacts_dir
    fold_dirs = sorted(
        os.path.join(folds_root, d) for d in os.listdir(folds_root)
        if d.startswith("fold_") and os.path.isdir(os.path.join(folds_root, d)))
    if not fold_dirs:
        raise FileNotFoundError(f"No hay directorios fold_* en {folds_root}.")

    probs_folds = []
    for fold_dir in fold_dirs:
        with open(require(os.path.join(fold_dir, "features.json"), "features.json")) as f:
            meta = json.load(f)
        tab = TabularPreprocessor.load(
            require(os.path.join(fold_dir, "preprocessor.pkl"), "preprocessor.pkl"))

        X, emb_cards = tab.transform(df)
        df_model = build_model_frame(df, X)

        tfm = HeatmapTransforms.from_config(
            cfg.image.as_dict(), train=False,
            mean=meta.get("heatmap_mean"), std=meta.get("heatmap_std"))
        ds = MultimodalDataset(df_model, tfm, cfg.paths.heatmaps_dir,
                               tab.numeric, tab.cat_idx_cols, target_col=None)
        dl = DataLoader(ds, batch_size=cfg.training.batch_size, shuffle=False,
                        num_workers=0 if device == "mps" else 2,
                        pin_memory=(device == "cuda"))

        model = FusionModel(num_features=len(tab.numeric),
                            emb_cardinalities=emb_cards,
                            dropout=0.0,
                            backbone=meta.get("backbone", cfg.training.backbone),
                            pretrained=False,
                            mode=meta.get("mode", "fusion")).to(device)
        state = torch.load(require(os.path.join(fold_dir, "best_model.pth"), "best_model.pth"),
                           map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)

        probs, _ = predict_loader(model, dl, device)
        probs_folds.append(probs)

    probs = np.mean(np.stack(probs_folds, axis=0), axis=0)

    out = df.copy()
    out["proba"] = probs
    if args.use_threshold:
        thr = resolve_threshold(args, cfg)
        out["pred"] = (out["proba"] >= thr).astype(int)
        print(f"Umbral aplicado: {thr:.3f}")

    out.to_csv(args.out, index=False)
    print(f"[OK] Inferencia escrita en: {args.out}")


if __name__ == "__main__":
    main()
