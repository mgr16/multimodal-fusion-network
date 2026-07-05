#!/usr/bin/env python3
# scripts/gradcam.py — Visualiza qué zonas del heatmap posicional mira la CNN.
# Usa el modelo del fold 0 y muestra los casos más confiados de cada clase.

import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import Config
from src.data.datasets import MultimodalDataset, build_model_frame
from src.data.tabular import TabularPreprocessor
from src.data.transforms import HeatmapTransforms
from src.interpretation.gradcam import GradCAM
from src.models.fusion import FusionModel
from src.train.fold_runner import HEATMAP_COL, TARGET_COL
from src.utils.device import resolve_device

INK = "#333639"       # texto principal (neutro, nunca color de serie)
INK_MUTED = "#70757a"


def player_label(fname: str) -> str:
    stem = re.sub(r"\.(npy|jpg)$", "", fname)
    stem = re.sub(r"^mapa_calor\d*_?", "", stem)
    return stem.replace("_", " ").strip().title() or "(sin nombre)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n", type=int, default=8, help="Nº de jugadores (mitad por clase)")
    ap.add_argument("--out", default="reports/figures/gradcam.png")
    ap.add_argument("--device", default=None, help="Fuerza el device (p.ej. cpu)")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    device = resolve_device(args.device or cfg.training.device)
    fold_dir = os.path.join(cfg.paths.artifacts_dir, f"fold_{args.fold}")

    with open(os.path.join(fold_dir, "features.json")) as f:
        meta = json.load(f)
    tab = TabularPreprocessor.load(os.path.join(fold_dir, "preprocessor.pkl"))

    df = pd.read_csv(cfg.paths.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")
    X, emb_cards = tab.transform(df)
    frame = build_model_frame(df, X, target_col=TARGET_COL)

    tfm = HeatmapTransforms.from_config(cfg.image.as_dict(), train=False,
                                        mean=meta["heatmap_mean"], std=meta["heatmap_std"])
    ds = MultimodalDataset(frame, tfm, cfg.paths.heatmaps_dir,
                           tab.numeric, tab.cat_idx_cols, TARGET_COL)

    model = FusionModel(num_features=len(tab.numeric), emb_cardinalities=emb_cards,
                        dropout=0.0, backbone=meta.get("backbone", "resnet18"),
                        pretrained=False, mode=meta.get("mode", "fusion")).to(device)
    state = torch.load(os.path.join(fold_dir, "best_model.pth"),
                       map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    # Solo jugadores de VALIDACIÓN de este fold (out-of-sample para el modelo):
    # se recuperan del OOF del repeat 0 si existe.
    oof_path = os.path.join(cfg.paths.reports_dir, "oof.csv")
    candidates = np.arange(len(ds))
    if os.path.exists(oof_path):
        oof = pd.read_csv(oof_path)
        val_index = set(oof[(oof["repeat"] == 0) & (oof["fold"] == args.fold)]["index"])
        candidates = np.array([i for i, orig in enumerate(frame.index) if orig in val_index])
        if len(candidates) == 0:
            candidates = np.arange(len(ds))

    with torch.no_grad():
        probs = np.full(len(ds), np.nan)
        for i in candidates:
            b = ds[int(i)]
            p = torch.sigmoid(model(b["img"][None].to(device),
                                    b["tab"][None].to(device),
                                    {k: torch.tensor([v]).to(device) for k, v in b["cats"].items()}))
            probs[int(i)] = float(p)

    half = args.n // 2
    order = candidates[np.argsort(-probs[candidates])]
    idx_pos = order[:half]                        # más confiados hacia clase 1
    idx_neg = order[::-1][:half]                  # más confiados hacia clase 0

    cam_engine = GradCAM(model)
    cols = half
    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 6.6), dpi=150,
                             layout="constrained")
    fig.patch.set_facecolor("white")

    for ax_row, indices, row_label in ((np.atleast_1d(axes[0]), idx_pos, "Más confiados\nclase 1"),
                                       (np.atleast_1d(axes[1]), idx_neg, "Más confiados\nclase 0")):
        ax_row[0].set_ylabel(row_label, fontsize=8, color=INK_MUTED)
        for ax, i in zip(ax_row, indices):
            b = ds[int(i)]
            img = b["img"][None].to(device)
            cats = {k: torch.tensor([v]).to(device) for k, v in b["cats"].items()}
            cam = cam_engine(img, b["tab"][None].to(device), cats)[0]

            base = np.load(os.path.join(cfg.paths.heatmaps_dir,
                                        frame.iloc[int(i)][HEATMAP_COL].replace(".jpg", ".npy")))
            ax.imshow(base, cmap="gray_r", interpolation="nearest")
            ax.imshow(cam, cmap="Reds", alpha=0.45, interpolation="bilinear")
            name = player_label(frame.iloc[int(i)][HEATMAP_COL])
            truth = int(frame.iloc[int(i)][TARGET_COL])
            ax.set_title(f"{name}\np={probs[int(i)]:.2f} · real={truth}",
                         fontsize=8, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

    cam_engine.remove()
    fig.suptitle("Grad-CAM sobre heatmaps posicionales — jugadores de validación del fold "
                 f"{args.fold}\n(gris: ocupación del jugador · rojo: evidencia de la CNN hacia clase 1)",
                 fontsize=10, color=INK)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"[OK] Grad-CAM guardado en {args.out}")


if __name__ == "__main__":
    main()
