"""Métricas OOF honestas para CV (repetido) con selección de umbral sin fuga."""

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

THRESH_GRID = np.linspace(0.05, 0.95, 181)


def find_best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in THRESH_GRID:
        f1 = f1_score(y, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def lofo_f1(df: pd.DataFrame) -> float:
    """F1 con umbral leave-one-fold-out: el umbral de cada fold se elige
    con las predicciones OOF de los DEMÁS folds. Evita optimizar el umbral
    sobre los mismos datos donde se mide."""
    preds = np.zeros(len(df), dtype=int)
    for fold in df["fold"].unique():
        mask = df["fold"] == fold
        rest = df[~mask]
        t = find_best_threshold(rest["Target"].values, rest["oof_proba"].values)
        preds[mask.values] = (df.loc[mask, "oof_proba"].values >= t).astype(int)
    return float(f1_score(df["Target"].values, preds, zero_division=0))


def oof_metrics(df: pd.DataFrame, threshold: float = 0.5) -> Dict[str, float]:
    """Métricas de una pasada OOF completa (un repeat)."""
    y = df["Target"].astype(int).values
    p = df["oof_proba"].values
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "f1_at_0.5": float(f1_score(y, pred, zero_division=0)),
        "accuracy_at_0.5": float(accuracy_score(y, pred)),
        "f1_lofo_threshold": lofo_f1(df),
        "n": int(len(df)),
    }


def summarize_oof(oof: pd.DataFrame) -> Dict:
    """Agrega métricas por repeat -> media ± std. `oof` necesita columnas
    Target, oof_proba, fold y opcionalmente repeat."""
    if "repeat" not in oof.columns:
        oof = oof.assign(repeat=0)
    per_repeat = []
    for r, df_r in oof.groupby("repeat"):
        m = oof_metrics(df_r)
        m["repeat"] = int(r)
        per_repeat.append(m)

    keys = [k for k in per_repeat[0] if k not in ("repeat", "n")]
    mean = {k: float(np.mean([m[k] for m in per_repeat])) for k in keys}
    std = {k: float(np.std([m[k] for m in per_repeat])) for k in keys}
    return {
        "n_repeats": len(per_repeat),
        "n_samples": int(per_repeat[0]["n"]),
        "mean": mean,
        "std": std,
        "per_repeat": per_repeat,
    }
