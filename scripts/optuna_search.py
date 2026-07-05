#!/usr/bin/env python3
# scripts/optuna_search.py — Búsqueda de hiperparámetros sobre el primer fold.
# Requiere: pip install optuna

import argparse
import json
import os

import numpy as np
import pandas as pd
import optuna
from sklearn.metrics import roc_auc_score

from src.config import Config
from src.train.cv import make_splitter
from src.train.fold_runner import TARGET_COL, run_fold
from src.utils.device import resolve_device
from src.utils.seeding import set_seed


def objective(trial: "optuna.Trial", cfg: Config, df: pd.DataFrame, device: str) -> float:
    cfg.training.lr = trial.suggest_float("lr", 1e-5, 5e-3, log=True)
    cfg.training.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    cfg.training.dropout = trial.suggest_float("dropout", 0.3, 0.6)

    set_seed(cfg.seed)
    kf, groups = make_splitter(cfg, df, cfg.seed)
    tr_idx, va_idx = next(iter(kf.split(df, df[TARGET_COL].values, groups)))
    df_tr, df_va = df.iloc[tr_idx].copy(), df.iloc[va_idx].copy()

    res = run_fold(cfg, df_tr, df_va, device, fold=0, seed=cfg.seed,
                   run_name=f"trial_{trial.number}")
    return float(roc_auc_score(res.ys, res.probs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    device = resolve_device(cfg.training.device)
    df = pd.read_csv(cfg.paths.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")

    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: objective(t, cfg, df, device), n_trials=args.trials)

    os.makedirs(cfg.paths.reports_dir, exist_ok=True)
    out_path = os.path.join(cfg.paths.reports_dir, "optuna_best.json")
    with open(out_path, "w") as f:
        json.dump({"best_params": study.best_params, "best_roc_auc": study.best_value}, f, indent=2)
    print("Best params:", study.best_params)
    print("Best ROC-AUC:", study.best_value)


if __name__ == "__main__":
    main()
