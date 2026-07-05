#!/usr/bin/env python3
# scripts/baseline_tabular.py — Baselines clásicos SOLO tabulares con el mismo
# CV repetido y el mismo preprocesador que el modelo profundo. Si el deep
# multimodal no supera esto, la CNN no está aportando.

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.config import Config
from src.data.tabular import TabularPreprocessor
from src.eval.evaluate import summarize_oof
from src.train.cv import make_splitter
from src.train.fold_runner import TARGET_COL
from src.utils.seeding import set_seed


def build_models(seed: int):
    return {
        "logreg": LogisticRegression(max_iter=5000, C=1.0, random_state=seed),
        "hgb": HistGradientBoostingClassifier(random_state=seed, max_depth=3,
                                              learning_rate=0.05, max_iter=300),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="config/config.yaml")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.cfg)
    df = pd.read_csv(cfg.paths.csv)
    df = df.drop(columns=cfg.features.drop, errors="ignore")

    oof_by_model = {name: [] for name in build_models(0)}
    for r in range(args.repeats):
        seed_r = cfg.seed + r
        set_seed(seed_r)
        kf, groups = make_splitter(cfg, df, seed_r)
        for fold, (tr, va) in enumerate(kf.split(df, df[TARGET_COL].values, groups)):
            df_tr, df_va = df.iloc[tr], df.iloc[va]
            tab = TabularPreprocessor(cfg.features.numeric, cfg.features.categorical)
            tab.fit(df_tr)
            X_tr, _ = tab.transform(df_tr)
            X_va, _ = tab.transform(df_va)
            y_tr = df_tr[TARGET_COL].values.astype(int)
            y_va = df_va[TARGET_COL].values.astype(int)

            for name, model in build_models(seed_r).items():
                model.fit(X_tr.values, y_tr)
                proba = model.predict_proba(X_va.values)[:, 1]
                oof_by_model[name].append(pd.DataFrame({
                    "index": df_va.index.values,
                    "Target": y_va,
                    "oof_proba": proba,
                    "fold": fold,
                    "repeat": r,
                }))

    results = {}
    for name, rows in oof_by_model.items():
        oof = pd.concat(rows, axis=0)
        results[name] = summarize_oof(oof)
        print(f"\n===== Baseline {name} =====")
        print(json.dumps({"mean": results[name]["mean"], "std": results[name]["std"]}, indent=2))

    os.makedirs(cfg.paths.reports_dir, exist_ok=True)
    out_path = os.path.join(cfg.paths.reports_dir, "baseline_metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Baselines en {out_path}")


if __name__ == "__main__":
    main()
