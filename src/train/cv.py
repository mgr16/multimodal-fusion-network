"""Validación cruzada (repetida) sobre run_fold — compartida por train y ablations."""

import os
from typing import Optional

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.config import Config
from src.train.fold_runner import TARGET_COL, run_fold
from src.utils.seeding import set_seed


def make_splitter(cfg: Config, df: pd.DataFrame, seed: int):
    groups = None
    if cfg.use_group_kfold and "player_id" in df.columns:
        groups = df["player_id"].values
        kf = StratifiedGroupKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
    else:
        kf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
    return kf, groups


def run_repeated_cv(cfg: Config, df: pd.DataFrame, device: str, mode: str = "fusion",
                    repeats: int = 1, artifacts_dir: Optional[str] = None,
                    verbose: bool = True) -> pd.DataFrame:
    """Ejecuta KFold `repeats` veces con seeds distintas y devuelve el OOF.

    Si `artifacts_dir` se indica, los artefactos por fold se guardan SOLO en el
    repeat 0 (son los modelos de despliegue del ensemble).
    """
    oof_rows = []
    for r in range(repeats):
        seed_r = cfg.seed + r
        set_seed(seed_r)
        kf, groups = make_splitter(cfg, df, seed_r)

        for fold, (tr, va) in enumerate(kf.split(df, df[TARGET_COL].values, groups)):
            df_tr, df_va = df.iloc[tr].copy(), df.iloc[va].copy()
            fold_dir = None
            log_dir = None
            if artifacts_dir is not None and r == 0:
                fold_dir = os.path.join(artifacts_dir, f"fold_{fold}")
                log_dir = os.path.join(fold_dir, "tensorboard")

            res = run_fold(cfg, df_tr, df_va, device, fold=fold, mode=mode,
                           seed=seed_r, fold_dir=fold_dir, log_dir=log_dir,
                           run_name=f"{mode}_r{r}_fold{fold}")

            oof_rows.append(pd.DataFrame({
                "index": res.index,
                "Target": df_va[TARGET_COL].values.astype(int),
                "oof_proba": res.probs,
                "fold": fold,
                "repeat": r,
            }))
            if verbose:
                print(f"[{mode} | repeat {r} | fold {fold}] mejor época: {res.best_epoch} | "
                      f"umbral fold: {res.threshold:.3f}", flush=True)

    return pd.concat(oof_rows, axis=0).sort_values(["repeat", "index"]).reset_index(drop=True)
