"""Integridad del dataset versionado (config/config.yaml), no de datos sintéticos.

Estos tests son los que habrían pillado en CI el heatmap huérfano que estuvo
desde el commit inicial: `scripts/prepare_data.py` solo comprobaba
CSV -> disco, nunca disco -> CSV.
"""

import os

import pandas as pd
import pytest

from src.config import Config
from src.train.fold_runner import HEATMAP_COL, TARGET_COL

CFG_PATH = "config/config.yaml"


@pytest.fixture(scope="module")
def real_dataset():
    if not os.path.exists(CFG_PATH):
        pytest.skip(f"No existe {CFG_PATH}")
    cfg = Config.from_yaml(CFG_PATH)
    if not os.path.exists(cfg.paths.csv) or not os.path.isdir(cfg.paths.heatmaps_dir):
        pytest.skip("Dataset no presente en esta copia del repo")
    df = pd.read_csv(cfg.paths.csv)
    on_disk = {f for f in os.listdir(cfg.paths.heatmaps_dir)
               if f.endswith((".npy", ".jpg"))}
    return cfg, df, on_disk


def _resolved(fname: str, hm_dir: str) -> bool:
    return (os.path.exists(os.path.join(hm_dir, fname))
            or os.path.exists(os.path.join(hm_dir, fname.replace(".jpg", ".npy"))))


def test_every_row_has_a_heatmap(real_dataset):
    cfg, df, _ = real_dataset
    missing = [f for f in df[HEATMAP_COL].astype(str)
               if not _resolved(f, cfg.paths.heatmaps_dir)]
    assert missing == [], f"Filas del CSV sin heatmap en disco: {missing}"


def test_no_orphan_heatmaps(real_dataset):
    """Disco -> CSV: ningún .npy puede quedar sin jugador que lo referencie."""
    _, df, on_disk = real_dataset
    referenced = set()
    for fname in df[HEATMAP_COL].astype(str):
        referenced.add(fname)
        referenced.add(fname.replace(".jpg", ".npy"))
    orphans = sorted(on_disk - referenced)
    assert orphans == [], f"Heatmaps en disco sin fila en el CSV: {orphans}"


def test_heatmap_filenames_are_unique(real_dataset):
    _, df, _ = real_dataset
    dupes = df[HEATMAP_COL][df[HEATMAP_COL].duplicated()].tolist()
    assert dupes == [], f"heatmap_filename duplicados: {dupes}"


def test_required_columns_and_binary_target(real_dataset):
    cfg, df, _ = real_dataset
    needed = list(cfg.features.numeric) + list(cfg.features.categorical) + [TARGET_COL, HEATMAP_COL]
    missing_cols = [c for c in needed if c not in df.columns]
    assert missing_cols == [], f"Columnas ausentes: {missing_cols}"
    assert df[needed].isna().sum().sum() == 0, "Hay NaNs en las columnas usadas por el modelo"
    assert set(df[TARGET_COL].unique()) <= {0, 1}, "Target debe ser binario {0, 1}"
    assert df[TARGET_COL].nunique() == 2, "El dataset debe contener ambas clases"
