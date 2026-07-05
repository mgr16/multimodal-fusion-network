from typing import Optional
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import HeatmapTransforms


class MultimodalDataset(Dataset):
    """Dataset sobre un frame de modelo ya preprocesado.

    `df` debe ser la salida de `build_model_frame` (features numéricas YA
    escaladas + columnas categóricas indexadas + heatmap_filename [+ target]).
    Las transforms se construyen fuera con su flag train/eval explícito.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transforms: HeatmapTransforms,
        heatmaps_dir: str,
        features_num: list,
        cat_idx_cols: list,
        target_col: Optional[str] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.tfm = transforms
        self.hm_dir = heatmaps_dir
        self.features_num = list(features_num)
        self.cat_idx_cols = list(cat_idx_cols)
        self.target_col = target_col
        missing = [c for c in self.features_num + self.cat_idx_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Columnas ausentes en el frame de modelo: {missing}")
        self._x_num = self.df[self.features_num].to_numpy(dtype="float32").copy()
        self._x_cat = {c: self.df[c].to_numpy(dtype="int64") for c in self.cat_idx_cols}
        if self.target_col is not None and self.target_col in self.df.columns:
            self._y = self.df[self.target_col].to_numpy(dtype="float32")
        else:
            self._y = np.zeros(len(self.df), dtype="float32")

    def _load_heatmap(self, fname: str) -> np.ndarray:
        p_npy = os.path.join(self.hm_dir, fname.replace(".jpg", ".npy"))
        p_jpg = os.path.join(self.hm_dir, fname)
        if os.path.exists(p_npy):
            return np.array(np.load(p_npy, mmap_mode="r"))
        if os.path.exists(p_jpg):
            import cv2
            img = cv2.imread(p_jpg, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Heatmap ilegible: {p_jpg}")
            return img
        raise FileNotFoundError(f"Heatmap no encontrado: {fname}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        hm = self._load_heatmap(self.df.at[idx, "heatmap_filename"])
        hm = self.tfm(hm)[None, ...]  # (1, H, W)
        return {
            "img": torch.from_numpy(hm),
            "tab": torch.from_numpy(self._x_num[idx]),
            "cats": {c.replace("__idx", ""): int(self._x_cat[c][idx]) for c in self.cat_idx_cols},
            "y": torch.tensor(self._y[idx]),
        }


def build_model_frame(df: pd.DataFrame, X: pd.DataFrame, heatmap_col: str = "heatmap_filename",
                      target_col: Optional[str] = None) -> pd.DataFrame:
    """Une la salida del preprocesador con las columnas de paso necesarias.

    Evita el join contra el dataframe original completo: allí las columnas
    escaladas colisionaban con las crudas y el modelo acababa recibiendo los
    valores sin escalar.
    """
    passthrough = [heatmap_col]
    if target_col is not None and target_col in df.columns:
        passthrough.append(target_col)
    overlap = set(passthrough) & set(X.columns)
    if overlap:
        raise ValueError(f"Colisión de columnas entre passthrough y features: {sorted(overlap)}")
    return pd.concat([df[passthrough], X], axis=1)
