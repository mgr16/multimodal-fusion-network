import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, List

# Estadísticas de volumen para las que se AÑADE una tasa por-90 (si existe "90s").
PER90_COLS = ["Gls", "Ass", "xG", "npxG", "xAG", "npxG+xAG", "PrgC", "PrgP", "PrgR"]


class TabularPreprocessor:
    """
    - Ingeniería de features con semántica consistente:
        * ratios calculados sobre TOTALES crudos (Gls/xG, PrgP/PrgC),
        * tasas por-90 AÑADIDAS como columnas nuevas (<col>_per90), sin
          destruir los totales: el modelo conserva señal de volumen y de ritmo.
    - Escala numéricas con StandardScaler (ajustado solo con train).
    - Categóricas con índices enteros, reservando 0 para UNK (desconocido).
    """

    def __init__(self, numeric: List[str], categorical: List[str]):
        self.numeric_base = list(numeric)
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.scaler = StandardScaler()
        self.cat_maps: Dict[str, Dict[str, int]] = {}
        self.engineered_features: List[str] = []

    def _engineer_features(self, df: pd.DataFrame, update_numeric: bool = False) -> pd.DataFrame:
        df = df.copy()

        # 1) Ratios desde totales crudos
        engineered = []
        if "Gls" in df.columns and "xG" in df.columns:
            df["Gls_xG_ratio"] = (df["Gls"] / df["xG"].replace(0, np.nan)).fillna(0.0)
            engineered.append("Gls_xG_ratio")
        if "PrgP" in df.columns and "PrgC" in df.columns:
            df["PrgP_PrgC_ratio"] = (df["PrgP"] / df["PrgC"].replace(0, np.nan)).fillna(0.0)
            engineered.append("PrgP_PrgC_ratio")

        # 2) Tasas por-90 como columnas NUEVAS (los totales se conservan)
        if "90s" in df.columns:
            denom = df["90s"].replace(0, np.nan)
            for col in PER90_COLS:
                if col in df.columns:
                    new_col = f"{col}_per90"
                    df[new_col] = (df[col] / denom).fillna(0.0)
                    engineered.append(new_col)

        df = df.replace([np.inf, -np.inf], 0.0)

        if update_numeric:
            self.engineered_features = engineered
            self.numeric = list(self.numeric_base) + engineered
        return df

    def fit(self, df: pd.DataFrame) -> None:
        # Ajusta scaler SOLO con train (hazlo por fold).
        df_eng = self._engineer_features(df, update_numeric=True)
        self.scaler.fit(df_eng[self.numeric].astype(float))

        # Mapas con UNK=0 y categorías a partir de 1
        for col in self.categorical:
            uniques = sorted(df[col].dropna().astype(str).unique())
            mapping = {"__UNK__": 0}
            for i, v in enumerate(uniques, start=1):
                mapping[v] = i
            self.cat_maps[col] = mapping

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        df_eng = self._engineer_features(df, update_numeric=False)
        X = pd.DataFrame(
            self.scaler.transform(df_eng[self.numeric].astype(float)),
            columns=self.numeric,
            index=df.index,
        )
        for col in self.categorical:
            mapping = self.cat_maps[col]
            X[col + "__idx"] = df[col].astype(str).map(mapping).fillna(0).astype(int)

        emb_cards = {k: max(m.values()) + 1 for k, m in self.cat_maps.items()}
        return X, emb_cards

    @property
    def cat_idx_cols(self) -> List[str]:
        return [c + "__idx" for c in self.categorical]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "TabularPreprocessor":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, TabularPreprocessor):
            raise TypeError(f"El artefacto {path} no es un TabularPreprocessor")
        return obj
