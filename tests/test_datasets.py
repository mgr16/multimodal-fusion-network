import numpy as np
import pytest

from src.data.datasets import MultimodalDataset, build_model_frame
from src.data.tabular import TabularPreprocessor
from src.data.transforms import HeatmapTransforms


def test_dataset_receives_scaled_features(synth_data):
    """Regresión del bug crítico: el join antiguo hacía que el modelo recibiera
    los valores CRUDOS (sin escalar) por colisión de nombres de columnas."""
    df = synth_data["df"]
    tab = TabularPreprocessor(["Gls", "xG", "PrgP", "PrgC", "90s"], ["Pos"])
    tab.fit(df)
    X, _ = tab.transform(df)
    frame = build_model_frame(df, X, target_col="Target")

    tfm = HeatmapTransforms(size=32, normalize=True, train=False)
    ds = MultimodalDataset(frame, tfm, synth_data["hm_dir"],
                           tab.numeric, tab.cat_idx_cols, "Target")
    item = ds[0]

    expected = X.iloc[0][tab.numeric].values.astype("float32")
    got = item["tab"].numpy()
    assert np.allclose(got, expected), "el dataset no está sirviendo las features escaladas"
    # Un valor crudo jamás debería aparecer (Gls crudo >= 0; escalado tiene media 0)
    assert not np.allclose(got[: len(tab.numeric_base)],
                           df.iloc[0][tab.numeric_base].values.astype("float32"))
    assert item["img"].shape == (1, 32, 32)
    assert item["cats"]["Pos"] == int(X.iloc[0]["Pos__idx"])


def test_build_model_frame_rejects_collisions(synth_data):
    df = synth_data["df"]
    tab = TabularPreprocessor(["Gls", "xG", "PrgP", "PrgC", "90s"], ["Pos"])
    tab.fit(df)
    X, _ = tab.transform(df)
    X_bad = X.copy()
    X_bad["heatmap_filename"] = "x"
    with pytest.raises(ValueError, match="Colisión"):
        build_model_frame(df, X_bad, target_col="Target")
