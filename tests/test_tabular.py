import numpy as np
import pandas as pd

from src.data.tabular import TabularPreprocessor


def _fit_tab(df):
    tab = TabularPreprocessor(["Gls", "xG", "PrgP", "PrgC", "90s"], ["Pos"])
    tab.fit(df)
    return tab


def test_transform_returns_scaled_features(synth_data):
    df = synth_data["df"]
    tab = _fit_tab(df)
    X, emb_cards = tab.transform(df)

    # Las features escaladas con el scaler del train deben tener ~media 0 y ~std 1
    base = X[tab.numeric_base]
    assert np.allclose(base.mean().values, 0.0, atol=1e-6)
    assert np.allclose(base.std(ddof=0).values, 1.0, atol=1e-6)
    # Y NO deben coincidir con los valores crudos (regresión del bypass del scaler)
    assert not np.allclose(X["Gls"].values, df["Gls"].values)

    assert "Pos__idx" in X.columns
    assert emb_cards["Pos"] == 4  # 3 categorías + UNK


def test_ratio_features_use_raw_totals(synth_data):
    df = synth_data["df"].copy()
    tab = _fit_tab(df)
    eng = tab._engineer_features(df, update_numeric=False)
    expected = (df["Gls"] / df["xG"]).fillna(0.0)
    # El ratio se calcula con TOTALES crudos, no mezcla per-90 con totales
    assert np.allclose(eng["Gls_xG_ratio"].values, expected.values)
    expected_prg = (df["PrgP"] / df["PrgC"]).fillna(0.0)
    assert np.allclose(eng["PrgP_PrgC_ratio"].values, expected_prg.values)


def test_per90_added_without_destroying_totals(synth_data):
    df = synth_data["df"].copy()
    tab = _fit_tab(df)
    eng = tab._engineer_features(df, update_numeric=False)
    for col in ["Gls", "xG", "PrgP", "PrgC"]:
        # el total crudo se conserva...
        assert np.allclose(eng[col].values, df[col].values)
        # ...y la tasa por-90 se añade como columna nueva
        assert np.allclose(eng[f"{col}_per90"].values, (df[col] / df["90s"]).values)


def test_unknown_category_maps_to_unk(synth_data):
    df = synth_data["df"]
    tab = _fit_tab(df)
    df_new = df.copy()
    df_new.loc[df_new.index[0], "Pos"] = "PORTERO_NUEVO"
    X, _ = tab.transform(df_new)
    assert X["Pos__idx"].iloc[0] == 0


def test_save_load_roundtrip(synth_data, tmp_path):
    df = synth_data["df"]
    tab = _fit_tab(df)
    p = str(tmp_path / "preprocessor.pkl")
    tab.save(p)
    tab2 = TabularPreprocessor.load(p)
    X1, _ = tab.transform(df)
    X2, _ = tab2.transform(df)
    pd.testing.assert_frame_equal(X1, X2)
