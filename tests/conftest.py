import numpy as np
import pandas as pd
import pytest

from src.config import Config, FeaturesCfg, ImageCfg, LossCfg, Paths, TrainingCfg


@pytest.fixture
def synth_data(tmp_path):
    """Dataset sintético pequeño: CSV + heatmaps .npy de 32x32."""
    rng = np.random.default_rng(0)
    n = 24
    hm_dir = tmp_path / "heat_maps"
    hm_dir.mkdir()
    rows = []
    for i in range(n):
        fname = f"hm_{i}.npy"
        np.save(hm_dir / fname, rng.random((32, 32), dtype=np.float32))
        rows.append({
            "heatmap_filename": fname,
            "Target": i % 2,
            "Pos": ["DF", "CC", "DL"][i % 3],
            "Gls": float(rng.integers(0, 20)),
            "xG": float(rng.uniform(0.5, 15.0)),
            "PrgP": float(rng.integers(10, 300)),
            "PrgC": float(rng.integers(5, 100)),
            "90s": float(rng.uniform(5.0, 40.0)),
        })
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "players.csv"
    df.to_csv(csv_path, index=False)
    return {"df": df, "csv": str(csv_path), "hm_dir": str(hm_dir), "tmp": tmp_path}


@pytest.fixture
def synth_cfg(synth_data):
    return Config(
        seed=7,
        n_splits=3,
        use_group_kfold=False,
        paths=Paths(
            csv=synth_data["csv"],
            heatmaps_dir=synth_data["hm_dir"],
            artifacts_dir=str(synth_data["tmp"] / "models"),
            reports_dir=str(synth_data["tmp"] / "reports"),
        ),
        image=ImageCfg(size=32, normalize=True, blur_sigma=0.0,
                       augment={"shift_pixels": 2, "random_affine_degrees": 10.0,
                                "coarse_dropout_prob": 0.5, "mixup_alpha": 0.2}),
        training=TrainingCfg(device="cpu", batch_size=8, epochs=2, lr=1e-3,
                             weight_decay=1e-4, dropout=0.2, backbone="resnet18",
                             pretrained=False, clip_grad_norm=1.0, scheduler="none",
                             monitor="roc_auc", early_stopping_patience=5,
                             amp=False, compile=False),
        loss=LossCfg(type="bce", pos_weight="auto"),
        features=FeaturesCfg(numeric=["Gls", "xG", "PrgP", "PrgC", "90s"],
                             categorical=["Pos"], drop=[]),
        threshold=0.5,
    )
