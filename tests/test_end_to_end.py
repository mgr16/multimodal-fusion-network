import json
import os

import numpy as np

from src.eval.evaluate import summarize_oof
from src.train.cv import run_repeated_cv
from src.train.fold_runner import run_fold


def test_run_fold_smoke_and_artifacts(synth_cfg, synth_data):
    df = synth_data["df"]
    df_tr, df_va = df.iloc[:16], df.iloc[16:]
    fold_dir = os.path.join(synth_cfg.paths.artifacts_dir, "fold_0")

    res = run_fold(synth_cfg, df_tr, df_va, device="cpu", fold=0, fold_dir=fold_dir)

    assert res.probs.shape == (len(df_va),)
    assert np.all((res.probs >= 0) & (res.probs <= 1))
    for artifact in ["preprocessor.pkl", "best_model.pth", "features.json"]:
        assert os.path.exists(os.path.join(fold_dir, artifact))

    with open(os.path.join(fold_dir, "features.json")) as f:
        meta = json.load(f)
    # Stats de heatmap calculadas SOLO con train y persistidas para inferencia
    assert meta["heatmap_mean"] is not None
    assert meta["heatmap_std"] is not None
    assert meta["mode"] == "fusion"


def test_repeated_cv_oof_structure(synth_cfg, synth_data):
    df = synth_data["df"]
    oof = run_repeated_cv(synth_cfg, df, device="cpu", repeats=2,
                          artifacts_dir=None, verbose=False)
    # Cada repeat cubre todas las filas exactamente una vez
    assert len(oof) == 2 * len(df)
    for r in (0, 1):
        assert sorted(oof[oof["repeat"] == r]["index"].tolist()) == sorted(df.index.tolist())

    summary = summarize_oof(oof)
    assert summary["n_repeats"] == 2
    assert set(summary["mean"]) == {"roc_auc", "pr_auc", "brier", "f1_at_0.5",
                                    "accuracy_at_0.5", "f1_lofo_threshold"}
