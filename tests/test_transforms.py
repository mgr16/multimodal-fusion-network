import numpy as np

from src.data.transforms import HeatmapTransforms

AUG = {"shift_pixels": 3, "random_affine_degrees": 15.0, "coarse_dropout_prob": 1.0}


def test_eval_transforms_are_deterministic():
    rng = np.random.default_rng(1)
    img = rng.random((64, 64), dtype=np.float32)
    tfm = HeatmapTransforms.from_config(
        {"size": 32, "normalize": True, "blur_sigma": 0.5, "augment": AUG}, train=False)
    out1, out2 = tfm(img.copy()), tfm(img.copy())
    # En eval NO se aplica augmentación aleatoria: salida idéntica siempre
    assert np.array_equal(out1, out2)


def test_train_transforms_apply_augmentation():
    rng = np.random.default_rng(2)
    img = rng.random((64, 64), dtype=np.float32)
    tfm = HeatmapTransforms.from_config(
        {"size": 32, "normalize": False, "blur_sigma": 0.0, "augment": AUG}, train=True)
    np.random.seed(10)
    out1 = tfm(img.copy())
    np.random.seed(11)
    out2 = tfm(img.copy())
    assert not np.array_equal(out1, out2)


def test_global_stats_normalization():
    img = np.full((32, 32), 5.0, dtype=np.float32)
    tfm = HeatmapTransforms(size=32, normalize=True, mean=4.0, std=2.0, train=False)
    out = tfm(img)
    assert np.allclose(out, (5.0 - 4.0) / (2.0 + 1e-6), atol=1e-5)
