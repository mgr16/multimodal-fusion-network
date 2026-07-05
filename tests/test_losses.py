import torch

from src.train.losses import FocalLoss, build_loss


def test_focal_gamma0_equals_bce_with_soft_targets():
    """Con gamma=0 y alpha=None la focal debe reducirse EXACTAMENTE a BCE,
    también con targets suaves (mixup / label smoothing). La implementación
    antigua (targets==1) rompía esta propiedad."""
    torch.manual_seed(0)
    logits = torch.randn(64)
    soft_targets = torch.rand(64)  # targets suaves arbitrarios
    focal = FocalLoss(gamma=0.0, alpha=None)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, soft_targets)
    assert torch.allclose(focal(logits, soft_targets), bce, atol=1e-6)


def test_focal_downweights_easy_examples():
    focal = FocalLoss(gamma=2.0, alpha=None, reduction="none")
    logits = torch.tensor([4.0, 0.0])   # ejemplo fácil (p=0.98) vs incierto (p=0.5)
    targets = torch.tensor([1.0, 1.0])
    loss = focal(logits, targets)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none")
    ratio = loss / bce
    # El factor (1-pt)^gamma debe penalizar MENOS al ejemplo fácil
    assert ratio[0] < ratio[1]


def test_focal_label_smoothing_positive_examples_not_inverted():
    """Con label smoothing, un positivo confiado debe seguir teniendo pérdida
    menor que un positivo mal clasificado (la versión antigua lo invertía)."""
    focal = FocalLoss(gamma=2.0, alpha=0.25, label_smoothing=0.1, reduction="none")
    logits = torch.tensor([3.0, -3.0])
    targets = torch.tensor([1.0, 1.0])
    loss = focal(logits, targets)
    assert loss[0] < loss[1]


class _LossCfg:
    type = "bce"
    pos_weight = "auto"


def test_build_loss_bce_with_pos_weight():
    import numpy as np
    from src.train.fold_runner import resolve_pos_weight
    y = np.array([0, 0, 0, 1])
    pw = resolve_pos_weight(_LossCfg(), y)
    assert pw == 3.0
    loss = build_loss(_LossCfg(), pos_weight=pw, device="cpu")
    assert isinstance(loss, torch.nn.BCEWithLogitsLoss)
    assert float(loss.pos_weight) == 3.0
