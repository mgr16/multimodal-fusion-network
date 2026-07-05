import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """Focal loss binaria compatible con targets suaves (mixup / label smoothing).

    pt y alpha_t se calculan de forma continua:
        pt      = t*p + (1-t)*(1-p)
        alpha_t = t*alpha + (1-t)*(1-alpha)
    Con targets duros coincide con la formulación clásica; con gamma=0 y
    alpha=None se reduce exactamente a BCE.
    """

    def __init__(self, gamma=2.0, alpha=None, reduction="mean", label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        targets = targets.float()
        if self.label_smoothing and self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        pt = targets * p + (1 - targets) * (1 - p)
        loss = (1 - pt) ** self.gamma * bce
        if self.alpha is not None:
            alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
            loss = alpha_t * loss
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(loss_cfg, pos_weight: float = None, device: str = "cpu") -> nn.Module:
    """Construye la pérdida desde la config. pos_weight solo aplica a BCE."""
    loss_type = getattr(loss_cfg, "type", "bce")
    if loss_type == "focal_loss":
        return FocalLoss(
            gamma=getattr(loss_cfg, "gamma", 2.0),
            alpha=getattr(loss_cfg, "alpha", 0.25),
            label_smoothing=getattr(loss_cfg, "label_smoothing", 0.0),
        )
    pw = None
    if pos_weight is not None:
        pw = torch.tensor([float(pos_weight)], device=device)
    return nn.BCEWithLogitsLoss(pos_weight=pw)
