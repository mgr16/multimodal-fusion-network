"""Grad-CAM para la rama de imagen del FusionModel."""

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def find_target_layer(model) -> torch.nn.Module:
    """Última etapa convolucional del backbone (resnet: layer4; effnet: features[-1])."""
    backbone = model.cnn.backbone
    if hasattr(backbone, "layer4"):
        return backbone.layer4
    if hasattr(backbone, "features"):
        return backbone.features[-1]
    raise ValueError("Backbone sin capa objetivo conocida para Grad-CAM")


class GradCAM:
    """Mapa de activación por gradiente sobre el logit de salida.

    Uso:
        cam = GradCAM(model)
        heat = cam(img, tab, cats)   # (B, H, W) en [0, 1]
    """

    def __init__(self, model, target_layer: torch.nn.Module = None):
        self.model = model.eval()
        self.layer = target_layer or find_target_layer(model)
        self._acts = None
        self._grads = None
        self._h1 = self.layer.register_forward_hook(self._save_acts)
        self._h2 = self.layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inp, out):
        self._acts = out.detach()

    def _save_grads(self, module, grad_in, grad_out):
        self._grads = grad_out[0].detach()

    def remove(self):
        self._h1.remove()
        self._h2.remove()

    def __call__(self, img: torch.Tensor, tab: torch.Tensor,
                 cats: Dict[str, torch.Tensor]) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(img.requires_grad_(True), tab, cats)
        logits.sum().backward()

        # pesos = gradiente medio por canal; CAM = ReLU(sum_k w_k * A_k)
        weights = self._grads.mean(dim=(2, 3), keepdim=True)      # (B, C, 1, 1)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))  # (B, 1, h, w)
        cam = F.interpolate(cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1).cpu().numpy()

        # Normaliza cada muestra a [0, 1]
        out = np.zeros_like(cam)
        for i in range(cam.shape[0]):
            c = cam[i]
            rng = c.max() - c.min()
            out[i] = (c - c.min()) / rng if rng > 1e-12 else c * 0.0
        return out
