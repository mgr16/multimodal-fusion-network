import torch
import torch.nn as nn

from .cnn import ImageBackbone
from .mlp import TabularMLP

MODES = ("fusion", "tabular", "image")


class FusionModel(nn.Module):
    """Clasificador binario multimodal con fusión por puerta (gate).

    `mode` permite ablaciones sin duplicar código:
      - "fusion":  CNN + MLP tabular fusionados por gate.
      - "tabular": solo rama tabular.
      - "image":   solo rama de imagen.
    """

    def __init__(self, num_features: int, emb_cardinalities: dict, dropout: float = 0.2,
                 backbone: str = "resnet18", pretrained: bool = True, mode: str = "fusion"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode debe ser uno de {MODES}, no {mode!r}")
        self.mode = mode

        if mode in ("fusion", "image"):
            self.cnn = ImageBackbone(backbone=backbone, out_dim=128, pretrained=pretrained)
            self.img_proj = nn.Linear(128, 128)
        if mode in ("fusion", "tabular"):
            self.tab = TabularMLP(num_features, emb_cardinalities, emb_dim=8, hidden=128, dropout=dropout)
            self.tab_proj = nn.Linear(self.tab.out_dim, 128)
        if mode == "fusion":
            self.gate = nn.Linear(256, 128)

        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, img, x_num, x_cats_dict):
        if self.mode == "image":
            f = self.img_proj(self.cnn(img))
        elif self.mode == "tabular":
            f = self.tab_proj(self.tab(x_num, x_cats_dict))
        else:
            f_img = self.img_proj(self.cnn(img))
            f_tab = self.tab_proj(self.tab(x_num, x_cats_dict))
            gate = torch.sigmoid(self.gate(torch.cat([f_img, f_tab], dim=1)))
            f = gate * f_img + (1 - gate) * f_tab
        return self.head(f).squeeze(1)
