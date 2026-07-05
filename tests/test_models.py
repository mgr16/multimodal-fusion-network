import pytest
import torch

from src.models.fusion import FusionModel


@pytest.mark.parametrize("mode", ["fusion", "tabular", "image"])
def test_fusion_model_modes(mode):
    model = FusionModel(num_features=5, emb_cardinalities={"Pos": 4},
                        dropout=0.1, backbone="resnet18", pretrained=False, mode=mode)
    model.eval()
    B = 4
    img = torch.randn(B, 1, 32, 32)
    tab = torch.randn(B, 5)
    cats = {"Pos": torch.randint(0, 4, (B,))}
    with torch.no_grad():
        out = model(img, tab, cats)
    assert out.shape == (B,)
    assert torch.isfinite(out).all()


def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        FusionModel(1, {}, mode="banana")
