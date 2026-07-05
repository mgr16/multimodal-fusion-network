from dataclasses import dataclass, field
from typing import Any, Dict, List
import yaml


@dataclass
class Paths:
    csv: str
    heatmaps_dir: str
    artifacts_dir: str
    reports_dir: str


@dataclass
class ImageCfg:
    size: int = 64
    normalize: bool = True
    blur_sigma: float = 0.0
    augment: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "normalize": self.normalize,
            "blur_sigma": self.blur_sigma,
            "augment": dict(self.augment or {}),
        }


@dataclass
class TrainingCfg:
    device: str = "cpu"
    batch_size: int = 64
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    backbone: str = "resnet18"
    pretrained: bool = True
    clip_grad_norm: float = 1.0
    scheduler: str = "onecycle"  # ['onecycle', 'reduce_on_plateau', 'none']
    monitor: str = "val_loss"    # 'val_loss' o métrica ('roc_auc', 'f1', ...)
    early_stopping_patience: int = 10
    amp: bool = False
    compile: bool = False


@dataclass
class LossCfg:
    type: str = "bce"            # 'bce' | 'focal_loss'
    gamma: float = 2.0
    alpha: float = 0.25
    label_smoothing: float = 0.0
    pos_weight: Any = "auto"     # 'auto' (neg/pos del fold), número, o null


@dataclass
class FeaturesCfg:
    numeric: List[str] = field(default_factory=list)
    categorical: List[str] = field(default_factory=list)
    drop: List[str] = field(default_factory=list)


@dataclass
class Config:
    seed: int
    n_splits: int
    use_group_kfold: bool
    paths: Paths
    image: ImageCfg
    training: TrainingCfg
    loss: LossCfg
    features: FeaturesCfg
    threshold: float = 0.5

    @staticmethod
    def from_yaml(path: str) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        return Config(
            seed=raw["seed"],
            n_splits=raw["n_splits"],
            use_group_kfold=raw.get("use_group_kfold", False),
            paths=Paths(**raw["paths"]),
            image=ImageCfg(**raw["image"]),
            training=TrainingCfg(**raw["training"]),
            loss=LossCfg(**raw.get("loss", {})),
            features=FeaturesCfg(**raw["features"]),
            threshold=float(raw.get("threshold", 0.5)),
        )
