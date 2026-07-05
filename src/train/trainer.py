import importlib.util
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch.utils.tensorboard import SummaryWriter

from .engine import Engine
from .callbacks import EarlyStopping
from .metrics import all_classification_metrics


@dataclass
class TrainerConfig:
    epochs: int
    device: str = "cpu"
    amp: bool = False
    clip_grad_norm: float = 1.0
    mixup_alpha: float = 0.0
    early_stopping_patience: int = 10
    monitor: str = "val_loss"  # "val_loss" (min) o cualquier métrica de all_classification_metrics (max)
    log_dir: Optional[str] = None
    use_wandb: bool = False
    use_mlflow: bool = False


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: torch.nn.Module,
        cfg: TrainerConfig,
        scheduler=None,
        run_name: Optional[str] = None,
    ):
        self.cfg = cfg
        self.engine = Engine(
            model,
            optimizer,
            loss_fn,
            device=cfg.device,
            amp=cfg.amp,
            clip_grad_norm=cfg.clip_grad_norm,
            mixup_alpha=cfg.mixup_alpha,
        )
        self.scheduler = scheduler
        self.monitor = cfg.monitor
        self.monitor_mode = "min" if cfg.monitor == "val_loss" else "max"
        self.early_stopper = EarlyStopping(patience=cfg.early_stopping_patience, mode=self.monitor_mode)
        self.writer = SummaryWriter(log_dir=cfg.log_dir) if cfg.log_dir else None
        self.run_name = run_name or "run"
        self.wandb = self._init_wandb()
        self.mlflow = self._init_mlflow()

    def _init_wandb(self):
        if not self.cfg.use_wandb or importlib.util.find_spec("wandb") is None:
            return None
        import wandb
        return wandb

    def _init_mlflow(self):
        if not self.cfg.use_mlflow or importlib.util.find_spec("mlflow") is None:
            return None
        import mlflow
        return mlflow

    def _log_metrics(self, metrics: Dict[str, Any], step: int) -> None:
        if self.writer:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.writer.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log(metrics, step=step)
        if self.mlflow:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.mlflow.log_metric(k, v, step=step)

    def _monitored_value(self, metrics: Dict[str, Any]) -> float:
        v = metrics.get(self.monitor)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            # fallback defensivo: sin métrica válida se monitoriza la pérdida
            return metrics["val_loss"] if self.monitor_mode == "min" else -metrics["val_loss"]
        return float(v)

    def fit(self, train_loader, val_loader) -> Dict[str, Any]:
        best_state = None
        best_value = None
        best_epoch = -1

        for epoch in range(self.cfg.epochs):
            train_loss, _, _ = self.engine.run_epoch(train_loader, train=True, scheduler=self.scheduler)
            val_loss, probs, ys = self.engine.run_epoch(val_loader, train=False)

            metrics = all_classification_metrics(ys, probs, threshold=0.5)
            metrics.update({"train_loss": train_loss, "val_loss": val_loss})
            self._log_metrics(metrics, step=epoch)

            monitored = self._monitored_value(metrics)
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(monitored)

            improved = self.early_stopper.step(monitored)
            if improved:
                best_value = monitored
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.engine.model.state_dict().items()}
            if self.early_stopper.should_stop():
                break

        if self.writer:
            self.writer.close()
        return {"best_state": best_state, "best_value": best_value, "best_epoch": best_epoch}
