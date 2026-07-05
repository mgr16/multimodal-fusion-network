from contextlib import nullcontext
from typing import Any, Dict, Tuple

import numpy as np
import torch


class Engine:
    def __init__(self, model: torch.nn.Module,
                 optimizer: torch.optim.Optimizer,
                 loss_fn: torch.nn.Module,
                 device: str = "cpu",
                 amp: bool = False,
                 clip_grad_norm: float = 1.0,
                 mixup_alpha: float = 0.0):
        self.model = model.to(device)
        self.optim = optimizer
        self.loss_fn = loss_fn
        self.device = device
        # AMP solo tiene sentido en CUDA; en MPS/CPU se desactiva.
        self.amp = bool(amp and device == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.clip = clip_grad_norm
        self.mixup_alpha = mixup_alpha

    def _autocast(self):
        return torch.amp.autocast("cuda") if self.amp else nullcontext()

    def _build_cats_dict(self, cats: Any) -> Dict[str, torch.Tensor]:
        if not isinstance(cats, dict):
            return {}
        out = {}
        for k, v in cats.items():
            if not torch.is_tensor(v):
                v = torch.as_tensor(v)
            if v.dim() == 0:
                v = v.unsqueeze(0)
            out[k] = v.to(self.device, non_blocking=True).long()
        return out

    def _step(self, batch: Dict[str, Any], train: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = batch["img"].to(self.device, non_blocking=True)
        tab = batch["tab"].to(self.device, non_blocking=True).float()
        cats_dict = self._build_cats_dict(batch.get("cats", None))
        y = batch["y"].to(self.device).float()

        if train and self.mixup_alpha and self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            perm = torch.randperm(img.size(0), device=img.device)
            img = lam * img + (1 - lam) * img[perm]
            tab = lam * tab + (1 - lam) * tab[perm]
            y = lam * y + (1 - lam) * y[perm]
            # Categorías: se mantienen las originales para evitar interpolaciones inválidas

        with self._autocast():
            logits = self.model(img, tab, cats_dict)
            loss = self.loss_fn(logits, y)

        if train:
            self.optim.zero_grad(set_to_none=True)
            if self.amp:
                self.scaler.scale(loss).backward()
                if self.clip:
                    self.scaler.unscale_(self.optim)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                self.scaler.step(self.optim)
                self.scaler.update()
            else:
                loss.backward()
                if self.clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
                self.optim.step()

        probs = torch.sigmoid(logits.detach())
        return loss.detach(), probs, y.detach()

    def run_epoch(self, loader, train: bool = True, scheduler=None):
        self.model.train(mode=train)
        losses, probs_all, ys_all = [], [], []
        ctx = nullcontext() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                loss, probs, ys = self._step(batch, train=train)
                if train and scheduler is not None and not isinstance(
                    scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    scheduler.step()  # schedulers por-batch (OneCycle, etc.)
                losses.append(loss.item())
                probs_all.append(probs.cpu())
                ys_all.append(ys.cpu())

        probs_all = torch.cat(probs_all).numpy()
        ys_all = torch.cat(ys_all).numpy()
        mean_loss = float(sum(losses) / max(len(losses), 1))
        return mean_loss, probs_all, ys_all
