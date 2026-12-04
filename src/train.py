"""Generic training loop shared by TextCNN and the MLP.

* Optimisers: AdamW or SGD with momentum.
* Mixed precision (fp16 autocast + GradScaler) is used automatically on CUDA.
* Train / validation loss are recorded every epoch for convergence plots.
* Early stopping and checkpoint selection use validation F1 only.
"""
from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import compute_metrics


@dataclass
class TrainConfig:
    """Training settings for one run (optimiser, learning rate, regularisation, epochs, schedule)."""
    optimizer: str = "adamw"      # "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 1e-2
    momentum: float = 0.9         # SGD only
    epochs: int = 15
    patience: int = 4             # early-stopping patience on val F1 (0 = disabled)
    grad_clip: float = 5.0
    warmup_frac: float = 0.0      # >0 -> linear warm-up then linear decay (used for DistilBERT)
    log_every: int = 0            # >0 -> record/print the running train loss every this many steps
    seed: int = 0

    def to_dict(self):
        """Return the config as a plain dict for the run log."""
        return asdict(self)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the CUDA device if a GPU is available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_enabled(device: torch.device) -> bool:
    """fp16 mixed precision on CUDA, except when NO_AMP=1 or on GTX 16-series (Turing without tensor
    cores), whose fp16 kernels produce NaN losses for TextCNN within a few batches."""
    if device.type != "cuda" or os.environ.get("NO_AMP") == "1":
        return False
    return "GTX 16" not in torch.cuda.get_device_name(device)


def make_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Create the AdamW or momentum-SGD optimiser described by the config."""
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer}")


def loss_fn(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for 2-class logits (TextCNN, DistilBERT) or binary cross-entropy for one logit (MLP)."""
    # (B,2) logits -> softmax cross-entropy (TextCNN); (B,) logit -> sigmoid BCE (MLP)
    if logits.dim() == 2:
        return F.cross_entropy(logits, y)
    return F.binary_cross_entropy_with_logits(logits, y.float())


def to_prob(logits: torch.Tensor) -> torch.Tensor:
    """Convert model logits to the probability that each review is computer-generated."""
    if logits.dim() == 2:
        return logits.float().softmax(dim=1)[:, 1]
    return torch.sigmoid(logits.float())


@torch.no_grad()
def predict(model: nn.Module, batches, device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (labels, P(CG), mean loss) over an iterable of batches."""
    model.eval()
    ys, ps, total, n = [], [], 0.0, 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled(device)):
            logits = model(x)
        total += loss_fn(logits.float(), y).item() * len(y)
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(to_prob(logits).cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps), total / max(n, 1)


def fit(model: nn.Module, train_batches, val_batches, cfg: TrainConfig, verbose: bool = True) -> dict:
    """Train a model with early stopping on validation F1 and restore the best epoch's weights.

    Returns the training history (per-epoch losses, validation F1, best epoch, training time)."""
    device = get_device()
    model.to(device)
    opt = make_optimizer(model, cfg)
    use_amp = amp_enabled(device)  # main.py --no-amp forces fp32
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sched = None
    if cfg.warmup_frac > 0:
        total_steps = cfg.epochs * len(train_batches)
        warm = max(1, int(cfg.warmup_frac * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))))

    history = {"train_loss": [], "val_loss": [], "val_f1": [], "val_acc": [], "epoch_time": [],
               "step_loss": [], "step_epoch": []}
    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    t_start = time.time()
    steps_per_epoch = len(train_batches)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        win, win_n = 0.0, 0
        for step, (x, y) in enumerate(train_batches, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss (learning rate too high?)")
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            total += loss.item() * len(y)
            n += len(y)
            win += loss.item() * len(y)
            win_n += len(y)
            if cfg.log_every and step % cfg.log_every == 0:
                history["step_loss"].append(win / win_n)
                history["step_epoch"].append(epoch - 1 + step / steps_per_epoch)
                if verbose:
                    print(f"    step {step}/{steps_per_epoch}  train_loss {win / win_n:.4f}  "
                          f"({time.time() - t0:.0f}s)", flush=True)
                win, win_n = 0.0, 0

        y_val, p_val, val_loss = predict(model, val_batches, device)
        m = compute_metrics(y_val, p_val, 0.5)
        history["train_loss"].append(total / n)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(m["f1"])
        history["val_acc"].append(m["accuracy"])
        history["epoch_time"].append(time.time() - t0)
        if verbose:
            print(f"  epoch {epoch:2d}  train_loss {total / n:.4f}  val_loss {val_loss:.4f}  "
                  f"val_f1 {m['f1']:.4f}  ({time.time() - t0:.1f}s)", flush=True)

        if m["f1"] > best_f1:
            best_f1, best_epoch, bad = m["f1"], epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if cfg.patience and bad >= cfg.patience:
                if verbose:
                    print(f"  early stop (best epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_f1"] = best_f1
    history["train_time_sec"] = time.time() - t_start
    return history
