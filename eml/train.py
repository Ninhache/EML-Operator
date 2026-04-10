"""
Training utilities for EMLMasterFormula.

Multi-stage optimisation (§4.3 of the paper):
  Phase 1 — Adam gradient descent, minimise complex MSE.
  Phase 2 — Entropy hardening: push softmax distributions toward simplex vertices.
  Phase 3 — Snap: argmax each weight → exact symbolic recovery.
"""
from __future__ import annotations
import math
import torch
import torch.optim as optim
from .formula import EMLMasterFormula


def complex_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean |pred − target|² — real-valued loss over complex128 tensors."""
    d = pred - target
    return torch.mean(d.real ** 2 + d.imag ** 2)


def _entropy(model: EMLMasterFormula) -> torch.Tensor:
    """Sum of softmax entropies; minimising drives weights toward one-hot."""
    total = torch.zeros(1, dtype=torch.float64)
    for p in model.params.values():
        w = torch.softmax(p, dim=0)
        total = total + -(w * torch.log(w + 1e-30)).sum()
    return total


def train_formula(
    model: EMLMasterFormula,
    x_data: torch.Tensor,
    y_target: torch.Tensor,
    *,
    n_steps_adam: int    = 4000,
    n_steps_harden: int  = 1500,
    lr: float            = 3e-2,
    harden_weight: float = 5e-3,
    grad_clip: float     = 1.0,
    verbose: bool        = False,
    log_every: int       = 1000,
) -> float:
    """Train model to fit y_target on x_data.  Returns final MSE."""
    opt       = optim.Adam(model.parameters(), lr=lr)
    total     = n_steps_adam + n_steps_harden
    nan_count = 0

    for step in range(total):
        opt.zero_grad()
        try:
            pred = model(x_data)
        except Exception:
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(0.5)
            continue

        if not (torch.isfinite(pred.real).all() and torch.isfinite(pred.imag).all()):
            nan_count += 1
            if nan_count > 100:
                break
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(0.5)
            continue

        nan_count = 0
        mse  = complex_mse(pred, y_target)
        loss = mse + (harden_weight * _entropy(model) if step >= n_steps_adam else 0)

        if not torch.isfinite(loss):
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(0.5)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        opt.step()

        if verbose and step % log_every == 0:
            phase = "harden" if step >= n_steps_adam else "adam  "
            print(f"    step {step:5d} [{phase}]  mse={mse.item():.3e}")

    with torch.no_grad():
        try:
            return complex_mse(model(x_data), y_target).item()
        except Exception:
            return math.inf
