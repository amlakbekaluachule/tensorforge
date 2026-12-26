"""Loss functions with numerically stable formulations."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def mse_loss(pred: Tensor, target) -> Tensor:
    target = target if isinstance(target, Tensor) else Tensor(target)
    diff = pred - target
    return (diff * diff).mean()


def log_softmax(logits: Tensor, axis: int = 1) -> Tensor:
    """log-softmax computed with the max-subtraction trick (no overflow)."""
    # Subtract a detached row max: shifting logits does not change softmax,
    # and the constant needs no gradient.
    shift = logits.data.max(axis=axis, keepdims=True)
    shifted = logits - Tensor(shift)
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def softmax(logits: Tensor, axis: int = 1) -> Tensor:
    return log_softmax(logits, axis=axis).exp()


def cross_entropy_loss(logits: Tensor, targets) -> Tensor:
    """Mean cross-entropy. ``targets`` are integer class labels, shape (N,)."""
    targets = np.asarray(targets, dtype=int)
    n = logits.shape[0]
    if targets.shape != (n,):
        raise ValueError(f"targets must have shape ({n},), got {targets.shape}")
    log_probs = log_softmax(logits, axis=1)
    picked = log_probs[np.arange(n), targets]   # slicing op, grad flows back
    return -picked.mean()
