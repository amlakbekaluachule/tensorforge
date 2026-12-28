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


def cross_entropy_loss(logits: Tensor, targets, label_smoothing: float = 0.0) -> Tensor:
    """Mean cross-entropy with optional label smoothing.

    ``targets`` are integer class labels, shape (N,). With
    ``label_smoothing=eps`` the one-hot target distribution is replaced by
    ``(1 - eps) * one_hot + eps / K`` (Szegedy et al., 2016): the loss
    becomes ``(1 - eps) * NLL + eps * (mean negative log-probability over
    all classes)``, which penalises over-confident logits and is the
    standard regulariser for the Transformer trained in
    ``examples/train_transformer.py``. ``eps=0`` recovers plain
    cross-entropy exactly.
    """
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    targets = np.asarray(targets, dtype=int)
    n = logits.shape[0]
    if targets.shape != (n,):
        raise ValueError(f"targets must have shape ({n},), got {targets.shape}")
    log_probs = log_softmax(logits, axis=1)
    picked = log_probs[np.arange(n), targets]   # slicing op, grad flows back
    nll = -picked.mean()
    if label_smoothing == 0.0:
        return nll
    smooth = -log_probs.mean(axis=1).mean()
    return nll * (1.0 - label_smoothing) + smooth * label_smoothing


def cross_entropy_with_logits_2d(logits: Tensor, targets) -> Tensor:
    """Cross-entropy for sequence outputs: logits (N, T, K), targets (N, T).

    Flattens the batch and time axes, so a language model's per-token loss
    is just :func:`cross_entropy_loss` over ``N * T`` rows. Positions whose
    target equals ``-1`` are *not* masked out — callers that need masking
    should slice them away first (the char-LM example trains on full
    windows, so every position is a real target).
    """
    if logits.ndim != 3:
        raise ValueError(f"expected logits of shape (N, T, K), got {logits.shape}")
    n, t, k = logits.shape
    targets = np.asarray(targets, dtype=int)
    if targets.shape != (n, t):
        raise ValueError(f"targets must have shape ({n}, {t}), got {targets.shape}")
    return cross_entropy_loss(logits.reshape(n * t, k), targets.reshape(n * t))


def binary_cross_entropy_with_logits(logits: Tensor, targets) -> Tensor:
    """Binary cross-entropy from raw logits, in the stable ``logaddexp`` form.

    ``loss = mean( max(x, 0) - x * z + log(1 + exp(-|x|)) )`` per element —
    algebraically ``-z*log(sigmoid(x)) - (1-z)*log(1-sigmoid(x))`` but with
    no overflow for large-magnitude logits of either sign.
    """
    targets = targets if isinstance(targets, Tensor) else Tensor(targets)
    zero = Tensor(np.zeros_like(logits.data))
    # |x| written as max(x, -x) so the whole expression stays inside the
    # autodiff graph; its derivative is sigmoid(x) - z, as it should be.
    abs_x = logits.maximum(logits * -1.0)
    log_term = ((abs_x * -1.0).exp() + 1.0).log()
    stable = logits.maximum(zero) - logits * targets + log_term
    return stable.mean()


def huber_loss(pred: Tensor, target, delta: float = 1.0) -> Tensor:
    """Huber loss: quadratic near zero, linear in the tails (robust to outliers)."""
    target = target if isinstance(target, Tensor) else Tensor(target)
    diff = pred - target
    # |x| as max(x, -x), not sqrt(x^2): the sqrt form has an infinite
    # derivative at 0, which turns the (zero) upstream gradient there
    # into NaN.  maximum splits the tie evenly, giving the correct
    # subgradient 0 at the kink -- the same trick BCE uses above.
    abs_diff = diff.maximum(diff * -1.0)
    quadratic = (diff * diff) * 0.5
    linear = (abs_diff - 0.5 * delta) * delta
    # Branch selection is a constant mask (the loss is C^1, so the mask
    # needs no gradient of its own).
    mask = Tensor((abs_diff.data <= delta).astype(np.float64))
    return (quadratic * mask + linear * (1.0 - mask)).mean()
