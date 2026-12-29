"""Weight initialisation: Xavier/Glorot and Kaiming/He, done properly.

``nn.Linear`` historically used two rules of thumb (He scale for ReLU
layers, ``1/sqrt(fan_in)`` otherwise).  This module provides the full,
named schemes as first-class functions so any tensor can be
initialised deliberately — and so the statistics can be tested.

The theory in one paragraph each:

* **Xavier/Glorot** (Glorot & Bengio, 2010) keeps the variance of
  activations *and* of gradients constant across layers for roughly
  linear activations (tanh, sigmoid): ``Var(W) = 2 / (fan_in + fan_out)``
  for the normal form, bound ``sqrt(6 / (fan_in + fan_out))`` uniform.
* **Kaiming/He** (He et al., 2015) corrects for ReLU discarding half
  its input mass: ``Var(W) = gain^2 / fan_mode`` with ``gain = sqrt(2)``
  for ReLU, so the post-ReLU variance is preserved layer to layer.

Fans are computed for this library's weight layout: a Linear weight
is ``(fan_in, fan_out)``; for tensors with more axes the trailing axes
count as a receptive field, as in PyTorch.

The functions mutate ``tensor.data`` in place and return the tensor,
following the trailing-underscore convention.  ``rng`` is an explicit
``numpy.random.Generator`` so initialisation is reproducible — pass
the same generator you hand to the layers.
"""

from __future__ import annotations

import math

import numpy as np

from .tensor import Tensor


def calculate_gain(nonlinearity: str = "relu", param=None) -> float:
    """Recommended gain for a nonlinearity (PyTorch-compatible values)."""
    if nonlinearity == "relu":
        return math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        a = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1.0 + a * a))
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity in ("sigmoid", "linear", "identity", None):
        return 1.0
    raise ValueError(f"no gain defined for nonlinearity {nonlinearity!r}")


def _fans(data: np.ndarray) -> tuple[int, int]:
    if data.ndim < 2:
        raise ValueError("initialisation schemes need at least a 2D tensor")
    receptive = int(np.prod(data.shape[2:])) if data.ndim > 2 else 1
    return data.shape[0] * receptive, data.shape[1] * receptive


def _rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def xavier_normal_(tensor: Tensor, gain: float = 1.0,
                   rng: np.random.Generator | None = None) -> Tensor:
    """Fill with N(0, gain^2 * 2/(fan_in+fan_out))."""
    fan_in, fan_out = _fans(tensor.data)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    tensor.data = _rng(rng).normal(0.0, std, size=tensor.data.shape)
    return tensor


def xavier_uniform_(tensor: Tensor, gain: float = 1.0,
                    rng: np.random.Generator | None = None) -> Tensor:
    """Fill with U(-b, b), b = gain * sqrt(6/(fan_in+fan_out))."""
    fan_in, fan_out = _fans(tensor.data)
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    tensor.data = _rng(rng).uniform(-bound, bound, size=tensor.data.shape)
    return tensor


def kaiming_normal_(tensor: Tensor, a: float = 0.0, mode: str = "fan_in",
                    nonlinearity: str = "relu",
                    rng: np.random.Generator | None = None) -> Tensor:
    """Fill with N(0, gain^2/fan) where gain follows the nonlinearity."""
    fan_in, fan_out = _fans(tensor.data)
    fan = fan_in if mode == "fan_in" else fan_out if mode == "fan_out" else None
    if fan is None:
        raise ValueError("mode must be 'fan_in' or 'fan_out'")
    std = calculate_gain(nonlinearity, a) / math.sqrt(fan)
    tensor.data = _rng(rng).normal(0.0, std, size=tensor.data.shape)
    return tensor


def kaiming_uniform_(tensor: Tensor, a: float = 0.0, mode: str = "fan_in",
                     nonlinearity: str = "relu",
                     rng: np.random.Generator | None = None) -> Tensor:
    """Fill with U(-b, b), b = sqrt(3) * gain/sqrt(fan) (uniform with
    the same variance as :func:`kaiming_normal_`)."""
    fan_in, fan_out = _fans(tensor.data)
    fan = fan_in if mode == "fan_in" else fan_out if mode == "fan_out" else None
    if fan is None:
        raise ValueError("mode must be 'fan_in' or 'fan_out'")
    bound = math.sqrt(3.0) * calculate_gain(nonlinearity, a) / math.sqrt(fan)
    tensor.data = _rng(rng).uniform(-bound, bound, size=tensor.data.shape)
    return tensor
