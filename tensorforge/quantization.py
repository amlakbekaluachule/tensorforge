"""INT8 post-training quantization (PTQ) for Linear layers.

Post-training quantization takes a trained float network and converts
it for integer inference *without retraining*.  The scheme here is the
standard one used by production INT8 stacks, stated exactly:

* **Weights**: symmetric per-output-channel quantization.  For a
  weight matrix ``W`` of shape ``(in, out)``, channel ``j`` gets the
  scale ``s_j = max_i |W[i, j]| / 127`` and the stored value is
  ``Q[i, j] = round(W[i, j] / s_j)`` clipped to ``[-127, 127]``.  One
  scale per output channel, because channels live on very different
  magnitudes and a single tensor-wide scale would crush the small
  ones.  A channel that is exactly zero gets scale 1 (its values are
  all zero anyway) so nothing divides by zero.
* **Activations**: dynamic symmetric per-row quantization at inference
  time — each row of the input gets its own scale from its own max,
  computed on the fly.  No calibration set is needed.
* **Accumulation**: the product ``Qx @ Qw`` is computed in int32, then
  rescaled by ``x_scale * w_scale`` per row/column and returned as
  float64; the bias is added in float.  NumPy has no int8 matmul, so
  the integer product is formed by casting to int32 first — the
  arithmetic is exactly the integer accumulation a real INT8 kernel
  performs, only the storage type of the operands differs.

This is an *inference* path: :class:`QuantizedLinear` runs under
``no_grad`` and returns a plain Tensor; gradients do not flow through
it (that would be quantization-aware training, a different feature).
:func:`replace_linears` swaps every ``Linear`` inside a module tree
(``MLP``, ``Sequential``, a Transformer block, ...) for its quantized
twin, in place.

The honest cost of the conversion is measured, not assumed:
``tests/test_quantization.py`` trains the MNIST MLP briefly and
reports the accuracy before and after quantization on held-out data.
"""

from __future__ import annotations

import numpy as np

from .nn import Linear, Module
from .tensor import Tensor, no_grad

QMAX = 127  # symmetric int8 range used here: [-127, 127]


def quantize_weights_per_channel(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(in, out)`` float weights -> ``(int8 Q, per-channel scales)``."""
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape {W.shape}")
    maxabs = np.abs(W).max(axis=0)
    scales = np.where(maxabs > 0, maxabs / QMAX, 1.0)
    Q = np.clip(np.round(W / scales), -QMAX, QMAX).astype(np.int8)
    return Q, scales


def dequantize_weights(Q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Inverse of :func:`quantize_weights_per_channel` (approximately)."""
    return Q.astype(np.float64) * np.asarray(scales, dtype=np.float64)


def quantize_activations_per_row(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic per-row symmetric quantization of activations.

    Returns ``(int8 Q, scales)`` with one scale per row of the last
    axis flattened away: for input ``(..., in)`` the scales have shape
    ``(..., 1)`` so they broadcast against the matmul result.
    """
    x = np.asarray(x, dtype=np.float64)
    maxabs = np.abs(x).max(axis=-1, keepdims=True)
    scales = np.where(maxabs > 0, maxabs / QMAX, 1.0)
    Q = np.clip(np.round(x / scales), -QMAX, QMAX).astype(np.int8)
    return Q, scales


def int8_matmul(x: np.ndarray, Qw: np.ndarray, w_scales: np.ndarray) -> np.ndarray:
    """``x @ W`` with ``x`` and ``W`` both passing through int8.

    ``x`` is ``(..., in)`` float, ``Qw`` the int8 ``(in, out)`` weight
    and ``w_scales`` its per-channel scales.  The core product is an
    int32 accumulation of int8 operands; the result is rescaled to
    float.  Works for any leading batch shape.
    """
    Qx, x_scales = quantize_activations_per_row(x)
    acc = Qx.astype(np.int32) @ Qw.astype(np.int32)
    return acc * (x_scales * w_scales)


class QuantizedLinear(Module):
    """A :class:`~tensorforge.nn.Linear` converted to INT8 inference.

    Stores the int8 weight and its per-channel scales; the bias stays
    float (it is one value per output, and quantizing it would cost
    accuracy for no meaningful saving).  ``weight_bytes`` reports the
    stored weight size so the 4x compression against float32/float64
    originals can be stated precisely.
    """

    def __init__(self, weight_int8: np.ndarray, scales: np.ndarray,
                 bias: np.ndarray | None = None):
        super().__init__()
        self.weight_int8 = np.asarray(weight_int8, dtype=np.int8)
        self.scales = np.asarray(scales, dtype=np.float64)
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)
        self.in_features, self.out_features = self.weight_int8.shape

    @classmethod
    def from_linear(cls, linear: Linear) -> "QuantizedLinear":
        Q, scales = quantize_weights_per_channel(linear.weight.data)
        bias = None if linear.bias is None else linear.bias.data.copy()
        return cls(Q, scales, bias)

    @property
    def weight_bytes(self) -> int:
        return int(self.weight_int8.nbytes + self.scales.nbytes)

    def dequantized_weight(self) -> np.ndarray:
        return dequantize_weights(self.weight_int8, self.scales)

    def forward(self, x: Tensor) -> Tensor:
        with no_grad():
            out = int8_matmul(np.asarray(x.data, dtype=np.float64),
                              self.weight_int8, self.scales)
            if self.bias is not None:
                out = out + self.bias
            return Tensor(out)


def replace_linears(module: Module) -> int:
    """Swap every ``Linear`` in a module tree for a ``QuantizedLinear``.

    Walks attributes the same way :meth:`Module.parameters` does
    (submodules and lists/tuples of modules), replacing in place.
    Returns how many layers were converted.  The float originals are
    dropped — keep a copy of the model if you still need them.
    """
    count = 0
    for key, value in list(vars(module).items()):
        if isinstance(value, Linear):
            setattr(module, key, QuantizedLinear.from_linear(value))
            count += 1
        elif isinstance(value, Module):
            count += replace_linears(value)
        elif isinstance(value, (list, tuple)):
            items = list(value)
            for i, item in enumerate(items):
                if isinstance(item, Linear):
                    items[i] = QuantizedLinear.from_linear(item)
                    count += 1
                elif isinstance(item, Module):
                    count += replace_linears(item)
            setattr(module, key, type(value)(items) if isinstance(value, tuple) else items)
    return count
