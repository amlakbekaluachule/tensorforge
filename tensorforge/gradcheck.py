"""Numerical gradient checking: analytic vs central finite differences."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def gradcheck(fn, inputs, eps: float = 1e-6, tol: float = 1e-5):
    """Check gradients of scalar ``fn(*inputs)`` w.r.t. each input array.

    ``inputs`` is a list of NumPy arrays. Returns ``(ok, max_rel_error)``.
    Central differences give O(eps^2) truncation error, so with float64 and
    eps=1e-6 analytic and numeric gradients should agree to ~1e-8 relative.
    """
    tensors = [Tensor(np.array(x, dtype=np.float64), requires_grad=True) for x in inputs]
    out = fn(*tensors)
    if out.size != 1:
        raise ValueError("gradcheck needs fn to return a scalar")
    out.backward()

    max_rel = 0.0
    for k, tensor in enumerate(tensors):
        base = np.asarray(inputs[k], dtype=np.float64)
        numeric = np.zeros_like(base)
        it = np.nditer(base, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = base[idx]
            plus = base.copy(); plus[idx] = orig + eps
            minus = base.copy(); minus[idx] = orig - eps
            args_p = [Tensor(plus if j == k else a) for j, a in enumerate(inputs)]
            args_m = [Tensor(minus if j == k else a) for j, a in enumerate(inputs)]
            numeric[idx] = (fn(*args_p).item() - fn(*args_m).item()) / (2 * eps)
            it.iternext()
        denom = np.maximum(np.abs(numeric) + np.abs(tensor.grad), 1e-12)
        max_rel = max(max_rel, float(np.max(np.abs(numeric - tensor.grad) / denom)))
    return max_rel < tol, max_rel
