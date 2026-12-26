"""TensorForge core: a reverse-mode automatic differentiation engine.

Every operation records its parents and a local backward rule, building a
directed acyclic graph (DAG) of the computation. Calling ``backward()`` on a
scalar walks the graph in reverse topological order and applies the chain
rule, accumulating gradients into every leaf that asked for them.

Design notes
------------
* Broadcasting-aware: binary ops broadcast like NumPy, and the backward pass
  *unbroadcasts* gradients (summing over broadcast axes) back to each
  operand's original shape.
* Gradient accumulation: a tensor used in several places receives the sum of
  contributions from all of its children, exactly as the multivariate chain
  rule requires.
* ``no_grad`` mode: build graphs only when needed (inference is cheap).
"""

from __future__ import annotations

import contextlib
import threading

import numpy as np

_state = threading.local()


def _grad_enabled() -> bool:
    return getattr(_state, "enabled", True)


@contextlib.contextmanager
def no_grad():
    """Context manager: operations inside build no graph and track no grads."""
    prev = _grad_enabled()
    _state.enabled = False
    try:
        yield
    finally:
        _state.enabled = prev


def _unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum ``grad`` down to ``shape`` (inverse of NumPy broadcasting)."""
    # Sum away leading axes that were added by broadcasting.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Sum over axes that were size-1 in the original operand.
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An n-dimensional array that knows how it was computed."""

    __slots__ = ("data", "grad", "requires_grad", "_parents", "_backward", "_op")

    def __init__(self, data, requires_grad: bool = False, _parents=(), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad) and _grad_enabled()
        self.grad = np.zeros_like(self.data) if self.requires_grad else None
        self._parents = tuple(_parents)
        self._backward = lambda: None
        self._op = _op

    # -- basic properties -------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def item(self) -> float:
        return float(self.data.item())

    def zero_grad(self):
        if self.grad is not None:
            self.grad = np.zeros_like(self.data)

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy(), requires_grad=False)

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}, data={self.data!r})"

    # -- graph plumbing ---------------------------------------------------
    @classmethod
    def _wrap(cls, data, parents, op):
        parents = tuple(p for p in parents if isinstance(p, Tensor))
        req = _grad_enabled() and any(p.requires_grad for p in parents)
        out = cls(data, requires_grad=req, _parents=parents if req else (), _op=op)
        return out

    @staticmethod
    def _accumulate(tensor: "Tensor", grad: np.ndarray):
        if tensor.requires_grad:
            tensor.grad = tensor.grad + _unbroadcast(np.asarray(grad, dtype=np.float64), tensor.shape)

    def backward(self, grad=None):
        """Reverse-mode differentiation from this tensor.

        ``grad`` seeds the adjoint (defaults to ones, so call this on a
        scalar loss). Gradients accumulate into ``.grad`` of every ancestor
        with ``requires_grad=True``.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        topo, visited = [], set()

        def build(t):
            if id(t) not in visited:
                visited.add(id(t))
                for p in t._parents:
                    build(p)
                topo.append(t)

        build(self)
        seed = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
        self.grad = self.grad + _unbroadcast(seed, self.shape)
        for t in reversed(topo):
            t._backward()

    # -- binary ops -------------------------------------------------------
    def _binary(self, other, fwd, d_self, d_other, op):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor._wrap(fwd(self.data, other.data), (self, other), op)

        def _backward():
            if out.grad is None:
                return
            Tensor._accumulate(self, d_self(self.data, other.data, out.data) * out.grad)
            Tensor._accumulate(other, d_other(self.data, other.data, out.data) * out.grad)

        out._backward = _backward
        return out

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b,
                            lambda a, b, o: np.ones_like(o), lambda a, b, o: np.ones_like(o), "add")

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b,
                            lambda a, b, o: np.ones_like(o), lambda a, b, o: -np.ones_like(o), "sub")

    def __rsub__(self, other):
        return Tensor(other).__sub__(self) if not isinstance(other, Tensor) else other.__sub__(self)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b,
                            lambda a, b, o: b, lambda a, b, o: a, "mul")

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b,
                            lambda a, b, o: 1.0 / b, lambda a, b, o: -a / (b * b), "div")

    def __rtruediv__(self, other):
        return Tensor(other).__truediv__(self) if not isinstance(other, Tensor) else other.__truediv__(self)

    def __neg__(self):
        return self * -1.0

    def __pow__(self, power: float):
        if not isinstance(power, (int, float)):
            raise TypeError("TensorForge supports scalar exponents only")
        out = Tensor._wrap(self.data ** power, (self,), "pow")

        def _backward():
            Tensor._accumulate(self, power * (self.data ** (power - 1)) * out.grad)

        out._backward = _backward
        return out

    # -- matmul -----------------------------------------------------------
    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("TensorForge matmul supports 2-D operands (batch by looping)")
        out = Tensor._wrap(self.data @ other.data, (self, other), "matmul")

        def _backward():
            Tensor._accumulate(self, out.grad @ other.data.T)
            Tensor._accumulate(other, self.data.T @ out.grad)

        out._backward = _backward
        return out

    # -- shape ops --------------------------------------------------------
    def transpose(self, axes=None):
        axes = tuple(reversed(range(self.ndim))) if axes is None else tuple(axes)
        out = Tensor._wrap(np.transpose(self.data, axes), (self,), "transpose")
        inv = np.argsort(axes)

        def _backward():
            Tensor._accumulate(self, np.transpose(out.grad, inv))

        out._backward = _backward
        return out

    @property
    def T(self):
        return self.transpose()

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor._wrap(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            Tensor._accumulate(self, out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def __getitem__(self, key):
        out = Tensor._wrap(self.data[key], (self,), "slice")

        def _backward():
            g = np.zeros_like(self.data)
            np.add.at(g, key, out.grad)  # add.at handles repeated indices
            Tensor._accumulate(self, g)

        out._backward = _backward
        return out

    # -- reductions -------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor._wrap(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            Tensor._accumulate(self, np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.size if axis is None else self.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # -- unary elementwise ------------------------------------------------
    def _unary(self, fwd, deriv, op):
        out = Tensor._wrap(fwd(self.data), (self,), op)

        def _backward():
            Tensor._accumulate(self, deriv(self.data, out.data) * out.grad)

        out._backward = _backward
        return out

    def exp(self):
        return self._unary(np.exp, lambda a, o: o, "exp")

    def log(self):
        return self._unary(np.log, lambda a, o: 1.0 / a, "log")

    def sqrt(self):
        return self._unary(np.sqrt, lambda a, o: 0.5 / o, "sqrt")

    def relu(self):
        return self._unary(lambda a: np.maximum(a, 0.0), lambda a, o: (a > 0).astype(np.float64), "relu")

    def tanh(self):
        return self._unary(np.tanh, lambda a, o: 1.0 - o * o, "tanh")

    def sigmoid(self):
        def fwd(a):
            # Numerically stable for large |a|.
            pos = a >= 0
            out = np.empty_like(a)
            out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
            ea = np.exp(a[~pos])
            out[~pos] = ea / (1.0 + ea)
            return out

        return self._unary(fwd, lambda a, o: o * (1.0 - o), "sigmoid")
