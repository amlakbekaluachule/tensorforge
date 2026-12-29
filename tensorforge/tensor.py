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
* Second-order gradients: alongside each NumPy backward rule, every op
  records a *VJP rule* — the same local Jacobian applied to an upstream
  adjoint, but written with Tensor operations on the operand Tensors
  themselves. ``tensorforge.autograd`` drives those rules functionally,
  so an adjoint comes back as a Tensor wired into a fresh graph and can
  be differentiated again: that is all a Hessian (or a Hessian-vector
  product, via Pearlmutter's trick) is. The two rule sets are checked
  against each other — and against finite differences — in the tests.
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


def _unbroadcast_tensor(grad: "Tensor", shape: tuple) -> "Tensor":
    """Tensor-op twin of :func:`_unbroadcast`, used by the VJP rules.

    Because it is built from ``sum``/``reshape`` Tensor ops, gradients flow
    through it, which is exactly what second-order differentiation needs:
    the adjoint of an unbroadcast is a broadcast (``expand``).
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


def _ancestors(root: "Tensor"):
    """All tensors reachable from ``root`` through ``_parents`` (inclusive)."""
    seen, out, stack = set(), [], [root]
    while stack:
        t = stack.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        out.append(t)
        stack.extend(t._parents)
    return out


class Tensor:
    """An n-dimensional array that knows how it was computed."""

    __slots__ = ("data", "grad", "grad_tensor", "requires_grad", "_parents", "_backward", "_vjp", "_op")

    def __init__(self, data, requires_grad: bool = False, _parents=(), _op: str = ""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad) and _grad_enabled()
        self.grad = np.zeros_like(self.data) if self.requires_grad else None
        # When backward(create_graph=True) runs, the adjoint is also kept as a
        # Tensor wired into a new graph here, so it can be differentiated again.
        self.grad_tensor = None
        self._parents = tuple(_parents)
        self._backward = lambda: None
        # _vjp: given the upstream adjoint as a Tensor, return one adjoint
        # Tensor per parent, computed *with Tensor ops* so the result is
        # itself differentiable (this is what makes grad-of-grad work).
        self._vjp = None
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

    def backward(self, grad=None, create_graph: bool = False):
        """Reverse-mode differentiation from this tensor.

        ``grad`` seeds the adjoint (defaults to ones, so call this on a
        scalar loss). Gradients accumulate into ``.grad`` of every ancestor
        with ``requires_grad=True``.

        With ``create_graph=True`` the adjoints are computed with Tensor
        operations (each op's VJP rule) instead of raw NumPy, so every
        ancestor also gets a ``.grad_tensor``: a Tensor that is part of a
        fresh computation graph and can itself be differentiated. That is
        the mechanism behind Hessian-vector products and full Hessians.

        Calling ``backward()`` again on the same graph is well defined:
        leaf gradients accumulate one full call's worth per call (the
        ``create_graph`` path has always behaved this way, and the plain
        path now matches it). Intermediate adjoints are per-call
        quantities, so they are reset at the start of each sweep —
        without that reset the local backward rules would re-read the
        previous call's accumulated ``.grad`` buffers mid-sweep and
        silently return wrong gradients.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if create_graph:
            from .autograd import _adjoint_map  # local: autograd imports Tensor

            seed = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
            adjoints = _adjoint_map(self, grad_outputs=seed)
            for tensor in _ancestors(self):
                adjoint = adjoints.get(id(tensor))
                if adjoint is None or not tensor.requires_grad:
                    continue
                tensor.grad = tensor.grad + adjoint.data
                if tensor.grad_tensor is None:
                    tensor.grad_tensor = adjoint
                else:
                    tensor.grad_tensor = tensor.grad_tensor + adjoint
            return
        topo, visited = [], set()

        def build(t):
            if id(t) not in visited:
                visited.add(id(t))
                for p in t._parents:
                    build(p)
                topo.append(t)

        build(self)
        # Reset the intermediate (non-leaf) adjoints before the sweep:
        # each node's _backward closure reads its own .grad as the
        # upstream adjoint, so a buffer left over from a previous
        # backward() call would be propagated a second time, corrupting
        # every gradient below it. Leaves keep their .grad and
        # accumulate across calls, as documented.
        for t in topo:
            if t._parents and t.grad is not None:
                t.grad = np.zeros_like(t.data)
        seed = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=np.float64)
        self.grad = self.grad + _unbroadcast(seed, self.shape)
        for t in reversed(topo):
            t._backward()

    # -- constructors -------------------------------------------------------
    @classmethod
    def zeros(cls, shape, requires_grad: bool = False) -> "Tensor":
        return cls(np.zeros(shape), requires_grad=requires_grad)

    @classmethod
    def ones(cls, shape, requires_grad: bool = False) -> "Tensor":
        return cls(np.ones(shape), requires_grad=requires_grad)

    @classmethod
    def full(cls, shape, value, requires_grad: bool = False) -> "Tensor":
        return cls(np.full(shape, float(value)), requires_grad=requires_grad)

    @classmethod
    def eye(cls, n: int, requires_grad: bool = False) -> "Tensor":
        return cls(np.eye(n), requires_grad=requires_grad)

    # -- binary ops -------------------------------------------------------
    def _binary(self, other, fwd, d_self, d_other, op, vjp_self=None, vjp_other=None):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor._wrap(fwd(self.data, other.data), (self, other), op)

        def _backward():
            if out.grad is None:
                return
            Tensor._accumulate(self, d_self(self.data, other.data, out.data) * out.grad)
            Tensor._accumulate(other, d_other(self.data, other.data, out.data) * out.grad)

        out._backward = _backward
        if vjp_self is not None and vjp_other is not None:
            def _vjp(g):
                return [_unbroadcast_tensor(vjp_self(g, self, other, out), self.shape),
                        _unbroadcast_tensor(vjp_other(g, self, other, out), other.shape)]

            out._vjp = _vjp
        return out

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b,
                            lambda a, b, o: np.ones_like(o), lambda a, b, o: np.ones_like(o), "add",
                            vjp_self=lambda g, a, b, o: g,
                            vjp_other=lambda g, a, b, o: g)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b,
                            lambda a, b, o: np.ones_like(o), lambda a, b, o: -np.ones_like(o), "sub",
                            vjp_self=lambda g, a, b, o: g,
                            vjp_other=lambda g, a, b, o: g * -1.0)

    def __rsub__(self, other):
        return Tensor(other).__sub__(self) if not isinstance(other, Tensor) else other.__sub__(self)

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b,
                            lambda a, b, o: b, lambda a, b, o: a, "mul",
                            vjp_self=lambda g, a, b, o: g * b,
                            vjp_other=lambda g, a, b, o: g * a)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b,
                            lambda a, b, o: 1.0 / b, lambda a, b, o: -a / (b * b), "div",
                            vjp_self=lambda g, a, b, o: g / b,
                            vjp_other=lambda g, a, b, o: (g * a * -1.0) / (b * b))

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

        def _vjp(g):
            return [g * (self ** (power - 1)) * float(power)]

        out._vjp = _vjp
        return out

    # -- matmul -----------------------------------------------------------
    def __matmul__(self, other):
        """Matrix product with NumPy broadcasting over batch axes.

        Supports 2-D @ 2-D, batched (B, n, m) @ (B, m, p), and a batched
        operand against a single matrix, e.g. (B, T, D) @ (D, E) — the
        shapes attention and batched linear layers need. For operands
        ``A`` (..., n, m) and ``B`` (..., m, p) the adjoints are
        ``dA = G @ B^T`` and ``dB = A^T @ G`` with the last two axes swapped,
        unbroadcast back to each operand's shape.
        """
        other = other if isinstance(other, Tensor) else Tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("TensorForge matmul needs operands with ndim >= 2")
        out = Tensor._wrap(self.data @ other.data, (self, other), "matmul")

        def _backward():
            Tensor._accumulate(self, out.grad @ np.swapaxes(other.data, -1, -2))
            Tensor._accumulate(other, np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _backward

        def _vjp(g):
            return [_unbroadcast_tensor(g @ other.swapaxes(-1, -2), self.shape),
                    _unbroadcast_tensor(self.swapaxes(-1, -2) @ g, other.shape)]

        out._vjp = _vjp
        return out

    # -- shape ops --------------------------------------------------------
    def transpose(self, axes=None):
        if axes is None:
            axes = tuple(reversed(range(self.ndim)))
        axes = tuple(a % self.ndim for a in axes)
        out = Tensor._wrap(np.transpose(self.data, axes), (self,), "transpose")
        inv = tuple(np.argsort(axes))

        def _backward():
            Tensor._accumulate(self, np.transpose(out.grad, inv))

        out._backward = _backward

        def _vjp(g):
            return [g.transpose(inv)]

        out._vjp = _vjp
        return out

    @property
    def T(self):
        return self.transpose()

    def swapaxes(self, axis1: int, axis2: int) -> "Tensor":
        axes = list(range(self.ndim))
        a1, a2 = axis1 % self.ndim, axis2 % self.ndim
        axes[a1], axes[a2] = axes[a2], axes[a1]
        return self.transpose(tuple(axes))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor._wrap(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            Tensor._accumulate(self, out.grad.reshape(self.shape))

        out._backward = _backward

        def _vjp(g):
            return [g.reshape(self.shape)]

        out._vjp = _vjp
        return out

    def expand(self, shape) -> "Tensor":
        """Broadcast this tensor to ``shape`` (forward: ``np.broadcast_to``).

        The adjoint of a broadcast is a sum over the broadcast axes — the
        same unbroadcasting every binary op relies on.
        """
        shape = tuple(shape)
        out = Tensor._wrap(np.array(np.broadcast_to(self.data, shape)), (self,), "expand")

        def _backward():
            Tensor._accumulate(self, _unbroadcast(out.grad, self.shape))

        out._backward = _backward

        def _vjp(g):
            return [_unbroadcast_tensor(g, self.shape)]

        out._vjp = _vjp
        return out

    @staticmethod
    def _scatter_add(shape, key, values: "Tensor") -> "Tensor":
        """Zeros of ``shape`` with ``values`` added at ``key`` (``np.add.at``).

        This is the adjoint operation of slicing: if ``y = x[key]`` then
        ``dx = scatter_add(x.shape, key, dy)``. Repeated indices accumulate,
        which is what embedding-gradient and fancy-index gradients require.
        Its own VJP is a slice, so the pair is second-order safe.
        """
        data = np.zeros(shape, dtype=np.float64)
        np.add.at(data, key, values.data)
        out = Tensor._wrap(data, (values,), "scatter_add")

        def _backward():
            Tensor._accumulate(values, out.grad[key])

        out._backward = _backward

        def _vjp(g):
            return [g[key]]

        out._vjp = _vjp
        return out

    def __getitem__(self, key):
        out = Tensor._wrap(self.data[key], (self,), "slice")

        def _backward():
            g = np.zeros_like(self.data)
            np.add.at(g, key, out.grad)  # add.at handles repeated indices
            Tensor._accumulate(self, g)

        out._backward = _backward

        def _vjp(g):
            return [Tensor._scatter_add(self.shape, key, g)]

        out._vjp = _vjp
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

        def _vjp(g):
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else tuple(axis)
                shape = list(self.shape)
                for a in sorted(x % self.ndim for x in axes):
                    shape[a] = 1
                g = g.reshape(shape)
            return [g.expand(self.shape)]

        out._vjp = _vjp
        return out

    def mean(self, axis=None, keepdims=False):
        if axis is None:
            n = self.size
        else:
            axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            n = 1
            for a in axes:
                n *= self.shape[a]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # -- unary elementwise ------------------------------------------------
    def _unary(self, fwd, deriv, op, vjp=None):
        out = Tensor._wrap(fwd(self.data), (self,), op)

        def _backward():
            Tensor._accumulate(self, deriv(self.data, out.data) * out.grad)

        out._backward = _backward
        if vjp is not None:
            def _vjp(g):
                return [vjp(g, self, out)]

            out._vjp = _vjp
        return out

    def exp(self):
        return self._unary(np.exp, lambda a, o: o, "exp",
                           vjp=lambda g, x, o: g * o)

    def log(self):
        return self._unary(np.log, lambda a, o: 1.0 / a, "log",
                           vjp=lambda g, x, o: g / x)

    def sqrt(self):
        return self._unary(np.sqrt, lambda a, o: 0.5 / o, "sqrt",
                           vjp=lambda g, x, o: (g * 0.5) / o)

    def relu(self):
        return self._unary(lambda a: np.maximum(a, 0.0),
                           lambda a, o: (a > 0).astype(np.float64), "relu",
                           vjp=lambda g, x, o: g * Tensor((x.data > 0).astype(np.float64)))

    def tanh(self):
        return self._unary(np.tanh, lambda a, o: 1.0 - o * o, "tanh",
                           vjp=lambda g, x, o: g * (1.0 - o * o))

    def sigmoid(self):
        def fwd(a):
            # Numerically stable for large |a|.
            pos = a >= 0
            out = np.empty_like(a)
            out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
            ea = np.exp(a[~pos])
            out[~pos] = ea / (1.0 + ea)
            return out

        return self._unary(fwd, lambda a, o: o * (1.0 - o), "sigmoid",
                           vjp=lambda g, x, o: g * o * (1.0 - o))

    # -- composite activations (built from primitives, so their gradients --
    #    first and second order alike -- come from the primitive rules) ----
    def silu(self):
        """SiLU / swish: ``x * sigmoid(x)`` (Elfwing et al., 2018; used in LLaMA MLPs)."""
        return self * self.sigmoid()

    def gelu(self):
        """GELU, tanh approximation (Hendrycks & Gimpel, 2016).

        ``0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 x^3) ))`` — the
        form used by BERT/GPT implementations. Written entirely from
        primitive ops, so it inherits exact first- and second-order
        gradients from them.
        """
        inner = (self + (self ** 3) * 0.044715) * np.sqrt(2.0 / np.pi)
        return (self * 0.5) * (inner.tanh() + 1.0)

    def maximum(self, other):
        """Elementwise maximum with a Tensor or scalar (ties split evenly)."""
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor._wrap(np.maximum(self.data, other.data), (self, other), "maximum")

        def _backward():
            gt = (self.data > other.data).astype(np.float64)
            eq = (self.data == other.data).astype(np.float64)
            Tensor._accumulate(self, (gt + 0.5 * eq) * out.grad)
            Tensor._accumulate(other, ((1.0 - gt) - 0.5 * eq) * out.grad)

        out._backward = _backward

        def _vjp(g):
            gt = Tensor((self.data > other.data).astype(np.float64))
            eq = Tensor((self.data == other.data).astype(np.float64))
            return [_unbroadcast_tensor(g * (gt + eq * 0.5), self.shape),
                    _unbroadcast_tensor(g * (1.0 - gt - eq * 0.5), other.shape)]

        out._vjp = _vjp
        return out

    def clip(self, lo: float, hi: float):
        """Clamp values to ``[lo, hi]``; gradient is 1 inside, 0 outside."""
        out = Tensor._wrap(np.clip(self.data, lo, hi), (self,), "clip")

        def _backward():
            inside = ((self.data >= lo) & (self.data <= hi)).astype(np.float64)
            Tensor._accumulate(self, inside * out.grad)

        out._backward = _backward

        def _vjp(g):
            inside = Tensor(((self.data >= lo) & (self.data <= hi)).astype(np.float64))
            return [g * inside]

        out._vjp = _vjp
        return out

    def var(self, axis=None, keepdims: bool = False):
        """Variance along ``axis`` (population, ddof=0), from primitives."""
        centred = self - self.mean(axis=axis, keepdims=True)
        return (centred * centred).mean(axis=axis, keepdims=keepdims)

    def std(self, axis=None, keepdims: bool = False):
        return self.var(axis=axis, keepdims=keepdims).sqrt()
