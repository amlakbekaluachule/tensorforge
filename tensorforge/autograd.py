"""Functional differentiation: ``grad``, ``jacobian``, ``hessian``, ``hvp``.

The imperative ``Tensor.backward()`` fills ``.grad`` with NumPy arrays. This
module exposes the same reverse-mode machinery *functionally*: adjoints are
computed with Tensor operations (each op's VJP rule), so a gradient is
itself a node in a computation graph. Differentiating a gradient therefore
works exactly like differentiating anything else — that is double backward,
and it is what powers Hessian-vector products (Pearlmutter, 1994) and full
Hessians without ever materialising a Jacobian by hand.

Semantics mirror PyTorch's ``torch.autograd.grad``:

* ``gradients(output, inputs)`` returns one adjoint per input (or ``None``
  for an input the output does not depend on).
* ``create_graph=True`` keeps the adjoint graph alive so the returned
  tensors can be differentiated again; with ``False`` they are detached.
* Every op used between ``inputs`` and ``output`` must define a VJP rule.
  All TensorForge ops do; hitting one that does not raises ``RuntimeError``
  naming the op instead of silently returning a wrong gradient.
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def _topological_order(root: Tensor):
    """Nodes of the graph above ``root``, parents before children."""
    topo, visited = [], set()

    def build(t):
        if id(t) not in visited:
            visited.add(id(t))
            for p in t._parents:
                build(p)
            topo.append(t)

    build(root)
    return topo


def _adjoint_map(output: Tensor, grad_outputs=None) -> dict:
    """Adjoints of ``output`` for every ancestor, keyed by ``id(tensor)``.

    This is the engine room: a reverse topological sweep that applies each
    node's VJP rule to its adjoint and accumulates the results into its
    parents. Because the VJP rules are Tensor expressions, every adjoint
    in the returned map is part of a live graph whenever the forward pass
    was — which is precisely what makes the map differentiable again.
    """
    topo = _topological_order(output)
    seed = (np.ones_like(output.data) if grad_outputs is None
            else np.asarray(grad_outputs, dtype=np.float64))
    adjoints: dict[int, Tensor] = {id(output): Tensor(seed)}
    for node in reversed(topo):
        adjoint = adjoints.get(id(node))
        if adjoint is None or not node._parents:
            continue
        if node._vjp is None:
            raise RuntimeError(
                f"op {node._op!r} does not define a VJP rule, so gradients "
                "through it cannot be computed functionally (needed for "
                "create_graph / second-order differentiation)")
        parent_adjoints = node._vjp(adjoint)
        if len(parent_adjoints) != len(node._parents):
            raise RuntimeError(f"VJP of op {node._op!r} returned "
                               f"{len(parent_adjoints)} adjoints for "
                               f"{len(node._parents)} parents")
        for parent, parent_adjoint in zip(node._parents, parent_adjoints):
            if parent_adjoint is None:
                continue
            if id(parent) in adjoints:
                adjoints[id(parent)] = adjoints[id(parent)] + parent_adjoint
            else:
                adjoints[id(parent)] = parent_adjoint
    return adjoints


def gradients(output: Tensor, inputs, grad_outputs=None, create_graph: bool = False):
    """Reverse-mode adjoints of ``output`` w.r.t. each tensor in ``inputs``.

    Returns a dict mapping each requested input tensor to its adjoint
    Tensor (or ``None`` when the output does not depend on it). Prefer
    :func:`grad` for the list-in/list-out form.
    """
    if isinstance(inputs, Tensor):
        inputs = [inputs]
    inputs = list(inputs)
    adjoints = _adjoint_map(output, grad_outputs=grad_outputs)
    return {t: adjoints.get(id(t)) for t in inputs}


def grad(output: Tensor, inputs, grad_outputs=None, create_graph: bool = False):
    """Gradient of ``output`` w.r.t. ``inputs`` as a list of Tensors.

    ``grad(f(x), [x])`` is the functional twin of ``f(x).backward()`` +
    reading ``x.grad``, except the result is a Tensor: pass
    ``create_graph=True`` and it can be differentiated again.
    """
    if isinstance(inputs, Tensor):
        inputs = [inputs]
    inputs = list(inputs)
    adjoints = gradients(output, inputs, grad_outputs=grad_outputs,
                         create_graph=create_graph)
    out = []
    for t in inputs:
        adjoint = adjoints.get(t)
        if adjoint is None:
            out.append(None)
        elif create_graph:
            out.append(adjoint)
        else:
            out.append(Tensor(adjoint.data.copy()))
    return out


def jacobian(fn, x: Tensor) -> Tensor:
    """Full Jacobian of a vector-valued ``fn`` at ``x`` (rows = outputs).

    Computed as one reverse pass per output component, differentiating the
    (graph-connected) gradient of each component sum... precisely: for each
    output index ``i`` we take ``grad`` of ``fn(x)[i]``. Cost is
    ``O(n_outputs)`` backward passes — fine for the small dense Jacobians
    this library targets, and exact (no finite-difference error).
    """
    x = x if isinstance(x, Tensor) else Tensor(x, requires_grad=True)
    y = fn(x)
    rows = []
    flat = y.reshape(-1)
    for i in range(flat.size):
        gi = grad(flat[i], [x])[0]
        rows.append(np.zeros_like(x.data) if gi is None else gi.data.reshape(-1))
    return Tensor(np.stack(rows).reshape(y.shape + x.shape))


def hessian(fn, x: Tensor) -> Tensor:
    """Full Hessian of a scalar-valued ``fn`` at a vector ``x``.

    First takes ``g = grad(fn, x, create_graph=True)`` — a Tensor — then
    differentiates each component ``g[i]`` once more. The result is exact
    (up to float64 round-off), symmetric for twice-differentiable ``fn``,
    and costs ``O(n)`` backward passes for an ``n``-vector input.
    """
    if x.ndim != 1:
        raise ValueError("hessian expects a 1-D input vector")
    x = x if x.requires_grad else Tensor(x.data, requires_grad=True)
    g = grad(fn(x), [x], create_graph=True)[0]
    if g is None:
        return Tensor(np.zeros((x.size, x.size)))
    rows = []
    for i in range(x.size):
        row = grad(g[i], [x])[0]
        rows.append(np.zeros(x.size) if row is None else row.data.reshape(-1))
    return Tensor(np.stack(rows))


def hvp(fn, x: Tensor, v) -> Tensor:
    """Hessian-vector product ``H @ v`` without forming ``H`` (Pearlmutter).

    One forward-over-reverse trick: differentiate the scalar ``g . v``
    where ``g = grad(fn, x, create_graph=True)``. Two backward passes
    total, ``O(1)`` memory in the size of ``H`` — the standard way to run
    Newton-CG and curvature probes on models far too large for a dense
    Hessian.
    """
    x = x if x.requires_grad else Tensor(x.data, requires_grad=True)
    v = v if isinstance(v, Tensor) else Tensor(np.asarray(v, dtype=np.float64))
    if v.shape != x.shape:
        raise ValueError(f"v must match x's shape {x.shape}, got {v.shape}")
    g = grad(fn(x), [x], create_graph=True)[0]
    if g is None:
        return Tensor(np.zeros_like(x.data))
    return grad((g * v).sum(), [x])[0]


def grad_norm(params) -> float:
    """Euclidean norm of the stacked ``.grad`` arrays (0.0 if none set)."""
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(np.sum(p.grad ** 2))
    return float(np.sqrt(total))


def clip_grad_norm_(params, max_norm: float) -> float:
    """Rescale ``.grad`` in place so the global norm is at most ``max_norm``.

    Returns the pre-clipping norm (the number training logs usually want).
    """
    norm = grad_norm(params)
    if norm > max_norm:
        scale = max_norm / norm
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
    return norm
