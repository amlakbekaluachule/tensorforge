"""Repeated ``backward()`` on one graph must accumulate leaf gradients
exactly — one full call's worth per call.

Regression tests for a real bug: the plain (NumPy) backward sweep reads
each intermediate node's ``.grad`` as its upstream adjoint, but nothing
reset those buffers between calls. A second ``backward()`` therefore
re-propagated the first call's adjoints on top of the new ones and
silently returned wrong gradients — e.g. for ``y = sum(3 * x * x)`` at
``x = [2, 3]`` the first call gave the correct ``[12, 18]`` and the
second produced ``[60, 90]`` instead of accumulating to ``[24, 36]``.
The ``create_graph=True`` path (fresh adjoints per call by construction)
always behaved correctly; these tests pin the plain path to match it.
"""

import numpy as np

from tensorforge import Tensor
from tensorforge.checkpoint import checkpoint
from tensorforge.nn import Linear


def _run_twice(build):
    """Gradients of a fresh graph after one backward vs after two."""
    leaves1, loss1 = build()
    loss1.backward()
    once = [leaf.grad.copy() for leaf in leaves1]
    leaves2, loss2 = build()
    loss2.backward()
    loss2.backward()
    twice = [leaf.grad.copy() for leaf in leaves2]
    return once, twice


def test_repeated_backward_shared_node():
    def build():
        x = Tensor(np.array([2.0, 3.0]), requires_grad=True)
        return [x], ((x * x) * 3).sum()  # dy/dx = 6x = [12, 18]

    once, twice = _run_twice(build)
    assert np.allclose(once[0], [12.0, 18.0])
    assert np.allclose(twice[0], [24.0, 36.0])


def test_repeated_backward_branching_graph():
    def build():
        rng = np.random.default_rng(0)
        x = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
        w = Tensor(rng.normal(size=(4, 2)), requires_grad=True)
        h = (x @ w).tanh()
        # h feeds two branches; x is shared by a third path.
        loss = (h * h).sum() + h.sum() + (x * x).sum()
        return [x, w], loss

    once, twice = _run_twice(build)
    for one, two in zip(once, twice):
        assert np.allclose(two, 2.0 * one)


def test_repeated_backward_intermediate_grad_is_per_call():
    # After two calls an intermediate's .grad must equal its single-call
    # value (it is a per-call adjoint), not an accumulation of both.
    x = Tensor(np.array([2.0]), requires_grad=True)
    mid = x * x          # d loss/d mid = 3 (from the * 3 below)
    loss = (mid * 3).sum()
    loss.backward()
    assert np.allclose(mid.grad, [3.0])
    loss.backward()
    assert np.allclose(mid.grad, [3.0])
    assert np.allclose(x.grad, [24.0])  # leaf accumulated: 2 calls * 12


def test_repeated_backward_matches_create_graph_path():
    def build():
        x = Tensor(np.array([1.5, -0.5]), requires_grad=True)
        return x, ((x ** 3) + (x * x).sum() * x).sum()

    x1, loss1 = build()
    loss1.backward()
    loss1.backward()
    x2, loss2 = build()
    loss2.backward(create_graph=True)
    loss2.backward(create_graph=True)
    assert np.allclose(x1.grad, x2.grad)


def test_repeated_backward_through_checkpoint():
    # The checkpoint node's _backward reads its own .grad; the reset
    # must not break recompute-on-backward, and a second call must add
    # exactly one more call's worth of parameter gradient.
    def build():
        rng = np.random.default_rng(3)
        lin = Linear(3, 3, rng=rng)
        x = Tensor(rng.normal(size=(2, 3)), requires_grad=True)
        out = checkpoint(lin, x)
        return [x, *lin.parameters()], (out * out).sum() + out.sum()

    once, twice = _run_twice(build)
    for one, two in zip(once, twice):
        assert np.allclose(two, 2.0 * one)
