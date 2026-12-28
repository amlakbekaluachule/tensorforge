"""Finite-difference checks for the ops the rest of the suite had not
covered, plus the losses as whole functions.

Every entry runs the engine's analytic gradient against central finite
differences (``gradcheck``).  Two entries are regression tests for bugs
this sweep found: ``mean`` over a tuple of axes crashed outright, and
``huber_loss`` returned a NaN gradient at an exactly-zero residual
(its |x| was built from ``sqrt(x^2)``, whose derivative is infinite at
the origin and multiplied the zero upstream gradient into NaN).
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorforge import Tensor, gradcheck
from tensorforge.losses import (
    binary_cross_entropy_with_logits,
    cross_entropy_loss,
    huber_loss,
    log_softmax,
    mse_loss,
    softmax,
)

rng = np.random.default_rng(11)


def check(fn, *arrays, tol=1e-5):
    ok, err = gradcheck(fn, [a.copy() for a in arrays], tol=tol)
    assert ok, f"max relative gradient error {err:.3e}"


def test_pow_variants_gradcheck():
    x = rng.uniform(0.4, 1.8, size=(3, 4))
    check(lambda a: (a ** 2).sum(), x)
    check(lambda a: (a ** 3).sum(), x)
    check(lambda a: (a ** 0.5).sum(), x)          # fractional: positive base
    check(lambda a: (a ** -1).sum(), x)
    check(lambda a: (a ** -2).sum(), x)


def test_sqrt_log_exp_gradcheck():
    x = rng.uniform(0.3, 2.5, size=(3, 4))
    check(lambda a: a.sqrt().sum(), x)
    check(lambda a: a.log().sum(), x)
    check(lambda a: (a * 0.3).exp().sum(), x)    # scaled: keeps exp in range
    check(lambda a: (a.log() * a).sum(), x)       # composite x log x


def test_div_and_reverse_ops_gradcheck():
    a = rng.normal(size=(4, 3))
    b = rng.uniform(0.5, 1.5, size=(3,))
    check(lambda x, y: (x / y).sum(), a, b)       # broadcast division
    check(lambda x: (2.0 - x).sum(), a)           # __rsub__
    check(lambda x: (3.0 / (x * x + 1.5)).sum(), a)  # __rtruediv__ path
    check(lambda x: (-x).sum() + (x * -2.0).sum(), a)


def test_slicing_variants_gradcheck():
    x = rng.normal(size=(6, 4))
    check(lambda a: a[::2].sum() * 1.7, x)                    # step slice
    check(lambda a: (a[-1] * a[0]).sum(), x)                  # negative index
    check(lambda a: (a[1:4, ::-1]).sum(), x)                  # reversed slice
    idx = np.array([0, 0, 2, 2, 2, 5])
    check(lambda a: (a[idx] * a[idx]).sum(), x)               # repeated fancy indices
    check(lambda a: a[:, [3, 1, 1]].sum(), x)                 # column fancy index


def test_tuple_axis_reductions_gradcheck():
    x = rng.normal(size=(3, 4, 5))
    check(lambda a: a.sum(axis=(0, 2)).sum(), x)
    check(lambda a: a.sum(axis=(0, 2), keepdims=True).sum(), x)
    check(lambda a: a.mean(axis=(0, 2)).sum(), x)             # crashed before the fix
    check(lambda a: a.mean(axis=-1).sum(), x)
    check(lambda a: (a.mean(axis=(1,), keepdims=True) * a).sum(), x)


def test_transpose_permutation_gradcheck():
    x = rng.normal(size=(2, 3, 4))
    check(lambda a: (a.transpose((1, 2, 0)) * a.transpose((1, 2, 0))).sum(), x)
    check(lambda a: a.swapaxes(0, 2).sum(), x)


def test_losses_gradcheck():
    pred = rng.normal(size=(5, 4))
    target = rng.normal(size=(5, 4))
    check(lambda p: mse_loss(p, target), pred)
    logits = rng.normal(size=(5, 4))
    labels = np.array([0, 1, 2, 3, 1])
    check(lambda l: cross_entropy_loss(l, labels), logits)
    check(lambda l: log_softmax(l, axis=1).sum(), logits)
    z = rng.uniform(0.0, 1.0, size=(5, 4))
    check(lambda l: binary_cross_entropy_with_logits(l, z), logits)
    # A plain .sum() of a softmax is a constant (each slice sums to 1),
    # which makes relative-error gradcheck meaningless; probe with a
    # fixed random weighting instead.
    w = rng.normal(size=(5, 4))
    check(lambda l: (softmax(l, axis=0) * Tensor(w)).sum(), logits)
    check(lambda l: (softmax(l, axis=1) * Tensor(w)).sum(), logits)


def test_bce_at_saturated_logits_is_exact():
    # At |logit| = 30 finite differences see only rounding noise, so
    # check the closed form instead: d loss/d logit = sigmoid(x) - z,
    # and the loss itself stays finite (no overflow, no NaN).
    x = Tensor(np.array([[30.0, -30.0]]), requires_grad=True)
    loss = binary_cross_entropy_with_logits(x, np.array([[1.0, 0.0]]))
    assert np.isfinite(loss.item()) and loss.item() < 1e-12
    loss.backward()
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    assert x.grad[0, 0] == pytest.approx((sig(30.0) - 1.0) / 2, abs=1e-15)
    assert x.grad[0, 1] == pytest.approx((sig(-30.0) - 0.0) / 2, abs=1e-15)


def test_huber_gradcheck_and_zero_residual():
    pred = rng.normal(size=(4, 3)) + np.array([0.7])
    target = rng.normal(size=(4, 3))
    check(lambda p: huber_loss(p, target, delta=0.8), pred)
    # Exactly-zero residual: the gradient must be 0 and finite, not NaN.
    p = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    loss = huber_loss(p, np.array([1.0, 3.0]))
    loss.backward()
    assert np.isfinite(p.grad).all()
    assert p.grad[0] == pytest.approx(0.0)
    assert p.grad[1] == pytest.approx(-0.5)   # mean over 2 elements


def test_softmax_saturation_is_stable():
    # Softmax of widely separated logits: probabilities saturate to
    # 0/1 without NaN or inf in value or gradient.
    x = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    probs = softmax(x, axis=1)
    assert np.isfinite(probs.data).all()
    assert probs.data[0, 0] == pytest.approx(1.0)
    assert probs.data[0, 2] == pytest.approx(0.0)
    probs.sum().backward()
    assert np.isfinite(x.grad).all()
