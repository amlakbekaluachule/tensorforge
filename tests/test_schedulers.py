"""LR schedulers pinned against hand-computed values, plus OneCycleLR.

Wave 3 closes the scheduler set with OneCycleLR (Smith & Topin, 2019)
and pins *all* the step-driven schedules against values computed by
hand from their defining formulas — not re-derived from the code — at
probe steps on both sides of every phase boundary.  A final test checks
the consumer contract: the optimizer actually spends the lr the
scheduler publishes, step by step, and a one-cycle training run on a
toy problem lands under a stated loss bound.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorforge import MLP, OneCycleLR, SGD, StepLR, Tensor, WarmupCosineLR, mse_loss


def _scalar_opt(lr):
    p = Tensor(np.array([1.0]), requires_grad=True)
    return SGD([p], lr=lr), p


def _lr_after_steps(sched, n):
    for _ in range(n):
        sched.step()
    return sched.optimizer.lr


# ---------------------------------------------------------------------------
# OneCycleLR — hand-computed probes (cosine strategy)
# max_lr=0.1, div=25 -> initial 0.004; final_div=1e4 -> final 4e-7.
# total=100, pct_start=0.3 -> warmup is steps [0, 30), anneal [30, 100].
# ---------------------------------------------------------------------------

def _onecycle_cos():
    opt, _ = _scalar_opt(0.1)
    return OneCycleLR(opt, total_steps=100, pct_start=0.3,
                      div_factor=25.0, final_div_factor=1e4)


def test_onecycle_starts_at_divided_lr_on_construction():
    sched = _onecycle_cos()
    assert sched.optimizer.lr == pytest.approx(0.004, rel=1e-12)
    assert sched.get_lr() == pytest.approx(0.004, rel=1e-12)


def test_onecycle_cosine_warmup_midpoint():
    # t=15 is halfway up the cosine ramp: 0.004 + 0.5*(0.1-0.004)*(1-cos(pi/2))
    sched = _onecycle_cos()
    assert _lr_after_steps(sched, 15) == pytest.approx(0.052, rel=1e-9)


def test_onecycle_peaks_at_max_lr_at_pct_start():
    sched = _onecycle_cos()
    assert _lr_after_steps(sched, 30) == pytest.approx(0.1, rel=1e-12)


def test_onecycle_cosine_anneal_midpoint():
    # t=65: anneal progress (65-30)/70 = 0.5 -> 0.1 + 0.5*(4e-7-0.1)*(1-cos(pi/2))
    sched = _onecycle_cos()
    expected = 0.1 + 0.5 * (4e-7 - 0.1)
    assert _lr_after_steps(sched, 65) == pytest.approx(expected, rel=1e-9)


def test_onecycle_ends_at_final_lr_and_stays_there():
    sched = _onecycle_cos()
    assert _lr_after_steps(sched, 100) == pytest.approx(4e-7, rel=1e-9)
    assert _lr_after_steps(sched, 50) == pytest.approx(4e-7, rel=1e-9)


def test_onecycle_linear_strategy_probes():
    # max_lr=0.2, div=10 -> initial 0.02; final_div=100 -> final 2e-4.
    # total=50, pct_start=0.2 -> warmup [0,10), anneal [10,50].
    opt, _ = _scalar_opt(0.2)
    sched = OneCycleLR(opt, total_steps=50, pct_start=0.2, div_factor=10.0,
                       final_div_factor=100.0, anneal_strategy="linear")
    assert sched.optimizer.lr == pytest.approx(0.02, rel=1e-12)
    assert _lr_after_steps(sched, 5) == pytest.approx(0.11, rel=1e-9)    # halfway up
    assert _lr_after_steps(sched, 5) == pytest.approx(0.2, rel=1e-12)    # peak at t=10
    assert _lr_after_steps(sched, 20) == pytest.approx(0.1001, rel=1e-9)  # anneal midpoint t=30
    assert _lr_after_steps(sched, 20) == pytest.approx(2e-4, rel=1e-9)   # final at t=50


def test_onecycle_rejects_bad_arguments():
    opt, _ = _scalar_opt(0.1)
    with pytest.raises(ValueError):
        OneCycleLR(opt, total_steps=0)
    with pytest.raises(ValueError):
        OneCycleLR(opt, total_steps=10, pct_start=1.0)
    with pytest.raises(ValueError):
        OneCycleLR(opt, total_steps=10, anneal_strategy="sqrt")


# ---------------------------------------------------------------------------
# StepLR / WarmupCosineLR — full hand-computed probe sequences
# ---------------------------------------------------------------------------

def test_step_lr_hand_computed_sequence():
    # base 0.05, step_size 3, gamma 0.1: drops after steps 3 and 6.
    opt, _ = _scalar_opt(0.05)
    sched = StepLR(opt, step_size=3, gamma=0.1)
    expected = [0.05, 0.05, 0.05, 0.005, 0.005, 0.005, 0.0005, 0.0005]
    got = [sched.get_lr()] + [_lr_after_steps(sched, 1) for _ in range(7)]
    assert got == pytest.approx(expected, rel=1e-9)


def test_warmup_cosine_hand_computed_probes():
    # base 0.12, warmup 4, total 12, eta_min 0.
    opt, _ = _scalar_opt(0.12)
    sched = WarmupCosineLR(opt, warmup_steps=4, total_steps=12, eta_min=0.0)
    probes = {0: 0.0, 2: 0.06, 4: 0.12, 8: 0.06, 12: 0.0, 20: 0.0}
    stepped = 0
    for t in sorted(probes):
        if t == 0:
            # The library convention: get_lr() is the t=0 value; the
            # scheduler only writes optimizer.lr from the first step().
            assert sched.get_lr() == pytest.approx(probes[t], rel=1e-9)
            continue
        _lr_after_steps(sched, t - stepped)
        stepped = t
        assert sched.optimizer.lr == pytest.approx(probes[t], rel=1e-9), f"t={t}"


# ---------------------------------------------------------------------------
# Consumer contract: the optimizer spends exactly the published lr
# ---------------------------------------------------------------------------

def test_optimizer_consumes_scheduler_lr_step_by_step():
    # Constant gradient 2.0, plain SGD: each step moves p by -lr * 2.0.
    # StepLR base 1.0, step_size 2, gamma 0.5 -> lrs spent: 1, 1, 0.5, 0.5, 0.25
    p = Tensor(np.array([10.0]), requires_grad=True)
    opt = SGD([p], lr=1.0)
    sched = StepLR(opt, step_size=2, gamma=0.5)
    expected_lrs = [1.0, 1.0, 0.5, 0.5, 0.25]
    for lr in expected_lrs:
        assert opt.lr == pytest.approx(lr, rel=1e-12)
        p.grad = np.array([2.0])
        before = p.data.copy()
        opt.step()
        assert before - p.data == pytest.approx([2.0 * lr], rel=1e-9)
        sched.step()


# ---------------------------------------------------------------------------
# Training run: one-cycle on a toy problem reaches the stated bound
# ---------------------------------------------------------------------------

def test_onecycle_training_run_reaches_loss_bound():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 2))
    y = (X[:, 0] ** 2 + 0.5 * X[:, 1]).reshape(-1, 1)
    model = MLP([2, 32, 1], activation="relu", seed=0)
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    total = 400
    sched = OneCycleLR(opt, total_steps=total, pct_start=0.2)
    x_t, y_t = Tensor(X), Tensor(y)
    initial = float(mse_loss(model(x_t), y_t).data)
    for _ in range(total):
        opt.zero_grad()
        loss = mse_loss(model(x_t), y_t)
        loss.backward()
        opt.step()
        sched.step()
    final = float(mse_loss(model(x_t), y_t).data)
    assert final < 0.02, f"final MSE {final:.4f} (initial {initial:.4f})"
    assert final < initial / 20.0
