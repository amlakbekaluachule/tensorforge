"""Optimizers and learning-rate schedules: exact step arithmetic + behaviour."""

import numpy as np
import pytest

from tensorforge import (
    Adam,
    AdamW,
    CosineAnnealingLR,
    LinearWarmupDecayLR,
    ReduceLROnPlateau,
    SGD,
    StepLR,
    Tensor,
    WarmupCosineLR,
)


def quadratic_param(value=1.0):
    """A parameter whose loss is p^2, so its gradient is exactly 2p."""
    p = Tensor([value], requires_grad=True)
    return p


def set_grad(p, value):
    p.grad = np.array([value], dtype=np.float64)


# -- SGD variants --------------------------------------------------------------

def test_sgd_nesterov_first_step_exact():
    p = quadratic_param(1.0)
    opt = SGD([p], lr=0.1, momentum=0.9, nesterov=True)
    set_grad(p, 2.0)
    opt.step()
    # v = 0.9*0 + 2 = 2; direction = g + mu*v = 2 + 1.8 = 3.8; p -= 0.1 * 3.8.
    assert p.data == pytest.approx([1.0 - 0.38])


def test_sgd_nesterov_converges_faster_than_plain_on_quadratic():
    def run(nesterov):
        p = quadratic_param(5.0)
        opt = SGD([p], lr=0.05, momentum=0.9, nesterov=nesterov)
        for _ in range(60):
            opt.zero_grad()
            (p * p).sum().backward()
            opt.step()
        return abs(p.data[0])

    assert run(True) < run(False)
    assert run(True) < 0.05


def test_sgd_no_momentum_plain_step():
    p = quadratic_param(2.0)
    opt = SGD([p], lr=0.1)
    set_grad(p, 4.0)
    opt.step()
    assert p.data == pytest.approx([2.0 - 0.4])


# -- AdamW ---------------------------------------------------------------------

def test_adamw_decays_even_with_zero_gradient():
    # The defining AdamW property: decay is decoupled from the gradient,
    # so a parameter with no gradient signal still shrinks toward zero.
    p = quadratic_param(2.0)
    opt = AdamW([p], lr=0.1, weight_decay=0.05)
    set_grad(p, 0.0)
    opt.step()
    assert p.data == pytest.approx([2.0 * (1 - 0.1 * 0.05)])


def test_adam_coupled_decay_is_rescaled_by_adam():
    # Coupled Adam+L2 with zero data-gradient: the "gradient" is wd * p,
    # and Adam's normalisation turns the step into ~lr regardless of wd —
    # a visibly different (and wd-insensitive) amount of decay than AdamW.
    p = quadratic_param(2.0)
    opt = Adam([p], lr=0.1, weight_decay=0.05)
    set_grad(p, 0.0)
    opt.step()
    moved = 2.0 - p.data[0]
    assert moved == pytest.approx(0.1, abs=1e-6)          # ~lr, not lr*wd*p
    p_w = quadratic_param(2.0)
    opt_w = AdamW([p_w], lr=0.1, weight_decay=0.05)
    set_grad(p_w, 0.0)
    opt_w.step()
    assert 2.0 - p_w.data[0] == pytest.approx(0.1 * 0.05 * 2.0)  # lr*wd*p exactly


def test_adamw_trains_quadratic():
    p = quadratic_param(3.0)
    opt = AdamW([p], lr=0.05, weight_decay=0.01)
    for _ in range(200):
        opt.zero_grad()
        (p * p).sum().backward()
        opt.step()
    assert abs(p.data[0]) < 0.05


# -- Schedules: exact values ---------------------------------------------------

def test_cosine_annealing_values():
    p = quadratic_param()
    opt = SGD([p], lr=0.1)
    sched = CosineAnnealingLR(opt, T_max=10, eta_min=0.0)
    lrs = [sched.step() for _ in range(10)]
    assert lrs[4] == pytest.approx(0.05, abs=1e-12)        # halfway: cos(pi/2) = 0
    assert lrs[-1] == pytest.approx(0.0, abs=1e-12)        # annealed to eta_min
    assert all(b <= a + 1e-15 for a, b in zip(lrs, lrs[1:]))  # monotone decreasing
    assert sched.step() == pytest.approx(0.0)              # stays at eta_min


def test_warmup_cosine_values():
    p = quadratic_param()
    opt = SGD([p], lr=0.12)
    sched = WarmupCosineLR(opt, warmup_steps=4, total_steps=12, eta_min=0.0)
    lrs = [sched.step() for _ in range(12)]
    assert lrs[0] == pytest.approx(0.12 / 4)               # linear warmup
    assert lrs[3] == pytest.approx(0.12)                   # peak at end of warmup
    assert lrs[-1] == pytest.approx(0.0, abs=1e-12)        # cosine reaches eta_min
    assert max(lrs) == pytest.approx(0.12)


def test_linear_warmup_decay_values():
    p = quadratic_param()
    opt = SGD([p], lr=0.2)
    sched = LinearWarmupDecayLR(opt, warmup_steps=2, total_steps=10, eta_min=0.0)
    lrs = [sched.step() for _ in range(10)]
    assert lrs[0] == pytest.approx(0.1)
    assert lrs[1] == pytest.approx(0.2)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-12)
    assert lrs[5] == pytest.approx(0.2 * (1 - (6 - 2) / 8), abs=1e-12)  # 6th step: progress 4/8


def test_step_lr_values():
    p = quadratic_param()
    opt = SGD([p], lr=0.1)
    sched = StepLR(opt, step_size=3, gamma=0.1)
    lrs = [sched.step() for _ in range(7)]
    assert lrs == pytest.approx([0.1, 0.1, 0.01, 0.01, 0.01, 0.001, 0.001])


def test_reduce_on_plateau_drops_after_patience():
    p = quadratic_param()
    opt = SGD([p], lr=0.1)
    sched = ReduceLROnPlateau(opt, factor=0.5, patience=2, threshold=1e-4)
    assert sched.step(1.0) == pytest.approx(0.1)   # first metric sets the best
    assert sched.step(0.9) == pytest.approx(0.1)   # improvement
    assert sched.step(0.9) == pytest.approx(0.1)   # bad epoch 1
    assert sched.step(0.9) == pytest.approx(0.1)   # bad epoch 2 (= patience)
    assert sched.step(0.9) == pytest.approx(0.05)  # bad epoch 3 > patience: drop
    assert sched.step(0.8) == pytest.approx(0.05)  # improvement resets the counter
    with pytest.raises(ValueError):
        sched.step()                               # metric is mandatory


def test_reduce_on_plateau_max_mode_and_floor():
    p = quadratic_param()
    opt = SGD([p], lr=0.1)
    sched = ReduceLROnPlateau(opt, factor=0.1, patience=0, min_lr=0.02, mode="max")
    assert sched.step(50.0) == pytest.approx(0.1)
    assert sched.step(49.0) == pytest.approx(0.02)  # 0.1 * 0.1 = 0.01 < floor 0.02


# -- Schedules: integration ------------------------------------------------------

def test_warmup_cosine_training_run_improves_loss():
    from tensorforge import MLP, cross_entropy_loss
    from tensorforge.data import spiral_data

    X, y = spiral_data(n_per_class=60, n_classes=3, seed=0)
    model = MLP([2, 32, 3], activation="relu", seed=0)
    opt = AdamW(model.parameters(), lr=0.02, weight_decay=0.001)
    sched = WarmupCosineLR(opt, warmup_steps=10, total_steps=120, eta_min=0.0005)
    Xt = Tensor(X)
    losses = []
    for _ in range(120):
        opt.zero_grad()
        loss = cross_entropy_loss(model(Xt), y)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
    assert opt.lr == pytest.approx(0.0005, abs=1e-9)  # schedule fully annealed
