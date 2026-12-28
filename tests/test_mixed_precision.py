"""Mixed-precision utilities: the loss scaler's adaptation, the fp16
stall that master weights fix, and a full AMP-style training run that
survives a deliberately overflowing step.
"""

from __future__ import annotations

import numpy as np

from tensorforge import MLP, SGD, Tensor, mse_loss
from tensorforge.mixed_precision import (
    FP16_MAX,
    GradScaler,
    MasterWeights,
    fp16_round,
)


def test_fp16_round_lands_on_the_fp16_grid():
    x = np.array([1.0 + 1e-5, 0.1, 1234.5678, 70000.0])
    r = fp16_round(x)
    assert r[0] == 1.0                       # 1e-5 is below fp16 spacing at 1.0
    assert np.isinf(r[3])                    # beyond the fp16 finite range
    assert (fp16_round(r[:3]) == r[:3]).all()  # idempotent on-grid


def test_scaler_scales_and_unscales_gradients():
    p = Tensor([2.0], requires_grad=True)
    scaler = GradScaler(init_scale=8.0)
    scaler.scale((p * p).sum()).backward()
    assert p.grad[0] == 4.0 * 8.0            # d/dp p^2 = 4, scaled by 8
    assert scaler.unscale_([p]) is False
    assert p.grad[0] == 4.0


def test_scaler_detects_overflow_skips_and_backs_off():
    p = Tensor([1.0], requires_grad=True)
    p.grad = np.array([FP16_MAX * 4.0])      # what fp16 would store as inf
    scaler = GradScaler(init_scale=1024.0, growth_interval=2)
    assert scaler.unscale_([p]) is True
    stepped = []

    class Opt:
        def step(self): stepped.append(1)
    assert scaler.step(Opt()) is False and not stepped
    scaler.update()
    assert scaler.get_scale() == 512.0       # backed off
    # Two clean steps grow it back.
    for _ in range(2):
        p.grad = np.array([8.0])
        assert scaler.unscale_([p]) is False
        assert scaler.step(Opt()) is True
        scaler.update()
    assert scaler.get_scale() == 1024.0 and len(stepped) == 2


def test_master_weights_fix_the_fp16_update_stall():
    # Pure fp16: a 1e-5 update at w = 1.0 rounds away, every time.
    w = np.float64(1.0)
    for _ in range(200):
        w = fp16_round(np.array([w - 1e-5]))[0]
    assert w == 1.0                          # never moved

    # Master weights: the same updates accumulate in float64 and the
    # fp16 copy follows once they exceed the grid spacing.
    p = Tensor([1.0], requires_grad=True)
    master = MasterWeights([p])
    opt = SGD(master.master_params, lr=1.0)
    for _ in range(200):
        master.sync_to_model()
        p.grad = np.array([1e-5])            # as if from backward
        master.collect_grads()
        opt.step()
    master.sync_to_model()
    assert master.master_params[0].data[0] < 0.999   # 1.0 - 200*1e-5 = 0.998
    assert p.data[0] < 1.0                            # the fp16 copy moved


def test_amp_style_training_converges_and_survives_overflow():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 4))
    w_true = np.array([1.5, -2.0, 0.5, 3.0])
    y = X @ w_true + 0.3

    model = MLP([4, 1], activation="identity", seed=0)   # linear model
    master = MasterWeights(model.parameters())
    opt = SGD(master.master_params, lr=0.05)
    scaler = GradScaler(init_scale=2.0 ** 8, growth_interval=10)

    def run_step(xb, yb):
        model.zero_grad(); opt.zero_grad()
        master.sync_to_model()
        loss = mse_loss(model(Tensor(xb)), Tensor(yb.reshape(-1, 1)))
        scaler.scale(loss).backward()
        scaler.unscale_(model.parameters())
        master.collect_grads()
        stepped = scaler.step(opt)
        scaler.update()
        return loss.data.item() if hasattr(loss.data, "item") else float(loss.data), stepped

    losses = []
    for epoch in range(30):
        l, stepped = run_step(X, y)
        assert stepped
        losses.append(l)
    assert losses[-1] < 0.05 * losses[0]     # converged

    # A poisoned batch: inputs x1e5 push the scaled gradients far past
    # the fp16 range — the step must be skipped and the scale reduced.
    scale_before = scaler.get_scale()
    _, stepped = run_step(X * 1e5, y)
    assert stepped is False
    assert scaler.get_scale() < scale_before

    # ...and training still works afterwards.
    l, stepped = run_step(X, y)
    assert stepped and l < 0.05 * losses[0]
