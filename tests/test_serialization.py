"""Model checkpointing (serialization.py): exact save / resume.

The contract under test is the strong one: a run that is saved at
step k and resumed in a *fresh* model + optimizer + scheduler must
reproduce the uninterrupted run's parameters to float64 round-off
(atol=1e-12).  That only holds if parameters, Adam's m/v buffers and
step count, SGD's velocity, and the scheduler's step count all come
back — each is exercised.  Format/version/shape guards must raise
before mutating anything.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tensorforge import (
    AdamW,
    MLP,
    SGD,
    Tensor,
    WarmupCosineLR,
    load_checkpoint,
    mse_loss,
    save_checkpoint,
)


def _data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(64, 2))
    y = (X[:, 0] - 0.5 * X[:, 1] ** 2).reshape(-1, 1)
    return Tensor(X), Tensor(y)


def _train_steps(model, opt, sched, x, y, n):
    for _ in range(n):
        opt.zero_grad()
        loss = mse_loss(model(x), y)
        loss.backward()
        opt.step()
        sched.step()


def test_roundtrip_restores_parameters_exactly(tmp_path):
    x, y = _data()
    model = MLP([2, 16, 1], seed=3)
    opt = AdamW(model.parameters(), lr=0.01)
    sched = WarmupCosineLR(opt, warmup_steps=2, total_steps=10)
    _train_steps(model, opt, sched, x, y, 4)
    path = save_checkpoint(tmp_path / "ck.npz", model, opt, sched, step=4)
    expected = [p.data.copy() for p in model.parameters()]

    fresh = MLP([2, 16, 1], seed=99)  # different init on purpose
    info = load_checkpoint(path, fresh)
    assert info["step"] == 4
    for p, e in zip(fresh.parameters(), expected):
        assert np.array_equal(p.data, e)


def test_resume_reproduces_uninterrupted_trajectory(tmp_path):
    x, y = _data()

    # Uninterrupted: 20 steps.
    model_a = MLP([2, 16, 1], seed=7)
    opt_a = AdamW(model_a.parameters(), lr=0.01, weight_decay=0.01)
    sched_a = WarmupCosineLR(opt_a, warmup_steps=3, total_steps=20)
    _train_steps(model_a, opt_a, sched_a, x, y, 20)

    # Interrupted: 8 steps, save, resume in fresh objects, 12 more.
    model_b = MLP([2, 16, 1], seed=7)
    opt_b = AdamW(model_b.parameters(), lr=0.01, weight_decay=0.01)
    sched_b = WarmupCosineLR(opt_b, warmup_steps=3, total_steps=20)
    _train_steps(model_b, opt_b, sched_b, x, y, 8)
    path = save_checkpoint(tmp_path / "ck.npz", model_b, opt_b, sched_b, step=8,
                           meta={"run": "trajectory"})

    model_c = MLP([2, 16, 1], seed=123)
    opt_c = AdamW(model_c.parameters(), lr=0.5, weight_decay=0.01)  # wrong lr on purpose
    sched_c = WarmupCosineLR(opt_c, warmup_steps=3, total_steps=20)
    info = load_checkpoint(path, model_c, opt_c, sched_c)
    assert info["step"] == 8 and info["meta"] == {"run": "trajectory"}
    _train_steps(model_c, opt_c, sched_c, x, y, 12)

    for pa, pc in zip(model_a.parameters(), model_c.parameters()):
        np.testing.assert_allclose(pc.data, pa.data, atol=1e-12, rtol=0)
    assert opt_c._t == opt_a._t == 20
    assert sched_c._step_count == sched_a._step_count == 20
    np.testing.assert_allclose(opt_c._m[0], opt_a._m[0], atol=1e-12, rtol=0)


def test_sgd_velocity_state_roundtrip():
    p = Tensor(np.array([1.0, -2.0]), requires_grad=True)
    opt = SGD([p], lr=0.1, momentum=0.9)
    p.grad = np.array([0.5, 0.25])
    opt.step()
    state = opt.state_dict()

    p2 = Tensor(np.array([0.0, 0.0]), requires_grad=True)
    opt2 = SGD([p2], lr=0.1, momentum=0.9)
    opt2.load_state_dict(state)
    assert np.array_equal(opt2._velocity[0], opt._velocity[0])
    # And the next step from the restored state displaces p2 exactly as
    # the same step displaces the original (positions differ; the
    # velocity-driven displacement must not).
    p.grad = np.array([0.5, 0.25])
    p2.grad = np.array([0.5, 0.25])
    before, before2 = p.data.copy(), p2.data.copy()
    opt.step()
    opt2.step()
    np.testing.assert_allclose(p2.data - before2, p.data - before, atol=1e-15, rtol=0)
    assert not np.array_equal(p.data, before)  # sanity: it did move


def test_optimizer_kind_mismatch_raises(tmp_path):
    model = MLP([2, 4, 1], seed=0)
    opt = SGD(model.parameters(), lr=0.1)
    path = save_checkpoint(tmp_path / "ck.npz", model, opt)
    with pytest.raises(ValueError):
        load_checkpoint(path, MLP([2, 4, 1], seed=0),
                        AdamW(MLP([2, 4, 1], seed=0).parameters(), lr=0.1))


def test_shape_mismatch_raises_before_mutating(tmp_path):
    model = MLP([2, 16, 1], seed=0)
    path = save_checkpoint(tmp_path / "ck.npz", model)
    other = MLP([2, 8, 1], seed=0)
    before = [p.data.copy() for p in other.parameters()]
    with pytest.raises(ValueError):
        load_checkpoint(path, other)
    for p, b in zip(other.parameters(), before):
        assert np.array_equal(p.data, b)


def test_foreign_and_future_version_files_raise(tmp_path):
    foreign = tmp_path / "foreign.npz"
    np.savez(foreign, w=np.zeros(3))
    with pytest.raises(ValueError):
        load_checkpoint(foreign, MLP([2, 4, 1], seed=0))

    model = MLP([2, 4, 1], seed=0)
    good = save_checkpoint(tmp_path / "ck.npz", model)
    with np.load(good) as z:
        payload = {k: z[k] for k in z.files}
    header = json.loads(payload["__header__"].tobytes().decode("utf-8"))
    header["version"] = 99
    payload["__header__"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
    future = tmp_path / "future.npz"
    np.savez(future, **payload)
    with pytest.raises(ValueError):
        load_checkpoint(future, MLP([2, 4, 1], seed=0))
