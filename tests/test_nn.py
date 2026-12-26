import numpy as np
import pytest

from tensorforge import MLP, Adam, SGD, Tensor, cross_entropy_loss, gradcheck, mse_loss, no_grad, softmax
from tensorforge.data import sine_data, spiral_data, xor_data


def train_classifier(X, y, hidden, epochs, lr, activation="tanh", seed=0):
    model = MLP([X.shape[1], *hidden, int(y.max()) + 1], activation=activation, seed=seed)
    opt = Adam(model.parameters(), lr=lr)
    Xt = Tensor(X)
    for _ in range(epochs):
        opt.zero_grad()
        loss = cross_entropy_loss(model(Xt), y)
        loss.backward()
        opt.step()
    with no_grad():
        acc = float(np.mean(model(Xt).data.argmax(axis=1) == y))
    return loss.item(), acc


def test_mlp_parameter_registry():
    model = MLP([2, 8, 4, 3], seed=0)
    shapes = [p.shape for p in model.parameters()]
    assert shapes == [(2, 8), (8,), (8, 4), (4,), (4, 3), (3,)]


def test_mlp_gradcheck():
    rng = np.random.default_rng(1)
    model = MLP([3, 5, 2], activation="tanh", seed=0)
    X, y = rng.normal(size=(4, 3)), np.array([0, 1, 1, 0])
    params = model.parameters()
    slots = [(layer, attr) for layer in model.layers
             for attr in ("weight", "bias") if hasattr(layer, attr)]

    def fn(*arrays):
        # Rebind the model's parameters to the tensors gradcheck is probing,
        # so analytic gradients land on exactly those tensors.
        for (layer, attr), a in zip(slots, arrays):
            setattr(layer, attr, a if isinstance(a, Tensor) else Tensor(a))
        return cross_entropy_loss(model(Tensor(X)), y)

    ok, err = gradcheck(fn, [p.data.copy() for p in params], tol=1e-5)
    assert ok, f"MLP gradient error {err:.2e}"


def test_xor_converges():
    X, y = xor_data()
    loss, acc = train_classifier(X, y, hidden=[16], epochs=400, lr=0.02)
    assert acc == 1.0 and loss < 0.05


def test_spiral_converges():
    X, y = spiral_data(n_per_class=150, n_classes=3, seed=0)
    loss, acc = train_classifier(X, y, hidden=[48, 48], epochs=400, lr=0.01, activation="relu")
    assert acc > 0.95 and loss < 0.2


def test_sine_regression():
    X, y = sine_data(seed=0)
    model = MLP([1, 48, 48, 1], activation="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.005)
    Xt = Tensor(X)
    for _ in range(1000):
        opt.zero_grad()
        loss = mse_loss(model(Xt), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.01


def test_cross_entropy_extreme_logits_stable():
    logits = Tensor([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]], requires_grad=True)
    loss = cross_entropy_loss(logits, np.array([0, 1]))
    loss.backward()
    assert np.isfinite(loss.item()) and loss.item() < 1e-6
    assert np.all(np.isfinite(logits.grad))
    probs = softmax(logits).data
    assert probs.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_sgd_momentum_step():
    p = Tensor([1.0], requires_grad=True)
    opt = SGD([p], lr=0.1, momentum=0.9)
    for _ in range(50):
        opt.zero_grad()
        loss = (p * p).sum()
        loss.backward()
        opt.step()
    assert abs(p.data[0]) < 0.05


def test_adam_step_direction_and_scale():
    p = Tensor([3.0, -2.0], requires_grad=True)
    opt = Adam([p], lr=0.1)
    opt.zero_grad()
    (p * p).sum().backward()
    before = p.data.copy()
    opt.step()
    moved = before - p.data
    # First Adam step moves ~lr in the gradient direction (bias-corrected).
    assert moved == pytest.approx([0.1, -0.1], abs=1e-6)
