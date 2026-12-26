"""Train TensorForge MLPs on XOR, spirals and sine regression.

Run:  python examples/train.py
Deterministic (fixed seeds); prints loss/accuracy so results are checkable.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorforge import MLP, Adam, Tensor, cross_entropy_loss, mse_loss, no_grad
from tensorforge.data import sine_data, spiral_data, xor_data


def train_classifier(X, y, hidden, epochs, lr, seed=0, activation="tanh"):
    n_classes = int(y.max()) + 1
    model = MLP([X.shape[1], *hidden, n_classes], activation=activation, seed=seed)
    opt = Adam(model.parameters(), lr=lr)
    Xt = Tensor(X)
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        loss = cross_entropy_loss(model(Xt), y)
        loss.backward()
        opt.step()
        if epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            with no_grad():
                acc = float(np.mean(model(Xt).data.argmax(axis=1) == y))
            history.append((epoch, loss.item(), acc))
    return model, history


def train_sine(epochs=1500, seed=0):
    X, y = sine_data(seed=seed)
    model = MLP([1, 64, 64, 1], activation="tanh", seed=seed)
    opt = Adam(model.parameters(), lr=0.005)
    Xt = Tensor(X)
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        loss = mse_loss(model(Xt), y)
        loss.backward()
        opt.step()
        if epoch % 300 == 0 or epoch == epochs - 1:
            history.append((epoch, loss.item()))
    return model, history


def main():
    print("== XOR (2 -> 16 -> 2, tanh, Adam) ==")
    X, y = xor_data()
    _, hist = train_classifier(X, y, hidden=[16], epochs=500, lr=0.02)
    for epoch, loss, acc in hist:
        print(f"  epoch {epoch:4d}  loss {loss:.4f}  accuracy {acc:.0%}")

    print("== 3-class spiral (2 -> 64 -> 64 -> 3, relu, Adam) ==")
    X, y = spiral_data(n_per_class=200, n_classes=3, seed=0)
    _, hist = train_classifier(X, y, hidden=[64, 64], epochs=600, lr=0.01, activation="relu")
    for epoch, loss, acc in hist:
        print(f"  epoch {epoch:4d}  loss {loss:.4f}  accuracy {acc:.1%}")

    print("== Sine regression (1 -> 64 -> 64 -> 1, tanh, Adam) ==")
    _, hist = train_sine()
    for epoch, loss in hist:
        print(f"  epoch {epoch:4d}  mse {loss:.5f}")


if __name__ == "__main__":
    main()
