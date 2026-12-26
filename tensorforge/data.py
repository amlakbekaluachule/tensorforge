"""Deterministic synthetic datasets for the training demos."""

from __future__ import annotations

import numpy as np


def xor_data():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    return X, y


def spiral_data(n_per_class: int = 200, n_classes: int = 3, noise: float = 0.18, seed: int = 0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(n_classes):
        r = np.linspace(0.05, 1.0, n_per_class)
        theta = np.linspace(c * 2 * np.pi / n_classes,
                            c * 2 * np.pi / n_classes + 1.6 * np.pi, n_per_class)
        theta = theta + rng.normal(0.0, noise, n_per_class)
        X.append(np.stack([r * np.sin(theta), r * np.cos(theta)], axis=1))
        y.extend([c] * n_per_class)
    return np.vstack(X), np.array(y)


def moons_data(n: int = 400, noise: float = 0.08, seed: int = 0):
    rng = np.random.default_rng(seed)
    n2 = n // 2
    t1 = np.linspace(0, np.pi, n2)
    t2 = np.linspace(0, np.pi, n - n2)
    X1 = np.stack([np.cos(t1), np.sin(t1)], axis=1)
    X2 = np.stack([1 - np.cos(t2), 0.5 - np.sin(t2)], axis=1)
    X = np.vstack([X1, X2]) + rng.normal(0.0, noise, size=(n, 2))
    y = np.array([0] * n2 + [1] * (n - n2))
    return X, y


def sine_data(n: int = 256, seed: int = 0, noise: float = 0.03):
    rng = np.random.default_rng(seed)
    x = np.linspace(-np.pi, np.pi, n).reshape(-1, 1)
    y = np.sin(x) + 0.3 * np.sin(3 * x) + rng.normal(0.0, noise, size=x.shape)
    return x, y
