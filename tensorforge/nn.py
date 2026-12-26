"""Neural-network layers built on the TensorForge autodiff engine."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor

_ACTIVATIONS = {
    "relu": lambda t: t.relu(),
    "tanh": lambda t: t.tanh(),
    "sigmoid": lambda t: t.sigmoid(),
    "identity": lambda t: t,
    None: lambda t: t,
}


class Module:
    """Base class with a parameter registry (like a miniature torch.nn)."""

    def parameters(self):
        params = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor) and value.requires_grad:
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):  # pragma: no cover
        raise NotImplementedError


class Linear(Module):
    """y = x W + b with He/Xavier initialisation depending on activation."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator | None = None,
                 activation: str | None = None):
        rng = rng or np.random.default_rng()
        if activation == "relu":
            scale = np.sqrt(2.0 / in_features)          # He init
        else:
            scale = np.sqrt(1.0 / in_features)          # Xavier-ish
        self.weight = Tensor(rng.normal(0.0, scale, size=(in_features, out_features)), requires_grad=True)
        self.bias = Tensor(np.zeros(out_features), requires_grad=True)
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias  # bias broadcasts over the batch


class Activation(Module):
    def __init__(self, name: str):
        if name not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {name!r}; choose from {sorted(k for k in _ACTIVATIONS if k)}")
        self.name = name

    def forward(self, x: Tensor) -> Tensor:
        return _ACTIVATIONS[self.name](x)


class MLP(Module):
    """Multi-layer perceptron: Linear -> act -> Linear -> act -> ... -> Linear."""

    def __init__(self, layer_sizes, activation: str = "relu", seed: int = 0):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least [in, out]")
        rng = np.random.default_rng(seed)
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.layers = []
        for i in range(len(layer_sizes) - 1):
            last = i == len(layer_sizes) - 2
            self.layers.append(Linear(layer_sizes[i], layer_sizes[i + 1], rng=rng,
                                      activation=None if last else activation))
            if not last:
                self.layers.append(Activation(activation))

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
