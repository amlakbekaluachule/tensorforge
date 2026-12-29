"""Optimizers and learning-rate schedules.

Optimizers: SGD (heavy-ball momentum, optional Nesterov), Adam, and AdamW
with *decoupled* weight decay (Loshchilov & Hutter, 2019) — the decay is
applied to the weights directly instead of being folded into the gradient,
which is the variant that actually trains Transformers well.

Schedulers follow the PyTorch protocol: build them around an optimizer and
call ``scheduler.step()`` once per epoch (or per batch); they rewrite
``optimizer.lr`` in place. ``ReduceLROnPlateau`` is the exception — it
needs the validation metric: ``scheduler.step(metric)``.
"""

from __future__ import annotations

import math

import numpy as np


class Optimizer:
    """Shared plumbing: parameter list, lr, and gradient clearing."""

    def __init__(self, params, lr: float):
        self.params = list(params)
        self.lr = float(lr)
        self.base_lr = float(lr)

    def step(self):  # pragma: no cover
        raise NotImplementedError

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    # -- state_dict: the full mutable state, for checkpointing ----------
    def state_dict(self) -> dict:
        return {"kind": type(self).__name__, "lr": self.lr, "base_lr": self.base_lr}

    def load_state_dict(self, state: dict):
        if state.get("kind") != type(self).__name__:
            raise ValueError(
                f"state was saved by {state.get('kind')!r}, not {type(self).__name__!r}")
        self.lr = float(state["lr"])
        self.base_lr = float(state["base_lr"])


class SGD(Optimizer):
    """Stochastic gradient descent with heavy-ball momentum.

    With ``nesterov=True`` the update uses the look-ahead gradient
    ``g + momentum * v`` (Nesterov, 1983), which anticipates where the
    momentum is carrying the iterate and corrects for it — typically a
    small but consistent win on ill-conditioned problems. Weight decay
    here is the classic coupled form (added to the gradient, i.e. L2
    regularisation); for the decoupled form use :class:`AdamW`-style
    decay via ``AdamW`` or set ``weight_decay`` on Adam.
    """

    def __init__(self, params, lr: float = 0.01, momentum: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False):
        super().__init__(params, lr)
        self.momentum, self.weight_decay, self.nesterov = momentum, weight_decay, nesterov
        self._velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad + self.weight_decay * p.data
            if self.momentum == 0.0:
                p.data = p.data - self.lr * grad
                continue
            if self.nesterov:
                # Buffer accumulates raw gradients; the step direction is
                # the Nesterov look-ahead combination g + mu * v_new.
                self._velocity[i] = self.momentum * self._velocity[i] + grad
                direction = grad + self.momentum * self._velocity[i]
                p.data = p.data - self.lr * direction
            else:
                # Heavy-ball form used historically by this library:
                # v <- mu * v - lr * g ; p <- p + v.
                v = self._velocity[i]
                v *= self.momentum
                v -= self.lr * grad
                p.data = p.data + v

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update({
            "momentum": self.momentum, "weight_decay": self.weight_decay,
            "nesterov": self.nesterov,
            "velocity": [v.copy() for v in self._velocity],
        })
        return state

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        velocity = state["velocity"]
        if len(velocity) != len(self.params):
            raise ValueError("velocity state does not match parameter count")
        for v, p in zip(velocity, self.params):
            if v.shape != p.data.shape:
                raise ValueError("velocity shape does not match parameter shape")
        self._velocity = [np.array(v, dtype=float) for v in velocity]


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015) with bias correction.

    ``weight_decay`` here is the coupled form (L2 in the gradient, the
    original Adam paper's option). Subclasses can flip
    ``_decoupled_decay`` to get AdamW behaviour instead.
    """

    _decoupled_decay = False

    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.betas, self.eps = betas, eps
        self.weight_decay = weight_decay
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]
        self._t = 0

    def step(self):
        self._t += 1
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay != 0.0:
                if self._decoupled_decay:
                    # AdamW: decay the weights themselves, proportional to
                    # the *current* lr, before the adaptive gradient step.
                    p.data = p.data - self.lr * self.weight_decay * p.data
                else:
                    grad = grad + self.weight_decay * p.data
            self._m[i] = b1 * self._m[i] + (1 - b1) * grad
            self._v[i] = b2 * self._v[i] + (1 - b2) * grad ** 2
            m_hat = self._m[i] / (1 - b1 ** self._t)
            v_hat = self._v[i] / (1 - b2 ** self._t)
            p.data = p.data - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update({
            "betas": list(self.betas), "eps": self.eps,
            "weight_decay": self.weight_decay, "t": self._t,
            "m": [a.copy() for a in self._m],
            "v": [a.copy() for a in self._v],
        })
        return state

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        for key in ("m", "v"):
            arrays = state[key]
            if len(arrays) != len(self.params):
                raise ValueError(f"{key} state does not match parameter count")
            for a, p in zip(arrays, self.params):
                if a.shape != p.data.shape:
                    raise ValueError(f"{key} shape does not match parameter shape")
        self._m = [np.array(a, dtype=float) for a in state["m"]]
        self._v = [np.array(a, dtype=float) for a in state["v"]]
        self._t = int(state["t"])


class AdamW(Adam):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019).

    In AdamW the decay term never enters the gradient, so it is not
    rescaled by Adam's adaptive denominator ``sqrt(v_hat)`` — coordinates
    with large historical gradients decay at the same rate as any other.
    This is the default optimizer for Transformer training (and the one
    the char-LM example uses). A parameter with zero gradient still decays
    under AdamW; under coupled Adam+L2 it would not move at all.
    """

    _decoupled_decay = True


# ---------------------------------------------------------------------------
# Learning-rate schedules
# ---------------------------------------------------------------------------

class LRScheduler:
    """Base class: rewrites ``optimizer.lr`` from an internal step count."""

    def __init__(self, optimizer: Optimizer):
        self.optimizer = optimizer
        self.base_lr = optimizer.base_lr
        self._step_count = 0

    def get_lr(self) -> float:  # pragma: no cover
        raise NotImplementedError

    def step(self, metric=None):
        self._step_count += 1
        self.optimizer.lr = self.get_lr()
        return self.optimizer.lr

    def state_dict(self) -> dict:
        return {"kind": type(self).__name__, "base_lr": self.base_lr,
                "step_count": self._step_count}

    def load_state_dict(self, state: dict):
        if state.get("kind") != type(self).__name__:
            raise ValueError(
                f"state was saved by {state.get('kind')!r}, not {type(self).__name__!r}")
        # base_lr anchors every schedule formula; restore it too, or a
        # scheduler built around a differently-configured optimizer
        # would resume on the wrong curve.
        self.base_lr = float(state["base_lr"])
        self._step_count = int(state["step_count"])
        self.optimizer.lr = self.get_lr()


class StepLR(LRScheduler):
    """Multiply the lr by ``gamma`` every ``step_size`` epochs."""

    def __init__(self, optimizer, step_size: int, gamma: float = 0.1):
        super().__init__(optimizer)
        self.step_size, self.gamma = step_size, gamma

    def get_lr(self) -> float:
        return self.base_lr * self.gamma ** (self._step_count // self.step_size)


class ExponentialLR(LRScheduler):
    """Multiply the lr by ``gamma`` every epoch: ``lr = base * gamma^t``."""

    def __init__(self, optimizer, gamma: float):
        super().__init__(optimizer)
        self.gamma = gamma

    def get_lr(self) -> float:
        return self.base_lr * self.gamma ** self._step_count


class CosineAnnealingLR(LRScheduler):
    """Cosine decay from ``base_lr`` to ``eta_min`` over ``T_max`` steps.

    ``lr(t) = eta_min + 0.5 * (base - eta_min) * (1 + cos(pi * t / T_max))``
    (Loshchilov & Hutter, SGDR, 2017, without the restarts). The schedule
    spends most of its budget at moderate learning rates and anneals
    smoothly to (near) zero exactly when training ends.
    """

    def __init__(self, optimizer, T_max: int, eta_min: float = 0.0):
        super().__init__(optimizer)
        if T_max <= 0:
            raise ValueError("T_max must be positive")
        self.T_max, self.eta_min = T_max, eta_min

    def get_lr(self) -> float:
        t = min(self._step_count, self.T_max)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * t / self.T_max))


class WarmupCosineLR(LRScheduler):
    """Linear warmup, then cosine decay — the standard Transformer recipe.

    For the first ``warmup_steps`` the lr rises linearly from 0 to
    ``base_lr`` (large adaptive updates at initialisation, when Adam's
    second-moment estimates are still unreliable, are a classic source of
    early divergence); afterwards it follows a cosine down to
    ``eta_min`` at ``total_steps`` and stays there.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, eta_min: float = 0.0):
        super().__init__(optimizer)
        if not 0 <= warmup_steps < total_steps:
            raise ValueError("need 0 <= warmup_steps < total_steps")
        self.warmup_steps, self.total_steps, self.eta_min = warmup_steps, total_steps, eta_min

    def get_lr(self) -> float:
        t = self._step_count
        if t < self.warmup_steps:
            return self.base_lr * t / max(1, self.warmup_steps)
        if t >= self.total_steps:
            return self.eta_min
        progress = (t - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * progress))


class LinearWarmupDecayLR(LRScheduler):
    """Linear warmup followed by linear decay to ``eta_min``.

    The schedule from the original BERT training recipe: cheap, monotone
    after the warmup, and a reasonable default when a cosine's long
    high-lr plateau is not wanted.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, eta_min: float = 0.0):
        super().__init__(optimizer)
        if not 0 <= warmup_steps < total_steps:
            raise ValueError("need 0 <= warmup_steps < total_steps")
        self.warmup_steps, self.total_steps, self.eta_min = warmup_steps, total_steps, eta_min

    def get_lr(self) -> float:
        t = self._step_count
        if t < self.warmup_steps:
            return self.base_lr * t / max(1, self.warmup_steps)
        if t >= self.total_steps:
            return self.eta_min
        progress = (t - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        return self.base_lr + (self.eta_min - self.base_lr) * progress


class OneCycleLR(LRScheduler):
    """One-cycle policy (Smith & Topin, 2019): rise, then anneal away.

    The lr starts at ``max_lr / div_factor``, climbs to ``max_lr`` over
    the first ``pct_start`` fraction of training, then anneals down to
    ``max_lr / (div_factor * final_div_factor)`` — far below where it
    started.  The high mid-training lr regularises and escapes poor
    basins; the long anneal to near-zero is what cashes the gains in.
    Both phases use cosine interpolation by default
    (``anneal_strategy="cos"``) or straight lines (``"linear"``).

    ``max_lr`` is the optimizer's construction lr (``optimizer.base_lr``),
    following the convention of the other schedulers here.  Unlike them,
    construction already rewrites ``optimizer.lr`` to the (much smaller)
    initial lr, because a one-cycle run must *begin* at the bottom of
    the ramp — stepping the optimizer before the first ``step()`` call
    would otherwise spend a step at full ``max_lr``.
    """

    def __init__(self, optimizer, total_steps: int, pct_start: float = 0.3,
                 div_factor: float = 25.0, final_div_factor: float = 1e4,
                 anneal_strategy: str = "cos"):
        super().__init__(optimizer)
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0.0 < pct_start < 1.0:
            raise ValueError("pct_start must be in (0, 1)")
        if div_factor <= 0 or final_div_factor <= 0:
            raise ValueError("div factors must be positive")
        if anneal_strategy not in ("cos", "linear"):
            raise ValueError("anneal_strategy must be 'cos' or 'linear'")
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.div_factor = div_factor
        self.final_div_factor = final_div_factor
        self.anneal_strategy = anneal_strategy
        self.max_lr = self.base_lr
        self.initial_lr = self.max_lr / div_factor
        self.final_lr = self.initial_lr / final_div_factor
        self._warmup_steps = pct_start * total_steps
        self.optimizer.lr = self.get_lr()

    def _interp(self, start: float, end: float, progress: float) -> float:
        if self.anneal_strategy == "cos":
            return start + 0.5 * (end - start) * (1.0 - math.cos(math.pi * progress))
        return start + (end - start) * progress

    def get_lr(self) -> float:
        t = self._step_count
        if t >= self.total_steps:
            return self.final_lr
        if t < self._warmup_steps:
            return self._interp(self.initial_lr, self.max_lr, t / self._warmup_steps)
        progress = (t - self._warmup_steps) / (self.total_steps - self._warmup_steps)
        return self._interp(self.max_lr, self.final_lr, progress)

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        # The cycle anchors derive from base_lr; recompute them from the
        # restored value (super() already re-published the lr, but with
        # the stale anchors — publish again now they are correct).
        self.max_lr = self.base_lr
        self.initial_lr = self.max_lr / self.div_factor
        self.final_lr = self.initial_lr / self.final_div_factor
        self.optimizer.lr = self.get_lr()


class ReduceLROnPlateau(LRScheduler):
    """Cut the lr by ``factor`` when a metric stops improving.

    Tracks the best metric seen so far; after ``patience`` consecutive
    steps without an improvement of at least ``threshold``, the lr is
    multiplied by ``factor`` (floored at ``min_lr``) and the patience
    counter resets. ``mode="min"`` for losses, ``"max"`` for accuracies.
    Unlike the other schedulers this one is driven by data, so call
    ``step(metric)`` — calling plain ``step()`` raises.
    """

    def __init__(self, optimizer, factor: float = 0.1, patience: int = 10,
                 threshold: float = 1e-4, min_lr: float = 0.0, mode: str = "min"):
        super().__init__(optimizer)
        if not 0.0 < factor < 1.0:
            raise ValueError("factor must be in (0, 1)")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.factor, self.patience, self.threshold = factor, patience, threshold
        self.min_lr, self.mode = min_lr, mode
        self.best = math.inf if mode == "min" else -math.inf
        self._bad_epochs = 0
        self._current_lr = self.base_lr

    def _improved(self, metric: float) -> bool:
        if self.mode == "min":
            return metric < self.best - self.threshold
        return metric > self.best + self.threshold

    def get_lr(self) -> float:
        return self._current_lr

    def step(self, metric=None):
        if metric is None:
            raise ValueError("ReduceLROnPlateau.step() needs the validation metric")
        self._step_count += 1
        if self._improved(float(metric)):
            self.best = float(metric)
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1
            if self._bad_epochs > self.patience:
                self._current_lr = max(self.min_lr, self._current_lr * self.factor)
                self._bad_epochs = 0
        self.optimizer.lr = self._current_lr
        return self.optimizer.lr

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update({"best": self.best, "bad_epochs": self._bad_epochs,
                      "current_lr": self._current_lr})
        return state

    def load_state_dict(self, state: dict):
        super().load_state_dict(state)
        self.best = float(state["best"])
        self._bad_epochs = int(state["bad_epochs"])
        self._current_lr = float(state["current_lr"])
        self.optimizer.lr = self._current_lr
