"""Mixed-precision training utilities (simulated in NumPy).

TensorForge computes in float64, so this module *simulates* the two
mechanisms that make real fp16 training work, faithfully enough that
their failure modes and fixes are observable and testable:

1. **Dynamic loss scaling** (:class:`GradScaler`).  In fp16, small
   gradients underflow to zero (the smallest normal fp16 is ~6e-5).
   The fix: multiply the loss by a large scale ``S`` before backward,
   so gradients are ``S`` times larger and stay in range; divide them
   back out before the optimizer step.  ``S`` adapts: if a step's
   gradients overflow (in real fp16: inf; here: non-finite, or beyond
   the fp16 finite maximum 65504 in the scaled gradients — the exact
   condition under which an fp16 pipeline would have produced inf),
   the step is skipped and ``S`` halves; after ``growth_interval``
   clean steps, ``S`` doubles.  This mirrors ``torch.cuda.amp``.

2. **fp16 master weights** (:class:`MasterWeights`).  An fp16 value
   near 1.0 has spacing ~1e-3, so a typical update of 1e-5 simply
   rounds away — the weight never moves.  The standard fix keeps a
   full-precision *master* copy of every weight: forward/backward run
   on fp16-rounded copies, gradients are copied to the masters, the
   optimizer updates the masters, and the model weights are re-rounded
   from the masters each step.  Small updates accumulate in the master
   until they are big enough to move the fp16 copy.  The test suite
   demonstrates the stall (a weight updated 200 times in pure fp16
   does not move at all) and the fix (with masters, it does).

The intended loop, AMP-style::

    master = MasterWeights(model.parameters())
    opt = Adam(master.master_params, lr=1e-3)
    scaler = GradScaler()
    for x, y in batches:
        master.sync_to_model()                 # params := fp16(master)
        loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(model.parameters())    # grads back to true size
        master.collect_grads()                 # grads -> master params
        scaler.step(opt)                       # no-op on overflow steps
        scaler.update()                        # adapt S
        opt.zero_grad(); model.zero_grad()
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor

FP16_MAX = 65504.0  # largest finite fp16 value


def fp16_round(x: np.ndarray) -> np.ndarray:
    """Round values onto the fp16 grid, returned as float64.

    The result holds exactly the values an fp16 tensor would hold
    (including inf where fp16 overflows), stored in float64 so the
    rest of the engine can compute with them.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        # Overflow to inf is the intended fp16 semantics, not an error.
        return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


class GradScaler:
    """Dynamic loss scaler (see the module docstring for the model)."""

    def __init__(self, init_scale: float = 2.0 ** 16, growth_factor: float = 2.0,
                 backoff_factor: float = 0.5, growth_interval: int = 2000):
        if init_scale <= 0:
            raise ValueError("init_scale must be positive")
        self._scale = float(init_scale)
        self.growth_factor = float(growth_factor)
        self.backoff_factor = float(backoff_factor)
        self.growth_interval = int(growth_interval)
        self._clean_steps = 0
        self._found_overflow = False

    def get_scale(self) -> float:
        return self._scale

    def scale(self, loss: Tensor) -> Tensor:
        """Return ``loss * S`` — call ``backward()`` on the result."""
        return loss * self._scale

    def unscale_(self, params) -> bool:
        """Divide accumulated grads by ``S``; report overflow.

        Overflow is judged on the *scaled* gradients (what an fp16
        pipeline would actually have stored): any non-finite value, or
        any magnitude beyond the fp16 finite maximum.
        """
        self._found_overflow = False
        for p in params:
            if p.grad is None:
                continue
            g = np.asarray(p.grad)
            if not np.isfinite(g).all() or (np.abs(g) > FP16_MAX).any():
                self._found_overflow = True
            p.grad = g / self._scale
        return self._found_overflow

    def step(self, optimizer) -> bool:
        """Step the optimizer unless the last unscale found overflow."""
        if self._found_overflow:
            return False
        optimizer.step()
        return True

    def update(self):
        """Adapt the scale after a step attempt."""
        if self._found_overflow:
            self._scale *= self.backoff_factor
            self._clean_steps = 0
        else:
            self._clean_steps += 1
            if self._clean_steps >= self.growth_interval:
                self._scale *= self.growth_factor
                self._clean_steps = 0
        self._found_overflow = False


class MasterWeights:
    """Full-precision master copies behind fp16-rounded model weights."""

    def __init__(self, params):
        self.params = list(params)
        self.master_params = [Tensor(p.data.copy(), requires_grad=True)
                              for p in self.params]

    def sync_to_model(self):
        """Write the fp16 rounding of each master into the model."""
        for p, m in zip(self.params, self.master_params):
            p.data = fp16_round(m.data)

    def collect_grads(self):
        """Copy the model's accumulated grads onto the master params."""
        for p, m in zip(self.params, self.master_params):
            if p.grad is not None:
                m.grad = np.array(p.grad, dtype=np.float64)
