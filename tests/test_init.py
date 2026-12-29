"""Weight initialisation: sample statistics and signal propagation.

Two levels of evidence.  (1) The drawn weights themselves must match
the scheme's theoretical distribution — empirical std within 3% of
the closed form (the standard error at these sample sizes is ~0.2%,
so 3% is a real check, not a rubber stamp) and uniform draws must
respect their bound exactly.  (2) The property the schemes exist for:
activation scale through a deep stack.  A 12-layer ReLU stack at width
128 keeps its activation std within a small factor under Kaiming,
while a naive std-1 init multiplies it by ~8 per layer (asserted
> 1e6x growth end-to-end) and a naive std-0.01 init shrinks it by
~0.08 per layer (asserted < 1e-6x) — the blow-up/vanish contrast,
shown numerically rather than asserted from theory.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorforge import (
    Activation,
    Linear,
    Tensor,
    calculate_gain,
    kaiming_normal_,
    kaiming_uniform_,
    no_grad,
    xavier_normal_,
    xavier_uniform_,
)


def _blank(shape):
    return Tensor(np.zeros(shape), requires_grad=True)


def test_calculate_gain_values():
    assert calculate_gain("relu") == pytest.approx(math.sqrt(2.0))
    assert calculate_gain("tanh") == pytest.approx(5.0 / 3.0)
    assert calculate_gain("sigmoid") == 1.0
    assert calculate_gain("leaky_relu", 0.1) == pytest.approx(math.sqrt(2.0 / 1.01))
    with pytest.raises(ValueError):
        calculate_gain("swish")


def test_xavier_normal_sample_std_matches_theory():
    t = _blank((512, 256))
    xavier_normal_(t, rng=np.random.default_rng(0))
    theory = math.sqrt(2.0 / (512 + 256))
    assert float(np.std(t.data)) == pytest.approx(theory, rel=0.03)
    assert float(np.mean(t.data)) == pytest.approx(0.0, abs=0.005)


def test_xavier_uniform_respects_bound_and_std():
    t = _blank((512, 256))
    xavier_uniform_(t, rng=np.random.default_rng(0))
    bound = math.sqrt(6.0 / (512 + 256))
    assert float(np.max(np.abs(t.data))) <= bound
    assert float(np.std(t.data)) == pytest.approx(bound / math.sqrt(3.0), rel=0.03)


def test_kaiming_normal_fan_modes_match_theory():
    t_in = _blank((256, 128))
    kaiming_normal_(t_in, mode="fan_in", rng=np.random.default_rng(0))
    assert float(np.std(t_in.data)) == pytest.approx(math.sqrt(2.0 / 256), rel=0.03)
    t_out = _blank((256, 128))
    kaiming_normal_(t_out, mode="fan_out", rng=np.random.default_rng(0))
    assert float(np.std(t_out.data)) == pytest.approx(math.sqrt(2.0 / 128), rel=0.03)
    with pytest.raises(ValueError):
        kaiming_normal_(_blank((4, 4)), mode="fan_sideways")


def test_kaiming_uniform_bound():
    t = _blank((256, 128))
    kaiming_uniform_(t, rng=np.random.default_rng(0))
    bound = math.sqrt(3.0) * math.sqrt(2.0 / 256)
    assert float(np.max(np.abs(t.data))) <= bound
    assert float(np.std(t.data)) == pytest.approx(bound / math.sqrt(3.0), rel=0.03)


def test_init_is_reproducible_under_a_seed():
    a, b = _blank((64, 64)), _blank((64, 64))
    xavier_normal_(a, rng=np.random.default_rng(42))
    xavier_normal_(b, rng=np.random.default_rng(42))
    assert np.array_equal(a.data, b.data)


def _stack_stds(weight_mode: str, depth: int = 12, width: int = 128):
    """Post-ReLU activation std per layer of a deep stack on N(0,1) input."""
    rng = np.random.default_rng(0)
    layers = []
    for _ in range(depth):
        lin = Linear(width, width, rng=rng, activation="relu")
        if weight_mode == "naive_big":
            lin.weight.data = rng.normal(0.0, 1.0, size=(width, width))
        elif weight_mode == "naive_small":
            lin.weight.data = rng.normal(0.0, 0.01, size=(width, width))
        elif weight_mode == "kaiming":
            lin.weight.data = np.zeros((width, width))
            kaiming_normal_(lin.weight, rng=rng)
        lin.bias.data = np.zeros(width)
        layers.append(lin)
    x = Tensor(rng.normal(size=(512, width)))
    stds = [float(np.std(x.data))]
    with no_grad():
        for lin in layers:
            x = Activation("relu")(lin(x))
            stds.append(float(np.std(x.data)))
    return stds


def test_kaiming_keeps_activation_scale_through_depth():
    stds = _stack_stds("kaiming")
    for s in stds[1:]:
        assert 0.3 < s / stds[0] < 3.0, stds
    assert 0.4 < stds[-1] / stds[0] < 2.5


def test_naive_inits_blow_up_and_vanish():
    big = _stack_stds("naive_big")
    assert big[-1] / big[0] > 1e6, big
    small = _stack_stds("naive_small")
    assert small[-1] / small[0] < 1e-6, small


def test_linear_init_scheme_integration():
    rng = np.random.default_rng(0)
    lin = Linear(8, 4, rng=rng, activation="relu", init_scheme="kaiming_uniform")
    bound = math.sqrt(3.0) * math.sqrt(2.0 / 8)
    assert float(np.max(np.abs(lin.weight.data))) <= bound + 1e-12
    with pytest.raises(ValueError):
        Linear(8, 4, rng=np.random.default_rng(0), init_scheme="orthogonal-ish")
