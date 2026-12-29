"""Causal attention with rectangular score matrices (``T_q != T_k``).

The square self-attention case is covered in ``test_layers.py``. These
tests pin the cached-decoding geometry: a short block of new queries
scored against a longer key history must be *right-aligned* — query
``i`` occupies absolute position ``i + (T_k - T_q)`` and may attend to
all keys up to and including that position.

Regression tests for a real bug: the mask was built as
``np.triu(full((T_q, T_k), -1e9), k=1)`` regardless of alignment, so a
single decoding query (``T_q = 1``) against five cached keys attended
only to key 0 instead of the whole history.
"""

import numpy as np

from tensorforge import Tensor
from tensorforge.gradcheck import gradcheck
from tensorforge.nn import scaled_dot_product_attention


def _weights(t_q, t_k, d=3, seed=0):
    rng = np.random.default_rng(seed)
    q = Tensor(rng.normal(size=(t_q, d)))
    k = Tensor(rng.normal(size=(t_k, d)))
    v = Tensor(rng.normal(size=(t_k, d)))
    _, w = scaled_dot_product_attention(q, k, v, causal=True)
    return w.data


def test_single_decoding_query_attends_to_all_cached_keys():
    w = _weights(1, 5)
    assert w.shape == (1, 5)
    assert np.all(w > 0)                      # every key reachable
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_rectangular_mask_is_right_aligned():
    w = _weights(2, 4)
    # Query 0 sits at absolute position 2: keys 0..2 open, key 3 masked.
    assert np.all(w[0, :3] > 0)
    assert w[0, 3] == 0.0
    # Query 1 sits at absolute position 3: the whole history is open.
    assert np.all(w[1] > 0)
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_square_mask_unchanged():
    w = _weights(4, 4)
    assert np.allclose(np.triu(w, k=1), 0.0)  # no future attention
    assert np.all(np.diag(w) > 0)


def test_rectangular_causal_gradcheck():
    rng = np.random.default_rng(1)
    q0, k0, v0 = (rng.normal(size=s) for s in ((2, 3), (4, 3), (4, 3)))

    def fn(q, k, v):
        out, _ = scaled_dot_product_attention(q, k, v, causal=True)
        return (out * out).sum()

    ok, err = gradcheck(fn, [q0, k0, v0])
    assert ok, f"max rel err {err}"
