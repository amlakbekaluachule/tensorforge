"""Reproducibility regression: two identically seeded attention
blocks must produce identical outputs in train mode.

Before the fix, ``MultiHeadAttention`` built its dropout with
``seed=None`` whenever the caller passed a generator instead of a
seed (which is what ``TransformerBlock`` does), so the attention
dropout drew from OS entropy and same-seed blocks diverged.
"""

from __future__ import annotations

import numpy as np

from tensorforge import Tensor
from tensorforge.nn import MultiHeadAttention, TransformerBlock


def test_same_seed_attention_blocks_match_in_train_mode():
    a = MultiHeadAttention(16, 4, causal=True, dropout=0.3,
                           rng=np.random.default_rng(7))
    b = MultiHeadAttention(16, 4, causal=True, dropout=0.3,
                           rng=np.random.default_rng(7))
    a.train(); b.train()
    x = Tensor(np.random.default_rng(0).normal(size=(2, 5, 16)))
    assert np.array_equal(a(x).data, b(x).data)


def test_same_seed_transformer_blocks_match_in_train_mode():
    a = TransformerBlock(16, 4, dropout=0.3, seed=4); a.train()
    b = TransformerBlock(16, 4, dropout=0.3, seed=4); b.train()
    x = Tensor(np.random.default_rng(0).normal(size=(2, 5, 16)))
    assert np.array_equal(a(x).data, b(x).data)
