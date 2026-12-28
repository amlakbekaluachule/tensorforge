"""Gradient checkpointing: identical gradients, drastically fewer
retained graph nodes, and correct behaviour with dropout in train
mode (the RNG-state snapshot must make the recompute redraw the same
mask).
"""

from __future__ import annotations

import numpy as np

from tensorforge import Tensor
from tensorforge.checkpoint import CheckpointedBlock, checkpoint
from tensorforge.nn import TransformerBlock
from tensorforge.tensor import _ancestors


def _run(block_fn, x, seed_grad):
    x = Tensor(x.copy(), requires_grad=True)
    y = block_fn(x)
    loss = (y * Tensor(seed_grad)).sum()     # linear probe: full-rank adjoint
    loss.backward()
    return y.data, x.grad


def _param_grads(block):
    return [p.grad.copy() for p in block.parameters()]


def _zero_param_grads(block):
    for p in block.parameters():
        p.zero_grad()


def test_gradients_identical_to_non_checkpointed_path():
    block = TransformerBlock(d_model=16, num_heads=4, dropout=0.0, seed=3)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 5, 16))
    probe = rng.normal(size=(2, 5, 16))

    y_ref, gx_ref = _run(block, x, probe)
    ref_params = _param_grads(block)
    _zero_param_grads(block)

    y_ck, gx_ck = _run(lambda t: checkpoint(block, t), x, probe)
    ck_params = _param_grads(block)

    assert np.allclose(y_ref, y_ck, atol=1e-12)
    assert np.allclose(gx_ref, gx_ck, atol=1e-10)
    for a, b in zip(ref_params, ck_params):
        assert np.allclose(a, b, atol=1e-10)


def test_retained_graph_nodes_collapse():
    block = TransformerBlock(d_model=16, num_heads=4, dropout=0.0, seed=3)
    rng = np.random.default_rng(0)
    x = Tensor(rng.normal(size=(2, 5, 16)), requires_grad=True)

    plain_nodes = len(_ancestors(block(x)))
    ck_out = checkpoint(block, x)
    ck_nodes = len(_ancestors(ck_out))
    # The plain block retains every intermediate (attention, norms,
    # MLP: dozens of nodes); the checkpointed output retains only
    # itself and its input.
    assert plain_nodes > 20
    assert ck_nodes == 2


def test_dropout_mask_is_replayed_in_the_recompute():
    # p = 0.3 in train mode: without the RNG snapshot the recompute
    # would draw a different mask and the gradients would diverge.
    # Each run gets a freshly seeded block so both start from the same
    # generator state (the reference forward itself advances it).
    def fresh_block():
        b = TransformerBlock(d_model=16, num_heads=4, dropout=0.3, seed=4)
        b.train()
        return b

    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 5, 16))
    probe = rng.normal(size=(2, 5, 16))

    _, gx_ref = _run(fresh_block(), x, probe)
    _, gx_ck = _run(lambda t: checkpoint(fresh_block(), t), x, probe)
    assert np.allclose(gx_ref, gx_ck, atol=1e-10)


def test_stacked_checkpointed_blocks_and_passthrough():
    blocks = [CheckpointedBlock(TransformerBlock(d_model=8, num_heads=2,
                                                  dropout=0.0, seed=s))
              for s in range(3)]
    rng = np.random.default_rng(2)
    x = Tensor(rng.normal(size=(1, 4, 8)), requires_grad=True)
    y = x
    for b in blocks:
        y = b(y)
    retained = len(_ancestors(y))
    assert retained <= 2 * len(blocks) + 1          # ~2 nodes per block
    y.sum().backward()
    assert np.isfinite(x.grad).all()
    # Input without grad: checkpoint() is a plain call — the output
    # carries the block's real graph (parameters require grad), not
    # the single-parent checkpoint wrapper.
    plain = Tensor(rng.normal(size=(1, 4, 8)))
    out = checkpoint(blocks[0].module, plain)
    assert len(_ancestors(out)) > 2
