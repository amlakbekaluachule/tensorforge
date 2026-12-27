"""Gradient checks and behavioural tests for the new layers and ops.

Gradient checks follow the house style: analytic gradients from the
engine vs central finite differences (``gradcheck``), on small shapes so
the O(n) perturbations stay cheap. Behavioural tests pin down the
semantics that gradcheck cannot: train/eval switching, running
statistics, causal masking, scatter-add embedding gradients.
"""

import numpy as np
import pytest

from tensorforge import (
    BatchNorm1d,
    Dropout,
    Embedding,
    LayerNorm,
    Linear,
    MultiHeadAttention,
    Tensor,
    TransformerBlock,
    cross_entropy_loss,
    gradcheck,
    no_grad,
    scaled_dot_product_attention,
    softmax,
)

rng = np.random.default_rng(11)


def check(fn, *shapes, tol=1e-5):
    inputs = [rng.normal(size=s) for s in shapes]
    ok, err = gradcheck(fn, inputs, tol=tol)
    assert ok, f"max relative gradient error {err:.2e}"


# -- new Tensor ops ---------------------------------------------------------

def test_gelu_gradcheck():
    check(lambda a: a.gelu().sum(), (3, 4))
    check(lambda a: (a.gelu() * a).sum(), (4, 4))


def test_silu_gradcheck():
    check(lambda a: a.silu().sum(), (3, 4))
    check(lambda a: (a.silu() ** 2).sum(), (4,))


def test_batched_matmul_gradcheck():
    check(lambda a, b: (a @ b).tanh().sum(), (2, 3, 4), (2, 4, 5))       # batched @ batched
    check(lambda a, b: (a @ b).sum(), (2, 3, 4), (4, 5))                 # batched @ single
    check(lambda a, b: (a @ b).sum() + (b @ a).sum(), (2, 3, 4), (2, 4, 3))  # both directions


def test_maximum_and_clip_gradcheck():
    check(lambda a, b: a.maximum(b).sum(), (3, 4), (3, 4))
    check(lambda a: a.clip(-0.5, 0.5).sum(), (4, 4))
    check(lambda a: (a * 2.0).maximum(a).tanh().sum(), (3, 3))


def test_var_and_std_gradcheck():
    check(lambda a: a.var(axis=1).sum(), (3, 4))
    check(lambda a: a.std(axis=0).sum(), (4, 3))
    check(lambda a: (a.var() * a).sum(), (5,))


def test_expand_and_transpose_gradcheck():
    check(lambda a: a.expand((3, 4)).sum(), (4,))
    check(lambda a: a.transpose((1, 0, 2)).tanh().sum(), (2, 3, 4))
    check(lambda a: a.swapaxes(-1, -2).sum(), (2, 3, 4))


# -- LayerNorm ---------------------------------------------------------------

def test_layernorm_normalises_rows():
    ln = LayerNorm(8)
    x = Tensor(rng.normal(size=(5, 8)) * 3.0 + 2.0)
    with no_grad():
        y = ln(x).data
    assert y.mean(axis=1) == pytest.approx(np.zeros(5), abs=1e-10)
    assert y.var(axis=1) == pytest.approx(np.ones(5), abs=1e-4)


def test_layernorm_gradcheck_input_and_params():
    ln = LayerNorm(6)
    proj = rng.normal(size=(4, 6))

    def fn(x, w, b):  # gradcheck passes Tensors; rebind them as the params
        ln.weight, ln.bias = w, b
        return (ln(x) * Tensor(proj)).sum()

    ok, err = gradcheck(fn, [rng.normal(size=(4, 6)), np.ones(6), np.zeros(6)], tol=1e-5)
    assert ok, f"LayerNorm gradient error {err:.2e}"


def test_layernorm_affine_applied():
    ln = LayerNorm(3)
    ln.weight = Tensor([2.0, 3.0, 4.0], requires_grad=True)
    ln.bias = Tensor([1.0, 0.0, -1.0], requires_grad=True)
    x = Tensor([[1.0, 2.0, 3.0]])
    with no_grad():
        y = ln(x).data
    raw = (np.array([1.0, 2.0, 3.0]) - 2.0) / np.sqrt(2.0 / 3.0 + 1e-5)
    assert y[0] == pytest.approx(raw * [2.0, 3.0, 4.0] + [1.0, 0.0, -1.0])


# -- BatchNorm ---------------------------------------------------------------

def test_batchnorm_train_normalises_and_tracks_stats():
    bn = BatchNorm1d(4)
    data = rng.normal(size=(64, 4)) * np.array([1.0, 2.0, 3.0, 4.0]) + np.array([5.0, -3.0, 0.0, 10.0])
    with no_grad():
        y = bn(Tensor(data)).data
    assert y.mean(axis=0) == pytest.approx(np.zeros(4), abs=1e-10)
    assert y.var(axis=0) == pytest.approx(np.ones(4), abs=1e-3)
    # Running stats moved 10% of the way from (0, 1) toward the batch stats.
    assert bn.running_mean == pytest.approx(0.1 * data.mean(axis=0), abs=1e-12)
    assert bn.running_var == pytest.approx(0.9 + 0.1 * data.var(axis=0, ddof=1), abs=1e-10)
    assert bn.num_batches_tracked == 1


def test_batchnorm_eval_uses_running_stats_and_is_deterministic():
    bn = BatchNorm1d(3)
    bn.running_mean = np.array([1.0, 2.0, 3.0])
    bn.running_var = np.array([4.0, 9.0, 16.0])
    bn.eval()
    x = Tensor([[1.0, 2.0, 3.0], [3.0, 5.0, 7.0]])
    with no_grad():
        y1 = bn(x).data
        y2 = bn(x).data
    expected = (x.data - bn.running_mean) / np.sqrt(bn.running_var + 1e-5)
    assert y1 == pytest.approx(expected)
    assert y1 == pytest.approx(y2)


def test_batchnorm_gradcheck_train_mode():
    bn = BatchNorm1d(4)
    proj = rng.normal(size=(6, 4))

    def fn(x, w, b):  # gradcheck passes Tensors; rebind them as the params
        bn.weight, bn.bias = w, b
        return (bn(x) * Tensor(proj)).sum()

    ok, err = gradcheck(fn, [rng.normal(size=(6, 4)), np.ones(4), np.zeros(4)], tol=1e-5)
    assert ok, f"BatchNorm gradient error {err:.2e}"


# -- Dropout -----------------------------------------------------------------

def test_dropout_eval_is_identity_and_train_scales():
    drop = Dropout(0.3, seed=5)
    x = Tensor(rng.normal(size=(200, 50)))
    drop.eval()
    with no_grad():
        assert drop(x).data == pytest.approx(x.data)
    drop.train()
    with no_grad():
        y = drop(x).data
    zero_fraction = float(np.mean(y == 0.0))
    assert 0.25 < zero_fraction < 0.35                      # ~p of entries dropped
    kept = y[y != 0.0]
    expected = x.data[y != 0.0] / 0.7
    assert kept == pytest.approx(expected)                 # inverted scaling
    assert y.mean() == pytest.approx(x.data.mean(), abs=0.05)  # expectation preserved


def test_dropout_gradcheck_p0():
    drop = Dropout(0.0, seed=0)
    check(lambda a: (drop(a) * a).sum(), (3, 3))


# -- Embedding ---------------------------------------------------------------

def test_embedding_forward_and_scatter_grad():
    emb = Embedding(6, 3, rng=np.random.default_rng(0))
    idx = np.array([[0, 2, 2], [4, 2, 0]])
    out = emb(idx)
    assert out.shape == (2, 3, 3)
    with no_grad():
        assert out.data[0, 0] == pytest.approx(emb.weight.data[0])
    out.sum().backward()
    counts = np.bincount(idx.reshape(-1), minlength=6)
    # Gradient of a sum w.r.t. a table row = number of times it was looked up.
    assert emb.weight.grad == pytest.approx(np.repeat(counts[:, None], 3, axis=1).astype(float))


def test_embedding_gradcheck():
    idx = np.array([[1, 3], [3, 0]])
    proj = rng.normal(size=(2, 2, 5))
    check(lambda w: (w[idx] * Tensor(proj)).sum(), (6, 5))


def test_embedding_rejects_out_of_range():
    emb = Embedding(4, 2)
    with pytest.raises(IndexError):
        emb(np.array([0, 4]))


# -- Attention ---------------------------------------------------------------

def test_attention_shapes_and_softmax_rows():
    q = Tensor(rng.normal(size=(2, 3, 4, 8)))
    k = Tensor(rng.normal(size=(2, 3, 5, 8)))
    v = Tensor(rng.normal(size=(2, 3, 5, 8)))
    with no_grad():
        out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 3, 4, 8)
    assert weights.data.sum(axis=-1) == pytest.approx(np.ones((2, 3, 4)), abs=1e-10)


def test_attention_causal_mask_blocks_future():
    attn = MultiHeadAttention(8, 2, causal=True, seed=0)
    x = rng.normal(size=(1, 4, 8))
    with no_grad():
        base = attn(Tensor(x)).data
        perturbed = x.copy()
        perturbed[0, 3] += 10.0          # change only the LAST position
        after = attn(Tensor(perturbed)).data
    # Earlier positions must be bit-identical: they cannot see the future.
    assert after[0, :3] == pytest.approx(base[0, :3])
    assert not np.allclose(after[0, 3], base[0, 3])
    weights = attn.last_weights
    future = weights[0, 0][np.triu_indices(4, 1)]
    assert np.all(future == 0.0)


def test_attention_gradcheck():
    attn = MultiHeadAttention(8, 2, causal=False, seed=1)
    proj = rng.normal(size=(1, 3, 8))
    check(lambda x: (attn(x) * Tensor(proj)).sum(), (1, 3, 8))


def test_transformer_block_gradcheck():
    block = TransformerBlock(8, 2, d_ff=16, dropout=0.0, causal=True, seed=2)
    proj = rng.normal(size=(1, 3, 8))
    check(lambda x: (block(x) * Tensor(proj)).sum(), (1, 3, 8))


def test_transformer_block_residual_identity_at_zero_init():
    # With attention/MLP output projections zeroed, a pre-norm block is the
    # identity — the residual-stream property that makes deep stacks train.
    block = TransformerBlock(8, 2, d_ff=16, seed=3)
    block.attn.out_proj.weight = Tensor(np.zeros((8, 8)), requires_grad=True)
    block.attn.out_proj.bias = Tensor(np.zeros(8), requires_grad=True)
    last_linear = block.mlp.modules[-2]
    last_linear.weight = Tensor(np.zeros((16, 8)), requires_grad=True)
    last_linear.bias = Tensor(np.zeros(8), requires_grad=True)
    x = Tensor(rng.normal(size=(2, 4, 8)))
    with no_grad():
        assert block(x).data == pytest.approx(x.data)


# -- Label smoothing ---------------------------------------------------------

def test_label_smoothing_matches_definition():
    logits = Tensor([[2.0, 0.5, -1.0], [0.0, 1.0, 0.5]], requires_grad=True)
    targets = np.array([0, 2])
    eps = 0.1
    loss = cross_entropy_loss(logits, targets, label_smoothing=eps)
    logp = np.log(softmax(logits).data)
    nll = -logp[np.arange(2), targets].mean()
    smooth = -logp.mean(axis=1).mean()
    assert loss.item() == pytest.approx((1 - eps) * nll + eps * smooth)
    # eps=0 reduces to plain cross-entropy exactly.
    plain = cross_entropy_loss(logits, targets)
    manual = -logp[np.arange(2), targets].mean()
    assert plain.item() == pytest.approx(manual)
    # Smoothing never lets the loss reach 0, even for perfect predictions.
    confident = Tensor([[100.0, -100.0, -100.0]])
    smoothed = cross_entropy_loss(confident, np.array([0]), label_smoothing=0.1)
    assert smoothed.item() > 0.05


def test_label_smoothing_gradcheck():
    targets = np.array([0, 1, 2])
    check(lambda a: cross_entropy_loss(a, targets, label_smoothing=0.2), (3, 4))
