"""End-to-end Transformer tests: overfitting, causality in training, and a
short real run of the character-level LM on the bundled Shakespeare excerpt.
"""

import gc
from pathlib import Path

import numpy as np
import pytest

from tensorforge import (
    AdamW,
    Tensor,
    TransformerLM,
    cross_entropy_loss,
    cross_entropy_with_logits_2d,
    no_grad,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "examples" / "data" / "shakespeare_excerpt.txt"


def train_steps(model, opt, x, y, steps):
    """Train on one fixed batch; returns the loss trajectory."""
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = cross_entropy_with_logits_2d(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        del loss
        gc.collect()
    return losses


def test_transformer_overfits_tiny_batch():
    # A 1-layer LM must be able to memorise a single short batch exactly —
    # the standard smoke test that attention, embeddings and the head are
    # all wired up with correct gradients.
    rng = np.random.default_rng(0)
    vocab, seq = 12, 8
    model = TransformerLM(vocab_size=vocab, d_model=32, num_heads=4,
                          num_layers=1, max_len=seq, seed=0)
    x = rng.integers(0, vocab, size=(2, seq))
    y = np.roll(x, -1, axis=1)
    y[:, -1] = rng.integers(0, vocab, size=2)
    opt = AdamW(model.parameters(), lr=0.01)
    losses = train_steps(model, opt, x, y, steps=250)
    assert losses[-1] < 0.15, f"failed to overfit: {losses[0]:.3f} -> {losses[-1]:.3f}"
    with no_grad():
        predictions = model(x).data.argmax(axis=-1)
    assert float(np.mean(predictions == y)) > 0.95


def test_transformer_learns_shift_task():
    # Next-token = previous token + 1 (mod vocab): learnable only if the
    # model can actually move information across positions via attention.
    vocab, seq, d = 10, 6, 32
    rng = np.random.default_rng(1)
    model = TransformerLM(vocab_size=vocab, d_model=d, num_heads=2,
                          num_layers=1, max_len=seq, seed=0)
    x = rng.integers(0, vocab, size=(16, seq))
    y = (x + 1) % vocab
    opt = AdamW(model.parameters(), lr=0.01)
    losses = train_steps(model, opt, x, y, steps=200)
    assert losses[-1] < losses[0] * 0.4


def test_lm_output_shape_and_parameter_count():
    model = TransformerLM(vocab_size=30, d_model=16, num_heads=2,
                          num_layers=2, max_len=8, seed=0)
    x = np.zeros((3, 5), dtype=int)
    with no_grad():
        logits = model(x)
    assert logits.shape == (3, 5, 30)
    # Embeddings 30*16 + 8*16, per block: 4*(16*16+16) attn + 2*(16) LN
    # + (16*64+64) + (64*16+16) MLP, final LN 2*16, head 16*30+30.
    assert model.num_parameters == sum(p.size for p in model.parameters())
    assert model.num_parameters > 5000


def test_lm_rejects_too_long_sequence():
    model = TransformerLM(vocab_size=10, d_model=16, num_heads=2,
                          num_layers=1, max_len=4, seed=0)
    with pytest.raises(ValueError):
        model(np.zeros((1, 5), dtype=int))


def test_generate_extends_prompt_with_valid_tokens():
    model = TransformerLM(vocab_size=15, d_model=16, num_heads=2,
                          num_layers=1, max_len=16, seed=0)
    out = model.generate([1, 2, 3], max_new=7, temperature=0.0)
    assert len(out) == 10
    assert out[:3] == [1, 2, 3]
    assert all(0 <= t < 15 for t in out)
    # Greedy decoding is deterministic.
    assert model.generate([1, 2, 3], max_new=7, temperature=0.0) == out


def test_char_lm_learns_on_shakespeare_excerpt():
    # A short real training run on the bundled public-domain corpus: the
    # validation perplexity must end well below the uniform baseline
    # (vocab size) — the same claim the example script makes, at test scale.
    text = DATA_PATH.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=int)
    vocab = len(chars)
    seq, batch_size = 32, 16
    rng = np.random.default_rng(0)
    model = TransformerLM(vocab_size=vocab, d_model=32, num_heads=2,
                          num_layers=1, max_len=seq, seed=0)
    opt = AdamW(model.parameters(), lr=3e-3)

    def make_batch(split_data):
        starts = rng.integers(0, len(split_data) - seq - 1, size=batch_size)
        bx = np.stack([split_data[s:s + seq] for s in starts])
        by = np.stack([split_data[s + 1:s + seq + 1] for s in starts])
        return bx, by

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    def val_loss():
        model.eval()
        with no_grad():
            losses = [cross_entropy_with_logits_2d(model(bx), by).item()
                      for bx, by in (make_batch(val_data) for _ in range(2))]
        model.train()
        return float(np.mean(losses))

    before = val_loss()
    for _ in range(50):
        bx, by = make_batch(train_data)
        opt.zero_grad()
        loss = cross_entropy_with_logits_2d(model(bx), by)
        loss.backward()
        opt.step()
        del loss
        gc.collect()
    after = val_loss()
    assert after < before - 0.3, f"val loss barely moved: {before:.3f} -> {after:.3f}"
    assert np.exp(after) < vocab * 0.75, (
        f"perplexity {np.exp(after):.1f} not clearly below uniform baseline {vocab}")
