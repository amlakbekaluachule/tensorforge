"""Train a tiny character-level Transformer language model with TensorForge.

The model is the ``TransformerLM`` from ``tensorforge.nn`` — token +
positional embeddings, pre-norm blocks with causal multi-head attention
and GELU MLPs, trained with AdamW, a warmup+cosine schedule, label
smoothing and global-norm gradient clipping, all on the hand-written
autodiff engine (no PyTorch anywhere in the loop).

Corpus: ``examples/data/shakespeare_excerpt.txt`` — public-domain
Shakespeare (Hamlet, Macbeth, Julius Caesar, Henry V, The Merchant of
Venice, Romeo and Juliet, and Sonnets 18, 29 and 116), about 7.5 KB.
A model this small, trained this briefly, does not learn Shakespeare;
it learns spelling-ish statistics — perplexity drops from the uniform
baseline (vocab size) to the low teens. The script prints the loss and
perplexity curve so the claim is checkable, and finishes with a greedy
sample so the failure modes are visible too.

Run:  python examples/train_transformer.py [--steps 400] [--seed 0]
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorforge import (
    AdamW,
    TransformerLM,
    WarmupCosineLR,
    clip_grad_norm_,
    cross_entropy_loss,
    cross_entropy_with_logits_2d,
    no_grad,
)
from tensorforge.dataloader import DataLoader, Dataset

DATA_PATH = Path(__file__).resolve().parent / "data" / "shakespeare_excerpt.txt"


class CharTokenizer:
    """The world's simplest tokenizer: one integer per character."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi[c] for c in text], dtype=int)

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


def sample_batch(data: np.ndarray, batch_size: int, seq_len: int,
                 rng: np.random.Generator):
    """Random (input, target) windows; target is input shifted by one."""
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[s:s + seq_len] for s in starts])
    y = np.stack([data[s + 1:s + seq_len + 1] for s in starts])
    return x, y


class WindowDataset(Dataset):
    """Every (input, target) window of a token stream, as a Dataset.

    Sample ``i`` is the window starting at token ``i``; the target is
    the same window shifted by one token.  Training iterates these
    through a shuffling :class:`DataLoader`, so each epoch sees every
    window exactly once in a seeded random order — the same windows
    ``sample_batch`` drew i.i.d., but without replacement within an
    epoch and reproducible from the loader's seed alone.
    """

    def __init__(self, data: np.ndarray, seq_len: int):
        if len(data) <= seq_len + 1:
            raise ValueError("token stream too short for the window length")
        self.data = data
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.data) - self.seq_len - 1

    def __getitem__(self, index: int):
        s = int(index)
        return (self.data[s:s + self.seq_len],
                self.data[s + 1:s + self.seq_len + 1])


def evaluate(model: TransformerLM, data: np.ndarray, batch_size: int,
             seq_len: int, batches: int, rng: np.random.Generator) -> float:
    """Mean cross-entropy (nats) on held-out windows; exp() of it is perplexity."""
    was_training = model.training
    model.eval()
    losses = []
    with no_grad():
        for _ in range(batches):
            x, y = sample_batch(data, batch_size, seq_len, rng)
            losses.append(cross_entropy_with_logits_2d(model(x), y).item())
    model.train(was_training)
    return float(np.mean(losses))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=100)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    text = DATA_PATH.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    data = tokenizer.encode(text)
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    model = TransformerLM(vocab_size=tokenizer.vocab_size, d_model=args.d_model,
                          num_heads=args.num_heads, num_layers=args.num_layers,
                          max_len=args.seq_len, dropout=0.0, seed=args.seed)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(10, args.steps // 20)
    scheduler = WarmupCosineLR(opt, warmup_steps=warmup, total_steps=args.steps,
                               eta_min=args.lr * 0.05)

    print(f"corpus: {len(text)} chars, vocab {tokenizer.vocab_size}, "
          f"train tokens {len(train_data)}, val tokens {len(val_data)}")
    print(f"model: d_model {args.d_model}, {args.num_heads} heads, "
          f"{args.num_layers} layers, {model.num_parameters:,} parameters")
    print(f"uniform baseline perplexity = {tokenizer.vocab_size:.1f}")

    loader = DataLoader(WindowDataset(train_data, args.seq_len),
                        batch_size=args.batch_size, shuffle=True, seed=args.seed)
    batches = iter(loader)

    history = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        try:
            x, y = next(batches)
        except StopIteration:
            batches = iter(loader)
            x, y = next(batches)
        opt.zero_grad()
        logits = model(x)
        # Label smoothing is applied to the flattened per-token loss.
        loss = cross_entropy_loss(logits.reshape(-1, tokenizer.vocab_size),
                                  y.reshape(-1),
                                  label_smoothing=args.label_smoothing)
        loss.backward()
        grad_norm = clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        train_loss_value = loss.item()
        del logits, loss
        # Graph nodes form reference cycles (each node's backward closure
        # references the node), so a step's graph is reclaimed by the
        # cyclic GC, not by refcounting — and NumPy-heavy graphs allocate
        # few Python objects per megabyte, so the allocation-triggered
        # collections lag far behind. Collect explicitly each step.
        gc.collect()
        if step % args.eval_every == 0 or step == 1:
            val_loss = evaluate(model, val_data, args.batch_size, args.seq_len,
                                batches=4, rng=np.random.default_rng(1234))
            elapsed = time.perf_counter() - started
            history.append({"step": step, "train_loss": train_loss_value,
                            "val_loss": val_loss,
                            "val_perplexity": float(np.exp(val_loss)),
                            "lr": opt.lr, "grad_norm": grad_norm})
            print(f"step {step:4d}  train loss {train_loss_value:.4f}  "
                  f"val loss {val_loss:.4f}  val perplexity {np.exp(val_loss):6.2f}  "
                  f"lr {opt.lr:.5f}  ({elapsed:.1f}s)")

    final = history[-1]
    print(f"\nfinal validation perplexity: {final['val_perplexity']:.2f} "
          f"(uniform baseline {tokenizer.vocab_size:.1f})")

    prompt = "To be, or not to be"
    prompt_ids = tokenizer.encode(prompt)
    generated = model.generate(prompt_ids, max_new=120,
                               rng=np.random.default_rng(args.seed), temperature=0.8)
    print("\nsample (temperature 0.8), prompt in brackets:")
    print(f"[{prompt}]" + tokenizer.decode(generated[len(prompt_ids):]))

    results = {
        "config": vars(args),
        "vocab_size": tokenizer.vocab_size,
        "corpus_chars": len(text),
        "parameters": model.num_parameters,
        "history": history,
        "final_val_perplexity": final["val_perplexity"],
        "wall_seconds": time.perf_counter() - started,
    }
    out_path = Path(__file__).resolve().parent / "transformer_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
