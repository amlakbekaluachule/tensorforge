"""Neural-network layers built on the TensorForge autodiff engine.

Beyond the original ``Linear``/``MLP`` this module now carries the layers a
modern sequence model needs — ``LayerNorm``, ``BatchNorm1d``, ``Dropout``,
``Embedding``, multi-head self-attention and a full pre-norm Transformer
block plus a character-level ``TransformerLM`` — all expressed with the
engine's primitive ops, so every one of them is gradient-checked against
finite differences in the test suite, and all of them support second-order
gradients through the VJP machinery.
"""

from __future__ import annotations

import numpy as np

from .init import (
    calculate_gain,
    kaiming_normal_,
    kaiming_uniform_,
    xavier_normal_,
    xavier_uniform_,
)
from .losses import softmax
from .tensor import Tensor, no_grad

_ACTIVATIONS = {
    "relu": lambda t: t.relu(),
    "tanh": lambda t: t.tanh(),
    "sigmoid": lambda t: t.sigmoid(),
    "gelu": lambda t: t.gelu(),
    "silu": lambda t: t.silu(),
    "identity": lambda t: t,
    None: lambda t: t,
}


class Module:
    """Base class with a parameter registry (like a miniature torch.nn).

    Submodules are discovered by walking ``__dict__``: any ``Tensor`` with
    ``requires_grad``, any nested ``Module``, and any list/tuple of modules
    is picked up. Modules also carry a ``training`` flag — ``train()`` and
    ``eval()`` flip it recursively, and stateful layers (``BatchNorm1d``,
    ``Dropout``) read it in ``forward``.
    """

    def __init__(self):
        self.training = True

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

    def train(self, mode: bool = True):
        self.training = mode
        for value in self.__dict__.values():
            if isinstance(value, Module):
                value.train(mode)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, x, *args, **kwargs):
        return self.forward(x, *args, **kwargs)

    def forward(self, x, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError


class Linear(Module):
    """y = x W + b with He/Xavier initialisation depending on activation.

    Works for any input with ``ndim >= 2``: the matmul broadcasts over
    leading (batch, time) axes, so the same layer serves an MLP on
    ``(N, D)`` and the projections inside attention on ``(B, T, D)``.
    """

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator | None = None,
                 activation: str | None = None, bias: bool = True,
                 init_scheme: str | None = None):
        super().__init__()
        rng = rng or np.random.default_rng()
        if init_scheme is None:
            if activation == "relu":
                scale = np.sqrt(2.0 / in_features)          # He init
            else:
                scale = np.sqrt(1.0 / in_features)          # Xavier-ish
            self.weight = Tensor(rng.normal(0.0, scale, size=(in_features, out_features)),
                                 requires_grad=True)
        else:
            # Named schemes from tensorforge.init; the nonlinearity for
            # the gain is the layer's own activation (linear if unset).
            weight = Tensor(np.zeros((in_features, out_features)), requires_grad=True)
            nonlin = activation if activation is not None else "linear"
            if init_scheme == "xavier_normal":
                xavier_normal_(weight, gain=calculate_gain(nonlin), rng=rng)
            elif init_scheme == "xavier_uniform":
                xavier_uniform_(weight, gain=calculate_gain(nonlin), rng=rng)
            elif init_scheme == "kaiming_normal":
                kaiming_normal_(weight, nonlinearity=nonlin, rng=rng)
            elif init_scheme == "kaiming_uniform":
                kaiming_uniform_(weight, nonlinearity=nonlin, rng=rng)
            else:
                raise ValueError(
                    f"unknown init_scheme {init_scheme!r}; choose from xavier_normal, "
                    "xavier_uniform, kaiming_normal, kaiming_uniform")
            self.weight = weight
        self.bias = Tensor(np.zeros(out_features), requires_grad=True) if bias else None
        self.in_features, self.out_features = in_features, out_features

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias  # bias broadcasts over leading axes
        return out


class Activation(Module):
    def __init__(self, name: str):
        super().__init__()
        if name not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {name!r}; choose from {sorted(k for k in _ACTIVATIONS if k)}")
        self.name = name

    def forward(self, x: Tensor) -> Tensor:
        return _ACTIVATIONS[self.name](x)


class Sequential(Module):
    """Chain modules in order: ``Sequential(Linear, Activation, Linear)``."""

    def __init__(self, *modules: Module):
        super().__init__()
        self.modules = list(modules)

    def forward(self, x: Tensor) -> Tensor:
        for module in self.modules:
            x = module(x)
        return x


class MLP(Module):
    """Multi-layer perceptron: Linear -> act -> Linear -> act -> ... -> Linear."""

    def __init__(self, layer_sizes, activation: str = "relu", seed: int = 0):
        super().__init__()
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


# ---------------------------------------------------------------------------
# Normalisation layers
# ---------------------------------------------------------------------------

class LayerNorm(Module):
    """Layer normalisation over the last axis (Ba et al., 2016).

    ``y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta`` with the
    mean/variance computed per row, so the layer is batch-independent (and
    identical in train and eval mode — there is nothing to accumulate).
    Written from primitive ops, hence exactly differentiable, twice.
    """

    def __init__(self, normalized_dim: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_dim = normalized_dim
        self.eps = eps
        self.weight = Tensor(np.ones(normalized_dim), requires_grad=True)   # gamma
        self.bias = Tensor(np.zeros(normalized_dim), requires_grad=True)    # beta

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.normalized_dim:
            raise ValueError(f"LayerNorm expected last dim {self.normalized_dim}, got {x.shape[-1]}")
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        centred = x - mean
        normed = centred / (var + self.eps).sqrt()
        return normed * self.weight + self.bias


class BatchNorm1d(Module):
    """Batch normalisation for ``(N, D)`` inputs (Ioffe & Szegedy, 2015).

    Train mode normalises with the batch's own mean/variance and updates
    the running statistics (exponential moving averages, kept as plain
    NumPy buffers — they are state, not parameters). Eval mode normalises
    with the running statistics, making the layer a fixed affine map.
    The normalisation itself uses the *biased* variance; the running
    variance tracks the unbiased estimate, matching PyTorch.
    """

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.momentum, self.eps = momentum, eps
        self.weight = Tensor(np.ones(num_features), requires_grad=True)
        self.bias = Tensor(np.zeros(num_features), requires_grad=True)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.num_batches_tracked = 0

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_features:
            raise ValueError(f"BatchNorm1d expected (N, {self.num_features}), got {x.shape}")
        if self.training:
            n = x.shape[0]
            if n < 2:
                raise ValueError("BatchNorm1d needs a batch of at least 2 in train mode")
            mean = x.mean(axis=0, keepdims=True)
            var = x.var(axis=0, keepdims=True)
            with no_grad():
                batch_mean = x.data.mean(axis=0)
                batch_var_biased = x.data.var(axis=0)
                batch_var_unbiased = batch_var_biased * n / (n - 1)
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var_unbiased
                self.num_batches_tracked += 1
        else:
            mean = Tensor(self.running_mean.reshape(1, -1))
            var = Tensor(self.running_var.reshape(1, -1))
        normed = (x - mean) / (var + self.eps).sqrt()
        return normed * self.weight + self.bias


class Dropout(Module):
    """Inverted dropout (Srivastava et al., 2014).

    Train mode zeroes each element with probability ``p`` and scales the
    survivors by ``1 / (1 - p)``, so the expected value is unchanged and
    eval mode is the identity. The mask is a constant as far as autodiff
    is concerned — correct, since the mask is sampled, not computed.
    """

    def __init__(self, p: float = 0.5, seed: int | None = None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        self.p = p
        self.rng = np.random.default_rng(seed)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = (self.rng.random(x.shape) >= self.p).astype(np.float64)
        return x * Tensor(keep / (1.0 - self.p))


class Embedding(Module):
    """Learned lookup table: integer indices -> dense vectors.

    ``forward`` takes an integer NumPy array of any shape ``S`` and returns
    ``(S..., embedding_dim)``. The gradient w.r.t. the table is a
    scatter-add (repeated indices accumulate), which is exactly the
    ``__getitem__`` backward rule — infrequent tokens simply receive no
    gradient on steps where they do not appear.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int,
                 rng: np.random.Generator | None = None):
        super().__init__()
        rng = rng or np.random.default_rng()
        scale = 1.0 / np.sqrt(embedding_dim)
        self.weight = Tensor(rng.normal(0.0, scale, size=(num_embeddings, embedding_dim)),
                             requires_grad=True)
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim

    def forward(self, indices) -> Tensor:
        indices = np.asarray(indices, dtype=int)
        if indices.size and (indices.min() < 0 or indices.max() >= self.num_embeddings):
            raise IndexError(f"embedding index out of range [0, {self.num_embeddings})")
        return self.weight[indices]


# ---------------------------------------------------------------------------
# Attention and the Transformer
# ---------------------------------------------------------------------------

def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor,
                                 causal: bool = False):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, optionally causal.

    ``q``, ``k``, ``v`` have shape ``(..., T_q/T_k, d)``; the softmax runs
    over the key axis. With ``causal=True`` position ``i`` may only attend
    to positions ``<= i``: a constant upper-triangular mask of ``-1e9`` is
    added to the scores before the softmax (a large finite penalty rather
    than ``-inf``, which would produce NaNs in the backward pass at the
    fully-masked... there are none here since the diagonal is always
    visible — but finite keeps every intermediate finite regardless).
    When ``T_q < T_k`` — the cached-decoding case, where a short block of
    new queries is scored against a longer history of keys — the query
    block is *right-aligned*: query ``i`` sits at absolute position
    ``i + (T_k - T_q)`` and may attend to every key up to there. (An
    earlier version applied the square mask verbatim, so a single
    decoding query against five cached keys attended only to key 0.)
    Returns ``(output, attention_weights)``.
    """
    d_k = q.shape[-1]
    scores = (q @ k.swapaxes(-1, -2)) * (1.0 / np.sqrt(d_k))
    if causal:
        t_q, t_k = q.shape[-2], k.shape[-2]
        # Right-align the query block against the key history; the
        # offset is 0 in the usual self-attention case T_q == T_k and
        # also when T_q > T_k (left-aligned is the only reading there).
        offset = max(t_k - t_q, 0)
        future = np.arange(t_k)[None, :] > (np.arange(t_q)[:, None] + offset)
        mask = np.where(future, -1e9, 0.0)
        scores = scores + Tensor(mask)
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


class MultiHeadAttention(Module):
    """Multi-head self-attention (Vaswani et al., 2017).

    Input and output are ``(B, T, d_model)``. The input is projected to
    queries, keys and values, split into ``num_heads`` heads of width
    ``d_model / num_heads`` that attend in parallel, then concatenated
    and mixed by an output projection. With ``causal=True`` this is the
    decoder-style masked attention used by GPT-style language models.
    """

    def __init__(self, d_model: int, num_heads: int, causal: bool = False,
                 dropout: float = 0.0, rng: np.random.Generator | None = None,
                 seed: int | None = None):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by num_heads {num_heads}")
        rng = rng or np.random.default_rng(seed)
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.causal = causal
        self.q_proj = Linear(d_model, d_model, rng=rng)
        self.k_proj = Linear(d_model, d_model, rng=rng)
        self.v_proj = Linear(d_model, d_model, rng=rng)
        self.out_proj = Linear(d_model, d_model, rng=rng)
        # Seed the attention dropout from the shared generator when no
        # explicit seed was given: Dropout(seed=None) would draw from
        # OS entropy, making two identically seeded blocks diverge in
        # train mode.  The draw happens after the projections, so the
        # weight initialisation sequence is unchanged.
        if seed is None:
            seed = int(rng.integers(0, 2**31 - 1))
        self.attn_dropout = Dropout(dropout, seed=seed)
        self.last_weights = None  # (B, H, T, T) NumPy copy, for inspection/tests

    def _split_heads(self, x: Tensor, batch: int, seq: int) -> Tensor:
        return x.reshape(batch, seq, self.num_heads, self.head_dim).transpose((0, 2, 1, 3))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[2] != self.d_model:
            raise ValueError(f"MultiHeadAttention expected (B, T, {self.d_model}), got {x.shape}")
        batch, seq, _ = x.shape
        q = self._split_heads(self.q_proj(x), batch, seq)
        k = self._split_heads(self.k_proj(x), batch, seq)
        v = self._split_heads(self.v_proj(x), batch, seq)
        attended, weights = scaled_dot_product_attention(q, k, v, causal=self.causal)
        self.last_weights = weights.data.copy()
        attended = self.attn_dropout(attended)
        merged = attended.transpose((0, 2, 1, 3)).reshape(batch, seq, self.d_model)
        return self.out_proj(merged)


class TransformerBlock(Module):
    """Pre-norm Transformer block: ``x += Attn(LN(x))``; ``x += MLP(LN(x))``.

    Pre-norm (residual stream kept clean, normalisation inside each
    branch) is the layout used by GPT-2 and most modern decoders; it
    trains stably without learning-rate warmup gymnastics at this scale.
    The MLP expands to ``d_ff`` (default 4 * d_model) with a GELU.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int | None = None,
                 dropout: float = 0.0, causal: bool = True, seed: int = 0):
        super().__init__()
        rng = np.random.default_rng(seed)
        d_ff = d_ff or 4 * d_model
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, causal=causal,
                                       dropout=dropout, rng=rng)
        self.ln2 = LayerNorm(d_model)
        self.mlp = Sequential(
            Linear(d_model, d_ff, rng=rng, activation="gelu"),
            Activation("gelu"),
            Dropout(dropout, seed=seed + 1),
            Linear(d_ff, d_model, rng=rng),
            Dropout(dropout, seed=seed + 2),
        )
        self.d_model = d_model

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TransformerLM(Module):
    """A small GPT-style character/token language model.

    Token embedding + learned positional embedding, a stack of
    :class:`TransformerBlock`\\ s, a final LayerNorm, and a linear head
    back to vocabulary logits. ``forward`` maps an integer array of shape
    ``(B, T)`` to logits ``(B, T, vocab_size)``; position ``t`` of the
    output is the prediction for token ``t + 1`` (the causal mask in every
    block is what enforces that information only flows forward).
    """

    def __init__(self, vocab_size: int, d_model: int = 128, num_heads: int = 4,
                 num_layers: int = 2, max_len: int = 512, d_ff: int | None = None,
                 dropout: float = 0.0, seed: int = 0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.vocab_size, self.d_model, self.max_len = vocab_size, d_model, max_len
        self.tok_embedding = Embedding(vocab_size, d_model, rng=rng)
        self.pos_embedding = Embedding(max_len, d_model, rng=rng)
        self.blocks = [TransformerBlock(d_model, num_heads, d_ff=d_ff,
                                        dropout=dropout, causal=True, seed=seed + 10 + i)
                       for i in range(num_layers)]
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size, rng=rng)
        self.drop = Dropout(dropout, seed=seed + 3)

    def forward(self, indices) -> Tensor:
        indices = np.asarray(indices, dtype=int)
        if indices.ndim != 2:
            raise ValueError(f"TransformerLM expected indices of shape (B, T), got {indices.shape}")
        seq = indices.shape[1]
        if seq > self.max_len:
            raise ValueError(f"sequence length {seq} exceeds max_len {self.max_len}")
        positions = np.arange(seq)
        x = self.tok_embedding(indices) + self.pos_embedding(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @property
    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.parameters()))

    def generate(self, prompt_indices, max_new: int, rng: np.random.Generator | None = None,
                 temperature: float = 1.0):
        """Autoregressive sampling: extend ``prompt_indices`` by ``max_new`` tokens.

        ``temperature=0`` (or ``None``) is greedy argmax decoding; positive
        temperatures sample from the softmax of ``logits / temperature``.
        Runs under ``no_grad`` in eval mode and restores the module's
        previous training state afterwards.
        """
        rng = rng or np.random.default_rng()
        was_training = self.training
        self.eval()
        sequence = [int(i) for i in prompt_indices]
        try:
            with no_grad():
                for _ in range(max_new):
                    window = np.array(sequence[-self.max_len:], dtype=int).reshape(1, -1)
                    logits = self(window).data[0, -1]
                    if temperature is None or temperature == 0.0:
                        nxt = int(np.argmax(logits))
                    else:
                        probs = np.exp((logits - logits.max()) / temperature)
                        probs /= probs.sum()
                        nxt = int(rng.choice(len(probs), p=probs))
                    sequence.append(nxt)
        finally:
            self.train(was_training)
        return sequence
