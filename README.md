<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0ea5e9,100:7c3aed&height=180&section=header&text=TensorForge&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Reverse-mode%20autodiff%20%2B%20neural%20nets%20from%20scratch&descAlignY=58&descSize=18" width="100%" alt="TensorForge"/>

<div align="center">

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Train_in_your_browser-22d3ee?style=for-the-badge)](https://amlakbekaluachule.github.io/tensorforge/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/Dependencies-NumPy_only-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-99_passing-34d399?style=for-the-badge)](#-verification)
[![Star](https://img.shields.io/github/stars/amlakbekaluachule/tensorforge?style=for-the-badge&color=fbbf24)](https://github.com/amlakbekaluachule/tensorforge/stargazers)

**Every gradient in this repo is derived, implemented, and numerically verified by hand.**
No PyTorch. No TensorFlow. No JAX. Just the chain rule, a DAG, and NumPy.

</div>

---

## 🎮 Live demo

**[amlakbekaluachule.github.io/tensorforge](https://amlakbekaluachule.github.io/tensorforge/)** — train a neural
network in your browser: spiral / moons / XOR / circles datasets,
architecture + learning-rate controls, live decision boundary, loss curve, and a gradient-flow visualization
where edge thickness is |weight| and node glow is gradient magnitude.

> Note: the browser demo is a separate JavaScript port of the MLP backprop idea — it is **not** the Python
> TensorForge engine running in the browser, and it is not identical code. The MNIST result below comes from
> the Python library in this repo.

## ⚡ Quick start

```bash
git clone https://github.com/amlakbekaluachule/tensorforge.git
cd tensorforge
pip install -r requirements.txt
python examples/train.py        # XOR + 3-class spiral + sine regression
python examples/train_transformer.py   # tiny char-level Transformer LM on Shakespeare
python examples/second_order.py        # Newton vs gradient descent (Hessians/HVPs)
python -m pytest -q             # 99 tests, incl. numerical gradient checks
```

```python
import numpy as np
from tensorforge import MLP, Adam, Tensor, cross_entropy_loss
from tensorforge.data import spiral_data

X, y = spiral_data(n_per_class=200, n_classes=3, seed=0)
model = MLP([2, 64, 64, 3], activation="relu", seed=0)
opt = Adam(model.parameters(), lr=0.01)

for epoch in range(600):
    opt.zero_grad()
    loss = cross_entropy_loss(model(Tensor(X)), y)
    loss.backward()   # reverse-mode autodiff over the whole graph
    opt.step()
```

## 🧮 The math

A computation is a directed acyclic graph. Each node $v$ computes its value from parents
$u_1,\dots,u_k$; reverse-mode differentiation propagates adjoints $\bar{v} = \partial L / \partial v$
backwards through local Jacobians:

$$\bar{u_i} \;{+}{=}\; \bar{v}\,\frac{\partial v}{\partial u_i}$$

summing over **every** child that consumed $u_i$ — which is why shared subexpressions and residual-style
reuse accumulate gradients correctly. Three details make it actually work:

| Detail | Why it matters |
|---|---|
| **Unbroadcasting** | Forward ops broadcast like NumPy (`(N,1) + (N,D)`); backward sums gradients back down to each operand's original shape |
| **Stable log-softmax** | Cross-entropy subtracts the row max before exponentiating, so logits of ±1000 neither overflow nor lose the gradient |
| **Gradient checking** | Every op is verified against central finite differences $\frac{f(x+\varepsilon)-f(x-\varepsilon)}{2\varepsilon}$ in the test suite |

## 🏗️ Architecture

```
tensorforge/
├── tensor.py     # Tensor + reverse-mode engine (topological backward, no_grad,
│                 #   per-op VJP rules so gradients are themselves differentiable)
├── autograd.py   # functional grad / jacobian / hessian / hvp (Pearlmutter trick),
│                 #   gradient-norm clipping
├── nn.py         # Module / Linear / MLP / Sequential, LayerNorm, BatchNorm1d,
│                 #   Dropout, Embedding, MultiHeadAttention, TransformerBlock,
│                 #   TransformerLM; He & Xavier init
├── optim.py      # SGD (momentum + Nesterov), Adam, AdamW (decoupled decay);
│                 #   cosine / warmup+cosine / warmup+linear / step / exponential
│                 #   schedules, OneCycleLR and ReduceLROnPlateau
├── losses.py     # MSE, Huber, stable BCE-with-logits, stable log-softmax,
│                 #   cross-entropy with label smoothing (flat + sequence forms)
├── gradcheck.py  # numerical vs analytic gradient verification
├── quantization.py # INT8 post-training quantization: per-channel weight
│                 #   scales, dynamic per-row activation scales, int32 accumulation
├── checkpoint.py # gradient checkpointing: recompute activations in backward,
│                 #   identical gradients, dropout-RNG state replay
├── mixed_precision.py # dynamic loss scaling + fp16 master weights (simulated)
├── dataloader.py # Dataset / TensorDataset / Subset / TransformedDataset,
│                 #   DataLoader (seeded per-epoch shuffling, drop_last),
│                 #   Normalize / OneHot / Compose transforms
├── init.py       # Xavier/Glorot + Kaiming/He initialisation with gains;
│                 #   Linear accepts init_scheme=...; statistics and deep-stack
│                 #   signal propagation are pinned in tests/test_init.py
├── serialization.py # model checkpointing: versioned save/load of params +
│                 #   optimizer + scheduler state; resume reproduces the
│                 #   uninterrupted trajectory (pinned at atol=1e-12 in tests)
└── data.py       # deterministic XOR / spiral / moons / sine datasets
examples/train.py # end-to-end training demos with printed metrics
examples/train_transformer.py # char-level Transformer LM on bundled Shakespeare
examples/data/shakespeare_excerpt.txt # public-domain corpus for the LM (~7.5 KB)
examples/transformer_results.json     # recorded output of the LM run below
examples/second_order.py  # Newton vs GD on Rosenbrock, with exact Hessians/HVPs
examples/benchmark.py     # TensorForge vs raw NumPy and vs scikit-learn timings
examples/mnist_experiment.py # MNIST MLP + scikit-learn baseline (see below);
                  #   both it and train_transformer.py now batch through the DataLoader
examples/mnist_results.json  # recorded output of the MNIST run below
docs/             # live browser demo (GitHub Pages, zero build step)
tests/            # pytest: gradchecks (incl. every new op/layer), second-order
                  # identities, broadcasting, convergence, stability, LM training
```

**Ops:** `+ − × ÷`, scalar `**`, `@` matmul (2-D and batched/broadcast batch axes), transpose /
swapaxes, reshape, `expand` (broadcast), slicing + scatter-add (incl. repeated indices),
`sum`/`mean`/`var`/`std` reductions, `exp`/`log`/`sqrt`, `maximum`, `clip`,
`relu`/`tanh`/`sigmoid`/`gelu`/`silu` — all broadcasting-aware, all with VJP rules,
so **every gradient can itself be differentiated**.

## 📊 Results (actual runs, fixed seeds)

| Task | Architecture | Result |
|---|---|---|
| XOR | 2 → 16 → 2, tanh, Adam | **100%** accuracy, loss 0.6905 → 0.0002 (500 epochs) |
| 3-class spiral (600 pts) | 2 → 64 → 64 → 3, ReLU, Adam | **100%** accuracy, loss 1.1560 → 0.0002 (600 epochs) |
| Sine regression $ \sin x + 0.3\sin 3x $ | 1 → 64 → 64 → 1, tanh, Adam | MSE 0.950 → **0.00088** (1500 epochs) |
| MNIST (60,000 train / 10,000 test) | 784 → 128 → 10, ReLU, Adam | **97.76% held-out test accuracy** (9,776/10,000), 10 epochs |

Reproduce the first three with `python examples/train.py` (~10 s).

### MNIST in detail

A single fixed-seed run (seed 0), no augmentation and no hyperparameter search on the test set:
pixels flattened to 784 values and scaled to [0, 1] by /255, cross-entropy loss, Adam
(lr 0.001, betas 0.9/0.999, eps 1e-8, no weight decay), mini-batches of 128, 10 epochs.
The 10,000-image test set was evaluated once, after training. The model has 101,770 parameters.

| Model | Architecture | Train accuracy | Held-out test accuracy |
|---|---|---|---|
| **TensorForge** (this repo) | 784 → 128 → 10, ReLU, Adam | 99.29% | **97.76%** (9,776/10,000), test loss 0.0751 |
| scikit-learn `MLPClassifier` baseline | 784 → 128 → 10, ReLU, Adam | 99.35% | 97.71% (9,771/10,000) |

The baseline uses the same hidden size, batch size, epochs, seed, and Adam hyperparameters
(`alpha=0`, i.e. no L2). PyTorch was not importable in the environment used for this run, so
scikit-learn (1.5.2) is the reference implementation; weight initialization and shuffle order
differ between the two, and the 0.05-point gap is 5 test images in a single-seed run — read it
as "same ballpark as a mature library", not as TensorForge beating scikit-learn. Training took
63.6 s (TensorForge) vs 42.6 s (scikit-learn) on that machine (Python 3.12.3, NumPy 1.26.4);
runtimes will vary by hardware.

```bash
pip install scikit-learn          # baseline only; omit and pass --skip-baseline for TensorForge alone
python examples/mnist_experiment.py
```

The first run downloads the original MNIST IDX files from the torchvision S3 mirror into
`examples/data/mnist/` (git-ignored, magic numbers/shapes verified, SHA-256 recorded) and
writes the full record — per-epoch loss, both models, environment versions — to
`examples/mnist_results.json`.

### A tiny Transformer language model (new in 2.0)

The same engine now trains a GPT-style character LM end to end — embeddings, causal multi-head
attention, pre-norm Transformer blocks, GELU MLPs — on a bundled public-domain Shakespeare
excerpt (`examples/data/shakespeare_excerpt.txt`, 7,503 chars, vocab 57). One fixed-seed run
(seed 0): 111,545 parameters (d_model 64, 4 heads, 2 layers), context 64, batch 32, AdamW
(lr 3e-3, warmup + cosine schedule, label smoothing 0.05, grad-norm clip 1.0), 400 steps:

| Step | Train loss | Val loss | Val perplexity |
|---|---|---|---|
| 1 | 4.510 | 3.629 | 37.68 |
| 100 | 2.474 | 2.415 | 11.19 |
| 200 | 2.265 | 2.351 | **10.50** |
| 300 | 1.947 | 2.421 | 11.25 |
| 400 | 1.779 | 2.483 | 11.98 |

Uniform-guessing perplexity is the vocab size, **57** — so the model ends ~5× better than
chance, with best validation perplexity **10.50** at step 200 and mild overfitting after that
(train loss keeps falling, validation loss creeps up; the corpus is only 7.5 KB). The sample it
generates is spelling-ish gibberish with Shakespeare-flavoured fragments, which is the honest
expected outcome at this scale. Full record: `examples/transformer_results.json`; reproduce with
`python examples/train_transformer.py` (~10 min on a shared CPU; the script collects the
computation graph explicitly each step — see the comment in the training loop for why).

### INT8 quantization, gradient checkpointing, mixed precision

Three production training/inference techniques, each implemented against this engine and
pinned by tests with measured numbers:

- **INT8 post-training quantization** (`quantization.py`) — per-output-channel symmetric
  weight scales (`max|W| / 127`), dynamic per-row activation quantization, int32-accumulated
  integer matmul, float bias; `replace_linears()` converts a whole module tree in place.
  Measured cost on a fixed MNIST smoke protocol (8,000 train / 3 epochs / 2,000 held-out
  test images, same seed): **float 89.25% → INT8 89.10%**, a 0.15-point cost, with weights
  stored at 1 byte per value plus one scale per output channel. (The full 10-epoch protocol
  above reaches 97.76% in float; the smoke protocol exists so the quantization test runs in
  seconds.)
- **Gradient checkpointing** (`checkpoint.py`) — the segment forward runs with the graph
  off and is recomputed inside backward. Gradients are *identical* to the non-checkpointed
  path (tests pin them to 1e-10, including parameter gradients and a train-mode dropout
  block, whose RNG state is snapshotted and replayed so the recompute redraws the same
  mask). Memory proxy, measured: a Transformer block (d_model 16, 4 heads, input
  (2, 5, 16)) retains **101 graph nodes** after a plain forward and **2** checkpointed.
- **Mixed precision, simulated** (`mixed_precision.py`) — the engine is float64, so the
  fp16 numerics are simulated exactly: a dynamic `GradScaler` (overflow judged on the
  scaled gradients against the fp16 finite maximum 65504; step skipped and scale halved
  on overflow, doubled after a clean interval) and `MasterWeights` (float64 masters
  behind fp16-rounded model weights). The stall they prevent is demonstrated, not just
  asserted: 200 updates of 1e-5 at w = 1.0 leave a pure-fp16 weight at exactly 1.0, while
  the master-weight copy reaches 0.998.

### Second-order optimization (new in 2.0)

Gradients are Tensors, so Newton is a few lines. `examples/second_order.py` races methods on
Rosenbrock from (−1.2, 1.0): plain GD (lr 0.001) is still at f ≈ 0.078 after 2,000 steps,
GD + momentum 0.9 reaches f ≈ 6e-9 in 2,000 steps, and damped Newton lands on (1, 1) with
f = 0 in 25 steps. Its Hessian-vector products match finite differences of the gradient to
~1e-7, and the test suite checks the Hessian of a quadratic against the closed form `A + Aᵀ`
exactly.

## ✅ Verification

- **99/99 pytest tests pass** — numerical gradient checks for every op family (including GELU, SiLU,
  batched matmul, LayerNorm, BatchNorm, Embedding, attention and a full Transformer block).
  Extending the checks to *every* op and loss in this pass found and fixed two real bugs:
  `mean` over a tuple of axes crashed, and the Huber loss returned NaN gradients at an
  exactly-zero residual (now the correct subgradient, 0). A reproducibility fix in the same
  pass: attention dropout is now seeded from the block generator — it previously drew from
  OS entropy whenever a caller passed a generator instead of a seed, so identically seeded
  blocks diverged in train mode. Also covered: INT8 quantization round-trip bounds and its
  measured MNIST cost, checkpointing gradient-identity, the mixed-precision scaler /
  master-weight behaviour, broadcasting gradient shapes, shared-subexpression accumulation, `no_grad`, extreme-logit
  stability, optimizer step correctness (AdamW's decoupled decay and Nesterov checked to the
  digit), exact learning-rate schedule values, second-order identities (Hessian of a quadratic
  is `A + Aᵀ` exactly; HVPs match finite differences of the gradient), and convergence tests:
  MLP on XOR / spiral / sine, a Transformer overfitting a tiny batch, and a char-LM learning
  the Shakespeare excerpt.
- Browser demo verified headlessly: spiral 100%, XOR 98.1%, moons 100% accuracy after 300 epochs.

## 🚧 Limits (honest ones)

- No convolution layers; matmul handles dense/batched shapes only.
- Eager graph construction in pure Python: great for learning and small models, not a GPU framework.
  The benchmark script (`examples/benchmark.py`) measures the cost: roughly 10–20× a raw NumPy
  forward pass for a matmul + tanh forward/backward pair on this machine.
- Float64 everywhere — chosen so gradient checks are meaningful, at some speed cost.
- The Transformer is a teaching-scale model (the bundled run is ~112K parameters on 7.5 KB of
  text); it learns character statistics, not Shakespeare.

## 🗺️ Roadmap

- [x] Batched matmul + multi-head attention + Transformer block
- [x] Second-order gradients (grad-of-grad, Hessians, HVPs)
- [x] AdamW, Nesterov SGD, LR schedules (cosine, warmup, plateau)
- [x] INT8 post-training quantization, gradient checkpointing, mixed-precision utilities
- [ ] Convolution layers
- [ ] ONNX-style graph export for the browser demo

---

<div align="center">

Built by [Amlakbekalu Achule](https://github.com/amlakbekaluachule) · Columbia University
<br/>⭐ If hand-derived backprop earns it, a star helps other builders find this.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7c3aed,100:0ea5e9&height=90&section=footer" width="100%" alt=""/>

</div>
