<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0ea5e9,100:7c3aed&height=180&section=header&text=TensorForge&fontSize=64&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Reverse-mode%20autodiff%20%2B%20neural%20nets%20from%20scratch&descAlignY=58&descSize=18" width="100%" alt="TensorForge"/>

<div align="center">

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Train_in_your_browser-22d3ee?style=for-the-badge)](https://amlakbekaluachule.github.io/tensorforge/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy only](https://img.shields.io/badge/Dependencies-NumPy_only-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/Tests-18_passing-34d399?style=for-the-badge)](#-verification)
[![Star](https://img.shields.io/github/stars/amlakbekaluachule/tensorforge?style=for-the-badge&color=fbbf24)](https://github.com/amlakbekaluachule/tensorforge/stargazers)

**Every gradient in this repo is derived, implemented, and numerically verified by hand.**
No PyTorch. No TensorFlow. No JAX. Just the chain rule, a DAG, and NumPy.

</div>

---

## 🎮 Live demo

**[amlakbekaluachule.github.io/tensorforge](https://amlakbekaluachule.github.io/tensorforge/)** — train a neural
network in your browser (JavaScript port of the same MLP backprop): spiral / moons / XOR / circles datasets,
architecture + learning-rate controls, live decision boundary, loss curve, and a gradient-flow visualization
where edge thickness is |weight| and node glow is gradient magnitude.

## ⚡ Quick start

```bash
git clone https://github.com/amlakbekaluachule/tensorforge.git
cd tensorforge
pip install -r requirements.txt
python examples/train.py        # XOR + 3-class spiral + sine regression
python -m pytest -q             # 18 tests, incl. numerical gradient checks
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
├── tensor.py     # Tensor + reverse-mode engine (topological backward, no_grad)
├── nn.py         # Module / Linear / Activation / MLP, He & Xavier init
├── optim.py      # SGD + momentum, Adam with bias correction
├── losses.py     # MSE, stable log-softmax, cross-entropy
├── gradcheck.py  # numerical vs analytic gradient verification
└── data.py       # deterministic XOR / spiral / moons / sine datasets
examples/train.py # end-to-end training demos with printed metrics
docs/             # live browser demo (GitHub Pages, zero build step)
tests/            # pytest: gradchecks, broadcasting, convergence, stability
```

**Ops:** `+ − × ÷`, scalar `**`, 2-D `@` matmul, transpose, reshape, slicing (incl. repeated indices),
`sum`/`mean` reductions, `exp`/`log`/`sqrt`, `relu`/`tanh`/`sigmoid` — all broadcasting-aware.

## 📊 Results (actual runs, fixed seeds)

| Task | Architecture | Result |
|---|---|---|
| XOR | 2 → 16 → 2, tanh, Adam | **100%** accuracy, loss 0.6905 → 0.0002 (500 epochs) |
| 3-class spiral (600 pts) | 2 → 64 → 64 → 3, ReLU, Adam | **100%** accuracy, loss 1.1560 → 0.0002 (600 epochs) |
| Sine regression $ \sin x + 0.3\sin 3x $ | 1 → 64 → 64 → 1, tanh, Adam | MSE 0.950 → **0.00088** (1500 epochs) |

Reproduce with `python examples/train.py` (~10 s).

## ✅ Verification

- **18/18 pytest tests pass** — numerical gradient checks for every op family, broadcasting gradient
  shapes, shared-subexpression accumulation, `no_grad`, extreme-logit stability, optimizer step
  correctness, and MLP convergence on XOR / spiral / sine.
- Browser demo verified headlessly: spiral 100%, XOR 98.1%, moons 100% accuracy after 300 epochs.

## 🚧 Limits (honest ones)

- Matmul is 2-D only (loop for batches); no convolution/recurrence/attention layers yet.
- Eager graph construction in pure Python: great for learning and small models, not a GPU framework.
- Float64 everywhere — chosen so gradient checks are meaningful, at some speed cost.

## 🗺️ Roadmap

- [ ] Batched (3-D) matmul + attention block
- [ ] Second-order gradients (grad-of-grad)
- [ ] ONNX-style graph export for the browser demo

---

<div align="center">

Built by [Amlakbekalu Achule](https://github.com/amlakbekaluachule) · Columbia University
<br/>⭐ If hand-derived backprop earns it, a star helps other builders find this.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7c3aed,100:0ea5e9&height=90&section=footer" width="100%" alt=""/>

</div>
