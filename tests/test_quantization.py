"""INT8 post-training quantization: exact round-trip properties, an
integer-path check against the float computation, and the measured
MNIST accuracy cost.

The MNIST test trains the standard 784 -> 128 -> 10 MLP briefly
(8,000 training images, 3 epochs — a smoke protocol, not the full
10-epoch run in ``examples/mnist_experiment.py``) and evaluates float
and INT8 accuracy on the same 2,000 held-out test images.  It skips
when the IDX cache is absent, so the suite stays green on a machine
that has never downloaded MNIST.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from tensorforge import MLP, Adam, Tensor, cross_entropy_loss, no_grad
from tensorforge.quantization import (
    QuantizedLinear,
    dequantize_weights,
    int8_matmul,
    quantize_activations_per_row,
    quantize_weights_per_channel,
    replace_linears,
)
from tensorforge.nn import Linear

rng = np.random.default_rng(5)
MNIST_DIR = Path(__file__).parent.parent / "examples" / "data" / "mnist"


def test_weight_round_trip_error_is_within_half_a_step():
    W = rng.normal(size=(50, 30))
    Q, scales = quantize_weights_per_channel(W)
    assert Q.dtype == np.int8 and scales.shape == (30,)
    err = np.abs(dequantize_weights(Q, scales) - W)
    # Each element is off by at most half its channel's quantum.
    assert (err <= scales / 2 + 1e-12).all()
    assert np.abs(Q).max() <= 127


def test_zero_channel_and_zero_row_are_safe():
    W = np.zeros((4, 3)); W[:, 1] = [0.5, -1.0, 0.25, 0.0]
    Q, scales = quantize_weights_per_channel(W)
    assert scales[0] == 1.0 and scales[2] == 1.0        # guards, not NaN
    assert (dequantize_weights(Q, scales)[:, 0] == 0).all()
    Qx, sx = quantize_activations_per_row(np.zeros((2, 5)))
    assert (Qx == 0).all() and (sx == 1.0).all()


def test_int8_matmul_tracks_the_float_product():
    x = rng.normal(size=(16, 40))
    W = rng.normal(size=(40, 24)) * 0.3
    Q, scales = quantize_weights_per_channel(W)
    got = int8_matmul(x, Q, scales)
    want = x @ dequantize_weights(Q, scales)
    # The only difference from the float product with dequantized
    # weights is the per-row activation quantization.
    rel = np.abs(got - want).max() / np.abs(want).max()
    assert rel < 0.05
    batched = int8_matmul(rng.normal(size=(2, 3, 40)), Q, scales)
    assert batched.shape == (2, 3, 24)


def test_quantized_linear_is_close_to_its_float_original():
    lin = Linear(40, 24, rng=np.random.default_rng(2))
    q = QuantizedLinear.from_linear(lin)
    x = Tensor(rng.normal(size=(8, 40)))
    with no_grad():
        err = np.abs(q(x).data - lin(x).data).max()
        scale = np.abs(lin(x).data).max()
    assert err / scale < 0.05
    assert q.weight_bytes < lin.weight.data.nbytes // 4   # int8 + scales


def test_replace_linears_converts_a_whole_mlp():
    model = MLP([10, 16, 4], seed=1)
    x = Tensor(rng.normal(size=(3, 10)))
    with no_grad():
        before = model(x).data.copy()
    assert replace_linears(model) == 2
    assert all(not isinstance(m, Linear) or isinstance(m, QuantizedLinear)
               for m in model.layers)
    with no_grad():
        after = model(x).data
    assert after.shape == before.shape
    assert np.abs(after - before).max() / np.abs(before).max() < 0.1


def _read_idx_images(path: Path) -> np.ndarray:
    raw = gzip.decompress(path.read_bytes())
    assert int.from_bytes(raw[0:4], "big") == 2051     # IDX image magic
    n = int.from_bytes(raw[4:8], "big")
    rows = int.from_bytes(raw[8:12], "big")
    cols = int.from_bytes(raw[12:16], "big")
    return np.frombuffer(raw[16:], dtype=np.uint8).reshape(n, rows * cols) / 255.0


def _read_idx_labels(path: Path) -> np.ndarray:
    raw = gzip.decompress(path.read_bytes())
    n = int.from_bytes(raw[4:8], "big")
    return np.frombuffer(raw[8:], dtype=np.uint8)[:n].astype(int)


@pytest.mark.skipif(not (MNIST_DIR / "train-images-idx3-ubyte.gz").exists(),
                    reason="MNIST IDX cache not present")
def test_mnist_accuracy_cost_of_int8():
    X = _read_idx_images(MNIST_DIR / "train-images-idx3-ubyte.gz")[:8000]
    y = _read_idx_labels(MNIST_DIR / "train-labels-idx1-ubyte.gz")[:8000]
    Xt = _read_idx_images(MNIST_DIR / "t10k-images-idx3-ubyte.gz")[:2000]
    yt = _read_idx_labels(MNIST_DIR / "t10k-labels-idx1-ubyte.gz")[:2000]

    model = MLP([784, 128, 10], seed=0)
    opt = Adam(model.parameters(), lr=1e-3)
    train_rng = np.random.default_rng(0)
    for _ in range(3):
        order = train_rng.permutation(len(X))
        for i in range(0, len(order), 128):
            idx = order[i:i + 128]
            opt.zero_grad()
            loss = cross_entropy_loss(model(Tensor(X[idx])), y[idx])
            loss.backward()
            opt.step()

    def accuracy(m) -> float:
        with no_grad():
            pred = np.argmax(m(Tensor(Xt)).data, axis=1)
        return float((pred == yt).mean())

    float_acc = accuracy(model)
    assert replace_linears(model) == 2
    int8_acc = accuracy(model)
    # Measured on this protocol: float 89.25%, INT8 89.10% — the
    # conversion costs 0.15 points.  The assertions pin the regime
    # (a working classifier; a sub-point quantization cost), not the
    # exact decimals.
    assert float_acc > 0.88
    assert float_acc - int8_acc < 0.01
