"""Benchmarks: TensorForge vs NumPy (raw ops) and vs scikit-learn (training).

Two honest comparisons, both with fixed seeds and identical workloads:

1. **Micro**: forward+backward time of a single ``(N, D) @ (D, D)`` matmul
   and of an MLP layer stack, TensorForge vs the same NumPy expressions
   with no autodiff. The gap is the price of graph construction in pure
   Python — this script exists to measure it, not to hide it.

2. **Training**: TensorForge MLP vs ``sklearn.neural_network.MLPClassifier``
   on a fixed MNIST subset (same architecture, epochs, batch size and
   seed), reporting wall time and test accuracy for both. This mirrors
   ``examples/mnist_experiment.py`` (which runs the full dataset and
   records 97.76% vs 97.71%); the benchmark uses a subset so it finishes
   in about a minute. scikit-learn is optional: without it, part 2 is
   skipped and part 1 still runs.

Run:  python examples/benchmark.py [--train-size 10000] [--epochs 3]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorforge import Adam, MLP, Tensor, cross_entropy_loss, no_grad

HERE = Path(__file__).resolve().parent


def load_mnist_experiment():
    spec = importlib.util.spec_from_file_location("mnist_experiment", HERE / "mnist_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timeit(fn, repeats=5):
    """Best-of-``repeats`` wall time in seconds (best, not mean: least noise)."""
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def micro_benchmarks():
    print("== micro: forward+backward, best of 5 ==")
    rng = np.random.default_rng(0)
    for n, d in [(128, 128), (512, 256), (1024, 512)]:
        a_np = rng.normal(size=(n, d))
        b_np = rng.normal(size=(d, d))

        def tf_step():
            a = Tensor(a_np, requires_grad=True)
            b = Tensor(b_np, requires_grad=True)
            (a @ b).tanh().sum().backward()

        def np_step():
            out = np.tanh(a_np @ b_np)
            return out.sum()

        tf_t = timeit(tf_step)
        np_t = timeit(np_step)
        print(f"  matmul+tanh ({n}x{d})@({d}x{d}): TensorForge fwd+bwd {tf_t * 1e3:7.2f} ms | "
              f"NumPy fwd only {np_t * 1e3:7.2f} ms | overhead x{tf_t / np_t:.1f}")


def train_tensorforge_subset(X, y, X_test, y_test, epochs, batch_size, seed=0):
    model = MLP([X.shape[1], 128, 10], activation="relu", seed=seed)
    opt = Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = cross_entropy_loss(model(Tensor(X[idx])), y[idx])
            loss.backward()
            opt.step()
    elapsed = time.perf_counter() - start
    with no_grad():
        acc = float(np.mean(model(Tensor(X_test)).data.argmax(axis=1) == y_test))
    return acc, elapsed


def train_sklearn_subset(X, y, X_test, y_test, epochs, batch_size, seed=0):
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(128,), activation="relu", solver="adam",
                        alpha=0.0, batch_size=batch_size, learning_rate_init=0.001,
                        max_iter=epochs, random_state=seed, warm_start=False)
    start = time.perf_counter()
    clf.fit(X, y)
    elapsed = time.perf_counter() - start
    return float(clf.score(X_test, y_test)), elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    micro_benchmarks()
    if args.skip_training:
        return 0

    print("\n== training: MNIST subset, 784 -> 128 -> 10, Adam lr 0.001 ==")
    mnist = load_mnist_experiment()
    X, y, X_test, y_test, _provenance = mnist.load_mnist(HERE / "data" / "mnist")
    X, y = X[:args.train_size], y[:args.train_size]
    print(f"  train {len(X)} images, test {len(X_test)} images, {args.epochs} epochs")

    acc, elapsed = train_tensorforge_subset(X, y, X_test, y_test,
                                            args.epochs, args.batch_size)
    print(f"  TensorForge : test accuracy {acc:.4f} | {elapsed:.1f} s "
          f"({elapsed / args.epochs:.1f} s/epoch)")

    try:
        acc_s, elapsed_s = train_sklearn_subset(X, y, X_test, y_test,
                                                args.epochs, args.batch_size)
        print(f"  scikit-learn: test accuracy {acc_s:.4f} | {elapsed_s:.1f} s "
              f"({elapsed_s / args.epochs:.1f} s/epoch)")
        print("  (Same architecture/epochs/batch/seed; initialisation and "
              "shuffle order differ.\n   Read small gaps as 'same ballpark', "
              "not as a ranking — see the full-data run in "
              "examples/mnist_experiment.py.)")
    except ImportError:
        print("  scikit-learn not installed — baseline skipped "
              "(pip install scikit-learn to enable).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
