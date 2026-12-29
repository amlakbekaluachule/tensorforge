"""Train a TensorForge MLP on MNIST and compare it with a scikit-learn MLP.

Run (from the repository root):

    python examples/mnist_experiment.py

The first run downloads the four original MNIST IDX files (gzip) from the
torchvision mirror on S3 into ``examples/data/mnist/`` (git-ignored) and
verifies their magic numbers and shapes. Later runs reuse the cache.
Pass ``--data-dir`` to use a different cache location.

Protocol (fixed by default, so the README numbers are reproducible):
  * Data: MNIST, 60,000 train / 10,000 held-out test images, 28x28.
    Pixels are flattened to 784 values and scaled to [0, 1] by /255.
    No augmentation, no standardization, no validation split.
  * Model: TensorForge MLP 784 -> 128 -> 10, ReLU hidden layer,
    cross-entropy loss, Adam (lr 0.001, betas 0.9/0.999, eps 1e-8,
    no weight decay), mini-batches of 128 served by the TensorForge
    DataLoader (seeded per-epoch shuffling), 10 epochs, seed 0.
  * The test set is evaluated once, after training finishes.
  * Baseline: scikit-learn ``MLPClassifier`` with the same hidden sizes
    (128,), ReLU, Adam with the same learning rate / betas / eps,
    batch size 128, 10 epochs (``max_iter``), no L2 penalty
    (``alpha=0``), ``random_state=0``. It is *not* an identical twin:
    weight initialization (Glorot-uniform vs TensorForge He/Xavier) and
    the shuffling sequence differ, so treat it as a same-size reference
    implementation, not a controlled ablation. PyTorch was not importable
    in the environment used for the reported run, which is why the
    baseline is scikit-learn; this is recorded in the results JSON.

Requires NumPy (TensorForge itself) and, for the baseline only,
scikit-learn (``pip install scikit-learn``). Use ``--skip-baseline`` to
run TensorForge alone. Results are written to
``examples/mnist_results.json`` by default.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorforge import MLP, Adam, Tensor, cross_entropy_loss, no_grad  # noqa: E402
from tensorforge.dataloader import DataLoader, TensorDataset  # noqa: E402

# Torchvision's mirror of the original MNIST IDX files.
MNIST_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049


def download_mnist(data_dir: Path) -> dict[str, dict]:
    """Download (or reuse) the IDX files; return per-file provenance."""
    data_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for key, filename in MNIST_FILES.items():
        path = data_dir / filename
        if not path.exists():
            url = MNIST_BASE_URL + filename
            print(f"Downloading {url} -> {path}")
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as response:
                tmp.write_bytes(response.read())
            tmp.replace(path)
        blob = path.read_bytes()
        provenance[key] = {
            "file": filename,
            "url": MNIST_BASE_URL + filename,
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
    return provenance


def read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        header = np.frombuffer(fh.read(16), dtype=">u4")
        magic, count, rows, cols = (int(v) for v in header)
        if magic != IMAGE_MAGIC:
            raise ValueError(f"{path}: bad image magic {magic}, expected {IMAGE_MAGIC}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if data.size != count * rows * cols:
        raise ValueError(f"{path}: expected {count * rows * cols} pixels, got {data.size}")
    return data.reshape(count, rows, cols)


def read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        header = np.frombuffer(fh.read(8), dtype=">u4")
        magic, count = (int(v) for v in header)
        if magic != LABEL_MAGIC:
            raise ValueError(f"{path}: bad label magic {magic}, expected {LABEL_MAGIC}")
        data = np.frombuffer(fh.read(), dtype=np.uint8)
    if data.size != count:
        raise ValueError(f"{path}: expected {count} labels, got {data.size}")
    return data.astype(np.int64)


def load_mnist(data_dir: Path):
    provenance = download_mnist(data_dir)
    x_train = read_idx_images(data_dir / MNIST_FILES["train_images"])
    y_train = read_idx_labels(data_dir / MNIST_FILES["train_labels"])
    x_test = read_idx_images(data_dir / MNIST_FILES["test_images"])
    y_test = read_idx_labels(data_dir / MNIST_FILES["test_labels"])
    if x_train.shape != (60000, 28, 28) or y_train.shape != (60000,):
        raise ValueError(f"unexpected train shapes {x_train.shape} / {y_train.shape}")
    if x_test.shape != (10000, 28, 28) or y_test.shape != (10000,):
        raise ValueError(f"unexpected test shapes {x_test.shape} / {y_test.shape}")
    # Flatten and scale pixels to [0, 1]. Float64 matches TensorForge.
    x_train = x_train.reshape(len(x_train), -1).astype(np.float64) / 255.0
    x_test = x_test.reshape(len(x_test), -1).astype(np.float64) / 255.0
    return x_train, y_train, x_test, y_test, provenance


def evaluate(model: MLP, X: np.ndarray, y: np.ndarray, batch_size: int = 1000):
    """Mean cross-entropy and accuracy, computed in batches under no_grad."""
    total_loss, correct = 0.0, 0
    with no_grad():
        for start in range(0, len(X), batch_size):
            xb, yb = X[start:start + batch_size], y[start:start + batch_size]
            logits = model(Tensor(xb))
            total_loss += cross_entropy_loss(logits, yb).item() * len(xb)
            correct += int(np.sum(logits.data.argmax(axis=1) == yb))
    return total_loss / len(X), correct / len(X)


def train_tensorforge(X, y, X_test, y_test, hidden, epochs, batch_size, lr, seed):
    layer_sizes = [X.shape[1], *hidden, 10]
    model = MLP(layer_sizes, activation="relu", seed=seed)
    n_params = int(sum(p.data.size for p in model.parameters()))
    opt = Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8,
               weight_decay=0.0)
    # Mini-batching and per-epoch shuffling go through the DataLoader:
    # one generator seeded with `seed`, advanced epoch by epoch, so the
    # batch order of the whole run is reproducible from the seed alone.
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size,
                        shuffle=True, seed=seed)
    history = []
    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_loss, seen = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = cross_entropy_loss(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
            seen += len(xb)
        history.append({
            "epoch": epoch,
            "train_batch_loss": epoch_loss / seen,
            "elapsed_seconds": time.perf_counter() - start_time,
        })
        print(f"  epoch {epoch:2d}/{epochs}  batch loss {epoch_loss / seen:.4f}",
              flush=True)
    train_seconds = time.perf_counter() - start_time
    final_train_loss, final_train_acc = evaluate(model, X, y)
    # Held-out test set: evaluated once, after training.
    test_loss, test_acc = evaluate(model, X_test, y_test)
    return {
        "framework": "TensorForge (this repo, NumPy float64)",
        "architecture": layer_sizes,
        "activation": "relu",
        "parameters": n_params,
        "optimizer": "Adam(lr=%g, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)" % lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "history": history,
        "final_train_loss": final_train_loss,
        "final_train_accuracy": final_train_acc,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_correct": int(round(test_acc * len(y_test))),
        "test_total": int(len(y_test)),
        "train_seconds": train_seconds,
    }


def train_sklearn_baseline(X, y, X_test, y_test, hidden, epochs, batch_size, lr, seed):
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden),
        activation="relu",
        solver="adam",
        alpha=0.0,                       # no L2, matching TensorForge run
        batch_size=batch_size,
        learning_rate_init=lr,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8,
        max_iter=epochs,                 # one sklearn iteration = one epoch
        shuffle=True,
        random_state=seed,
        tol=1e-8,                        # do not stop early on loss plateau
        early_stopping=False,
    )
    start_time = time.perf_counter()
    clf.fit(X, y)
    train_seconds = time.perf_counter() - start_time
    n_params = int(sum(w.size for w in clf.coefs_)
                   + sum(b.size for b in clf.intercepts_))
    return {
        "framework": "scikit-learn MLPClassifier",
        "architecture": [X.shape[1], *hidden, 10],
        "activation": "relu",
        "parameters": n_params,
        "optimizer": "Adam(lr=%g, betas=(0.9, 0.999), eps=1e-8, alpha=0)" % lr,
        "epochs_requested": epochs,
        "epochs_run": int(clf.n_iter_),
        "batch_size": batch_size,
        "seed": seed,
        "final_train_loss": float(clf.loss_),
        "final_train_accuracy": float(clf.score(X, y)),
        "test_accuracy": float(clf.score(X_test, y_test)),
        "test_correct": int(np.sum(clf.predict(X_test) == y_test)),
        "test_total": int(len(y_test)),
        "train_seconds": train_seconds,
        "note": ("Same hidden sizes and Adam hyperparameters, but weight "
                 "initialization and shuffle order differ from TensorForge."),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "mnist")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "mnist_results.json")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="run TensorForge only (no scikit-learn needed)")
    args = parser.parse_args()

    X, y, X_test, y_test, provenance = load_mnist(args.data_dir)
    print(f"MNIST: train {X.shape}, test {X_test.shape}, "
          f"pixels scaled to [0, 1]")
    print(f"TensorForge MLP {[X.shape[1], *args.hidden, 10]}, ReLU, Adam "
          f"lr={args.lr}, batch={args.batch_size}, epochs={args.epochs}, "
          f"seed={args.seed}")
    tf_result = train_tensorforge(X, y, X_test, y_test, args.hidden,
                                  args.epochs, args.batch_size, args.lr,
                                  args.seed)
    print(f"TensorForge held-out test accuracy: "
          f"{tf_result['test_accuracy']:.4f} "
          f"({tf_result['test_correct']}/{tf_result['test_total']}), "
          f"test loss {tf_result['test_loss']:.4f}, "
          f"trained in {tf_result['train_seconds']:.1f}s")

    baseline = None
    if args.skip_baseline:
        print("Baseline skipped (--skip-baseline).")
    elif importlib.util.find_spec("sklearn") is None:
        print("scikit-learn not installed; skipping baseline. "
              "Install it with: pip install scikit-learn")
    else:
        print("scikit-learn MLPClassifier baseline (same hidden sizes)...")
        baseline = train_sklearn_baseline(X, y, X_test, y_test, args.hidden,
                                          args.epochs, args.batch_size,
                                          args.lr, args.seed)
        print(f"scikit-learn held-out test accuracy: "
              f"{baseline['test_accuracy']:.4f} "
              f"({baseline['test_correct']}/{baseline['test_total']}), "
              f"epochs run {baseline['epochs_run']}, "
              f"trained in {baseline['train_seconds']:.1f}s")

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    if baseline is not None:
        import sklearn
        versions["scikit-learn"] = sklearn.__version__
    results = {
        "dataset": {
            "name": "MNIST (original IDX files, torchvision S3 mirror)",
            "train_size": int(len(X)),
            "test_size": int(len(X_test)),
            "image_shape": [28, 28],
            "preprocessing": "flatten to 784, pixels / 255.0, no augmentation",
            "files": provenance,
        },
        "protocol": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "hidden_layers": args.hidden,
            "test_evaluation": "once, after training (held out)",
            "torch_importable_in_reported_env":
                importlib.util.find_spec("torch") is not None,
        },
        "tensorforge": tf_result,
        "baseline": baseline,
        "environment": versions,
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
