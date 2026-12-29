"""A small Dataset / DataLoader data pipeline.

Until now every training script in this repo hand-rolled its own
batching: the MNIST example permuted indices with a private RNG, the
char-LM sampled random windows, and the toy demos fed full batches.
That made the *order* data was seen in an invisible, per-script
implementation detail.  This module makes it one explicit, tested
object:

* :class:`Dataset` — the map-style protocol: ``len(ds)`` samples,
  ``ds[i]`` returns sample ``i``.  Samples are NumPy arrays or tuples
  of arrays (the usual ``(features, label)`` pair).
* :class:`TensorDataset` — a dataset backed by arrays that share a
  first axis (``X, y`` being the canonical pair).
* :class:`Subset` — a dataset over a chosen list of indices of
  another dataset (train/val splits without copying data).
* :class:`TransformedDataset` — applies a callable to every sample of
  another dataset, lazily, on access.
* :class:`DataLoader` — iterates a dataset in batches.  With
  ``shuffle=True`` each *epoch* (one full pass) draws a fresh
  permutation from the loader's own generator, so consecutive epochs
  see different orders while the whole sequence of epochs is exactly
  reproducible from ``seed``.  ``drop_last=True`` discards a final
  short batch, for consumers that need uniform batch shapes.
* Transforms — plain callables on NumPy arrays: :class:`Normalize`
  (standardise to zero mean / unit variance per feature),
  :class:`OneHot` (integer labels to one-hot rows), :class:`Compose`.

Batches are collated by stacking: a dataset of ``(x, y)`` pairs yields
``(stacked_x, stacked_y)`` batches; a dataset of single arrays yields
stacked arrays.  A custom ``collate_fn`` can replace that.

Everything here is NumPy-only and float64-preserving: the loader never
casts, so what the dataset returns is what the model sees.
"""

from __future__ import annotations

import numpy as np


class Dataset:
    """Map-style dataset protocol: ``__len__`` + ``__getitem__``.

    Subclass or duck-type it — :class:`DataLoader` only relies on the
    two methods.  ``__getitem__`` must accept any index in
    ``range(len(self))`` and return one sample (an array, or a tuple
    of arrays).
    """

    def __len__(self) -> int:  # pragma: no cover - protocol stub
        raise NotImplementedError

    def __getitem__(self, index: int):  # pragma: no cover - protocol stub
        raise NotImplementedError


class TensorDataset(Dataset):
    """A dataset whose samples are rows of one or more arrays.

    ``TensorDataset(X, y)[i]`` returns ``(X[i], y[i])``; with a single
    array it returns just ``X[i]``.  All arrays must share the same
    length along axis 0.
    """

    def __init__(self, *arrays: np.ndarray):
        if not arrays:
            raise ValueError("TensorDataset needs at least one array")
        arrays = tuple(np.asarray(a) for a in arrays)
        n = len(arrays[0])
        for a in arrays[1:]:
            if len(a) != n:
                raise ValueError(
                    f"all arrays must share the first-axis length; got {n} and {len(a)}")
        self.arrays = arrays

    def __len__(self) -> int:
        return len(self.arrays[0])

    def __getitem__(self, index: int):
        if len(self.arrays) == 1:
            return self.arrays[0][index]
        return tuple(a[index] for a in self.arrays)


class Subset(Dataset):
    """The samples of ``dataset`` at ``indices``, in that order."""

    def __init__(self, dataset: Dataset, indices):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        for i in self.indices:
            if not 0 <= i < len(dataset):
                raise IndexError(f"subset index {i} out of range for dataset of size {len(dataset)}")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]


class TransformedDataset(Dataset):
    """``dataset`` with ``transform`` applied to each sample on access.

    The transform receives exactly what the wrapped dataset returns
    (an array, or a tuple such as ``(x, y)``) and returns the sample
    to hand on.  Nothing is materialised: the wrapped data is shared.
    """

    def __init__(self, dataset: Dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return self.transform(self.dataset[index])


# ---------------------------------------------------------------------------
# Transforms (callables on NumPy arrays)
# ---------------------------------------------------------------------------

class Compose:
    """Apply transforms left to right: ``Compose([a, b])(x) == b(a(x))``."""

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


class Normalize:
    """Standardise features: ``(x - mean) / std``, elementwise/broadcast.

    ``mean``/``std`` are whatever the caller computed on the training
    split (scalars, or per-feature arrays).  A zero (or non-positive)
    std is rejected — silently dividing by it would poison the data.
    """

    def __init__(self, mean, std):
        std = np.asarray(std, dtype=np.float64)
        if np.any(std <= 0):
            raise ValueError("Normalize std must be positive everywhere")
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = std

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std


class OneHot:
    """Integer label(s) -> one-hot row(s) of width ``num_classes``.

    A scalar label gives a ``(num_classes,)`` vector; an array of
    labels gives a ``(len(labels), num_classes)`` matrix.  Labels
    outside ``[0, num_classes)`` raise instead of silently wrapping.
    """

    def __init__(self, num_classes: int, dtype=np.float64):
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_classes = int(num_classes)
        self.dtype = dtype

    def __call__(self, labels):
        labels = np.asarray(labels)
        if labels.size and (labels.min() < 0 or labels.max() >= self.num_classes):
            raise IndexError(
                f"label out of range [0, {self.num_classes}): "
                f"min {labels.min()}, max {labels.max()}")
        if labels.ndim == 0:
            out = np.zeros(self.num_classes, dtype=self.dtype)
            out[int(labels)] = 1.0
            return out
        out = np.zeros((len(labels), self.num_classes), dtype=self.dtype)
        out[np.arange(len(labels)), labels.astype(int)] = 1.0
        return out


def default_collate(samples):
    """Stack a list of samples into a batch.

    Tuple samples are stacked component-wise (``(x, y)`` samples give
    an ``(X_batch, y_batch)`` pair); anything else is stacked directly.
    """
    if isinstance(samples[0], tuple):
        return tuple(np.stack([s[i] for s in samples]) for i in range(len(samples[0])))
    return np.stack(samples)


class DataLoader:
    """Iterate a dataset in batches, optionally shuffled per epoch.

    Parameters mirror the usual convention:

    * ``batch_size`` — samples per batch.
    * ``shuffle`` — draw a fresh permutation at the start of every
      epoch.  Permutations come from one generator seeded with
      ``seed`` and advanced epoch by epoch, so two loaders built with
      the same seed walk through *identical* sequences of epochs,
      while consecutive epochs of one loader differ.
    * ``drop_last`` — if the dataset size is not a multiple of
      ``batch_size``, drop the final short batch instead of yielding
      it.  ``len(loader)`` counts only the batches actually yielded.
    * ``collate_fn`` — turns a list of samples into a batch; defaults
      to :func:`default_collate` (stacking).

    The loader is re-iterable: every ``iter(loader)`` is one epoch.
    ``loader.epoch`` counts how many epochs have been started.
    """

    def __init__(self, dataset: Dataset, batch_size: int = 32, shuffle: bool = False,
                 seed: int | None = None, drop_last: bool = False, collate_fn=None):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(dataset) == 0:
            raise ValueError("cannot load batches from an empty dataset")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn or default_collate
        self._rng = np.random.default_rng(seed)
        self.epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return -(-n // self.batch_size)  # ceil

    def __iter__(self):
        n = len(self.dataset)
        if self.shuffle:
            order = self._rng.permutation(n)
        else:
            order = np.arange(n)
        self.epoch += 1
        stop = n - (n % self.batch_size) if self.drop_last else n
        for start in range(0, stop, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.collate_fn([self.dataset[int(i)] for i in idx])
