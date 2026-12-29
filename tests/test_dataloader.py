"""Dataset / DataLoader: batching, shuffling semantics, transforms, training."""

import numpy as np
import pytest

from tensorforge import (
    MLP,
    Adam,
    Tensor,
    cross_entropy_loss,
    no_grad,
)
from tensorforge.data import moons_data
from tensorforge.dataloader import (
    Compose,
    DataLoader,
    Normalize,
    OneHot,
    Subset,
    TensorDataset,
    TransformedDataset,
)


def index_dataset(n=100):
    """Samples that are their own index, so batch order is observable."""
    return TensorDataset(np.arange(n, dtype=np.float64))


def epoch_orders(loader, epochs=3):
    return [np.concatenate([b for b in loader]).astype(int) for _ in range(epochs)]


# -- TensorDataset / Subset ----------------------------------------------------

def test_tensor_dataset_pairs_and_length():
    X = np.arange(12, dtype=np.float64).reshape(6, 2)
    y = np.array([0, 1, 0, 1, 0, 1])
    ds = TensorDataset(X, y)
    assert len(ds) == 6
    x3, y3 = ds[3]
    assert np.array_equal(x3, X[3]) and y3 == 1
    single = TensorDataset(X)
    assert np.array_equal(single[2], X[2])


def test_tensor_dataset_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        TensorDataset(np.zeros((5, 2)), np.zeros(4))


def test_subset_selects_and_validates():
    ds = index_dataset(10)
    sub = Subset(ds, [7, 2, 2, 9])
    assert len(sub) == 4
    assert [sub[i] for i in range(4)] == [7.0, 2.0, 2.0, 9.0]
    with pytest.raises(IndexError):
        Subset(ds, [10])


# -- Batching ------------------------------------------------------------------

def test_batch_shapes_and_short_final_batch():
    ds = TensorDataset(np.zeros((100, 4)), np.zeros(100, dtype=int))
    loader = DataLoader(ds, batch_size=32)
    batches = list(loader)
    assert [xb.shape for xb, _ in batches] == [(32, 4), (32, 4), (32, 4), (4, 4)]
    assert [yb.shape for _, yb in batches] == [(32,), (32,), (32,), (4,)]
    assert len(loader) == 4


def test_drop_last_discards_short_batch():
    ds = TensorDataset(np.zeros((100, 4)), np.zeros(100, dtype=int))
    loader = DataLoader(ds, batch_size=32, drop_last=True)
    batches = list(loader)
    assert len(batches) == 3 and len(loader) == 3
    assert all(xb.shape == (32, 4) for xb, _ in batches)


def test_unshuffled_order_is_sequential():
    loader = DataLoader(index_dataset(10), batch_size=4)
    seen = np.concatenate([b for b in loader])
    assert np.array_equal(seen, np.arange(10, dtype=np.float64))


def test_loader_rejects_bad_args():
    with pytest.raises(ValueError):
        DataLoader(index_dataset(5), batch_size=0)
    with pytest.raises(ValueError):
        DataLoader(TensorDataset(np.zeros((0, 2))), batch_size=2)


# -- Shuffling semantics --------------------------------------------------------

def test_shuffle_covers_every_sample_once_per_epoch():
    loader = DataLoader(index_dataset(97), batch_size=16, shuffle=True, seed=3)
    for order in epoch_orders(loader, epochs=3):
        assert sorted(order.tolist()) == list(range(97))


def test_same_seed_loaders_reproduce_identical_epoch_sequences():
    a = DataLoader(index_dataset(50), batch_size=8, shuffle=True, seed=42)
    b = DataLoader(index_dataset(50), batch_size=8, shuffle=True, seed=42)
    for oa, ob in zip(epoch_orders(a), epoch_orders(b)):
        assert np.array_equal(oa, ob)


def test_consecutive_epochs_reshuffle_differently():
    loader = DataLoader(index_dataset(200), batch_size=32, shuffle=True, seed=0)
    first, second = epoch_orders(loader, epochs=2)
    assert not np.array_equal(first, second)


def test_different_seeds_give_different_orders():
    a = DataLoader(index_dataset(200), batch_size=32, shuffle=True, seed=1)
    b = DataLoader(index_dataset(200), batch_size=32, shuffle=True, seed=2)
    assert not np.array_equal(epoch_orders(a, 1)[0], epoch_orders(b, 1)[0])


def test_epoch_counter_advances():
    loader = DataLoader(index_dataset(8), batch_size=4)
    assert loader.epoch == 0
    list(loader)
    list(loader)
    assert loader.epoch == 2


# -- Transforms -----------------------------------------------------------------

def test_normalize_math_and_validation():
    t = Normalize(mean=2.0, std=0.5)
    assert np.allclose(t(np.array([2.0, 3.0, 1.0])), [0.0, 2.0, -2.0])
    per_feature = Normalize(mean=[1.0, 2.0], std=[1.0, 4.0])
    assert np.allclose(per_feature(np.array([[3.0, 10.0]])), [[2.0, 2.0]])
    with pytest.raises(ValueError):
        Normalize(mean=0.0, std=0.0)


def test_one_hot_scalar_and_batch():
    oh = OneHot(4)
    assert np.array_equal(oh(2), [0.0, 0.0, 1.0, 0.0])
    batch = oh(np.array([0, 3, 1]))
    assert batch.shape == (3, 4)
    assert np.array_equal(batch.sum(axis=1), np.ones(3))
    assert np.array_equal(batch.argmax(axis=1), [0, 3, 1])
    with pytest.raises(IndexError):
        oh(4)


def test_compose_and_transformed_dataset():
    ds = TensorDataset(np.array([[1.0], [3.0]]), np.array([0, 1]))
    both = TransformedDataset(ds, lambda s: (Compose([Normalize(2.0, 1.0)])(s[0]), s[1]))
    x0, y0 = both[0]
    assert np.allclose(x0, [-1.0]) and y0 == 0
    assert len(both) == 2


# -- Training through the loader -------------------------------------------------

def test_training_through_loader_learns_moons():
    X, y = moons_data(n=240, seed=0)
    ds = TensorDataset(X, y)
    loader = DataLoader(ds, batch_size=32, shuffle=True, seed=0)
    model = MLP([2, 32, 2], activation="relu", seed=0)
    opt = Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(25):
        epoch_loss, seen = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = cross_entropy_loss(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(xb)
            seen += len(xb)
        losses.append(epoch_loss / seen)
    assert losses[-1] < 0.35 * losses[0]
    with no_grad():
        acc = float(np.mean(model(Tensor(X)).data.argmax(axis=1) == y))
    assert acc > 0.9


def test_training_through_loader_on_sequence_windows():
    """The char-LM pattern: (input window, shifted target) pairs via a Dataset."""

    class WindowDataset(TensorDataset):
        pass

    rng = np.random.default_rng(0)
    data = rng.integers(0, 8, size=512)
    seq_len = 16
    starts = np.arange(len(data) - seq_len - 1)
    xs = np.stack([data[s:s + seq_len] for s in starts])
    ys = np.stack([data[s + 1:s + seq_len + 1] for s in starts])
    loader = DataLoader(WindowDataset(xs, ys), batch_size=32, shuffle=True, seed=1)
    xb, yb = next(iter(loader))
    assert xb.shape == (32, seq_len) and yb.shape == (32, seq_len)
    # targets are the inputs shifted by one token, by construction
    assert np.array_equal(yb[:, :-1], xb[:, 1:])
