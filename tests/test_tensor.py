import numpy as np
import pytest

from tensorforge import Tensor, gradcheck, no_grad

rng = np.random.default_rng(42)


def check(fn, *shapes):
    inputs = [rng.normal(size=s) for s in shapes]
    ok, err = gradcheck(fn, inputs)
    assert ok, f"max relative gradient error {err:.2e}"


def test_add_sub_mul_div():
    check(lambda a, b: ((a + b) * (a - b)).sum(), (3, 4), (3, 4))
    check(lambda a, b: (a / (b * b + 2.0)).sum(), (3, 4), (3, 4))
    check(lambda a: (2.0 / (a * a + 1.0) - a).sum(), (4,))


def test_broadcasting_gradients():
    check(lambda a, b: ((a + b) * b).sum(), (3, 1), (3, 4))       # column broadcast
    check(lambda a, b: (a * b + a).sum(), (1, 5), (4, 5))         # column broadcast
    check(lambda a, b: ((a - b) ** 2).mean(), (3, 1, 4), (4,))    # leading axes


def test_matmul_and_transpose():
    check(lambda a, b: (a @ b).tanh().sum(), (3, 4), (4, 2))
    check(lambda a: (a.T @ a).sum(), (4, 3))
    check(lambda a, b: ((a @ b).T * a.T).sum(), (2, 3), (3, 3))


def test_unary_ops():
    check(lambda a: a.exp().sum(), (3, 3))
    check(lambda a: (a * a + 1.0).log().sum(), (3, 3))
    check(lambda a: (a * a + 0.5).sqrt().sum(), (3, 3))
    check(lambda a: a.tanh().sum() + a.sigmoid().sum(), (3, 3))
    check(lambda a: a.relu().sum(), (5, 5))
    check(lambda a: (a ** 3).sum(), (4,))


def test_reductions_and_reshape():
    check(lambda a: a.sum(axis=1).tanh().sum(), (3, 4))
    check(lambda a: a.mean(axis=0).sum() + a.mean(), (3, 4))
    check(lambda a: a.reshape(2, 6).tanh().sum(), (3, 4))
    check(lambda a: a.reshape(-1).sum(), (3, 4))


def test_slicing():
    check(lambda a: a[1:, :2].tanh().sum() + a[0].sum(), (3, 4))
    check(lambda a: a[[0, 0, 2]].sum(), (3, 2))  # repeated indices accumulate


def test_gradient_accumulation_shared_subexpression():
    x = Tensor([2.0], requires_grad=True)
    y = x * x
    z = y + y  # dz/dx = 2 * 2x = 8
    z.backward()
    assert x.grad[0] == pytest.approx(8.0)


def test_no_grad():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = x * 3
    assert not y.requires_grad
    with pytest.raises(RuntimeError):
        y.backward()


def test_backward_seed_vector():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * x
    y.backward(grad=np.array([1.0, 0.5, 0.0]))
    assert x.grad == pytest.approx([2.0, 2.0, 0.0])


def test_sigmoid_extreme_values_stable():
    x = Tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    y = x.sigmoid().sum()
    y.backward()
    assert np.all(np.isfinite(x.grad))
    assert x.sigmoid().data == pytest.approx([0.0, 0.5, 1.0])
