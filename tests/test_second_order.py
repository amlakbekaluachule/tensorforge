"""Second-order differentiation: double backward, Hessians, HVPs, Jacobians.

Every expected value here is either a closed-form derivative or a finite
difference of a *first* derivative — never the code's own output fed back
to itself.
"""

import numpy as np
import pytest

from tensorforge import MLP, Tensor, cross_entropy_loss
from tensorforge.autograd import grad, hessian, hvp, jacobian


def test_double_backward_polynomial():
    # f(x) = sum(x^3): f' = 3x^2, f'' = 6x (diagonal Hessian).
    x = Tensor([1.0, -2.0, 0.5], requires_grad=True)
    g = grad((x ** 3).sum(), [x], create_graph=True)[0]
    assert g.data == pytest.approx([3.0, 12.0, 0.75])
    g2 = grad(g.sum(), [x])[0]
    assert g2.data == pytest.approx([6.0, -12.0, 3.0])


def test_backward_create_graph_populates_grad_tensor():
    x = Tensor([2.0], requires_grad=True)
    (x * x * x).sum().backward(create_graph=True)
    assert x.grad == pytest.approx([12.0])          # 3x^2 at x=2
    assert x.grad_tensor is not None
    second = grad(x.grad_tensor.sum(), [x])[0]
    assert second.data == pytest.approx([12.0])     # 6x at x=2


def test_hessian_of_quadratic_is_exact():
    # f(x) = x^T A x  ->  H = A + A^T, independent of x.
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 4))
    x = Tensor(rng.normal(size=4), requires_grad=True)

    def f(v):
        return (v * (Tensor(A) @ v.reshape(4, 1)).reshape(4)).sum()

    H = hessian(f, x)
    assert H.data == pytest.approx(A + A.T, abs=1e-10)


def test_hessian_symmetric_for_smooth_function():
    rng = np.random.default_rng(4)
    x0 = rng.normal(size=5)
    x = Tensor(x0, requires_grad=True)

    def f(v):
        return (v * v).sum() * 0.5 + (v ** 3).sum() * 0.25 + v.exp().sum()

    H = hessian(f, x).data
    assert H == pytest.approx(H.T, abs=1e-10)
    # Closed form diagonal: 1 + 1.5 x + exp(x); off-diagonal zero here.
    expected = np.diag(1.0 + 1.5 * x0 + np.exp(x0))
    assert H == pytest.approx(expected, abs=1e-8)


def test_hessian_matches_finite_differences_of_gradient():
    rng = np.random.default_rng(5)
    x0 = rng.normal(size=3)

    def f(v):
        return ((v * Tensor([1.0, -2.0, 0.5])).tanh() * v).sum() \
            + ((v ** 2) * 0.3).exp().sum() * 0.1

    x = Tensor(x0, requires_grad=True)
    H = hessian(f, x).data
    eps = 1e-6
    numeric = np.zeros((3, 3))
    for j in range(3):
        xp = Tensor(x0.copy(), requires_grad=True); xp.data[j] += eps
        xm = Tensor(x0.copy(), requires_grad=True); xm.data[j] -= eps
        gp = grad(f(xp), [xp])[0].data
        gm = grad(f(xm), [xm])[0].data
        numeric[:, j] = (gp - gm) / (2 * eps)
    assert H == pytest.approx(numeric, abs=1e-5)


def test_hvp_matches_hessian_times_vector():
    rng = np.random.default_rng(6)
    x = Tensor(rng.normal(size=6), requires_grad=True)
    v = rng.normal(size=6)

    # f(t) = sum_i t_i^3 + (sum t)^2 — couples every pair of coordinates.
    def g(t):
        return (t ** 3).sum() + t.sum() ** 2

    Hv = hvp(g, x, v).data
    H = hessian(g, x).data
    assert Hv == pytest.approx(H @ v, abs=1e-9)
    # Closed form: diag(6x) + 2 * ones.
    expected = 6.0 * x.data * v + 2.0 * v.sum()
    assert Hv == pytest.approx(expected, abs=1e-9)


def test_hvp_matches_finite_difference_of_gradient():
    rng = np.random.default_rng(7)
    x0 = rng.normal(size=4)
    v = rng.normal(size=4)

    def f2(t):
        return t.tanh().sum() + (t * t).sum()

    x = Tensor(x0, requires_grad=True)
    product = hvp(f2, x, v).data
    eps = 1e-6
    # Gradient at perturbed points, with fresh tensors for each evaluation.
    xp = Tensor(x0 + eps * v, requires_grad=True)
    xm = Tensor(x0 - eps * v, requires_grad=True)
    numeric = (grad(f2(xp), [xp])[0].data - grad(f2(xm), [xm])[0].data) / (2 * eps)
    assert product == pytest.approx(numeric, abs=1e-5)


def test_jacobian_of_softmax():
    from tensorforge import softmax

    x0 = np.array([0.3, -0.7, 1.2])
    x = Tensor(x0, requires_grad=True)
    J = jacobian(lambda v: softmax(v.reshape(1, 3)).reshape(3), x).data
    p = softmax(Tensor(x0.reshape(1, 3))).data.reshape(-1)
    expected = np.diag(p) - np.outer(p, p)   # the textbook softmax Jacobian
    assert J == pytest.approx(expected, abs=1e-10)
    assert J.sum(axis=1) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)


def test_second_derivative_through_mlp_loss():
    # The gradient of an MLP's loss is differentiable w.r.t. its inputs:
    # d/dx ||grad_x loss||^2 must match finite differences of that scalar.
    rng = np.random.default_rng(8)
    model = MLP([3, 6, 2], activation="tanh", seed=1)
    X0 = rng.normal(size=(4, 3))
    y = np.array([0, 1, 1, 0])

    def grad_norm_sq(Xv):
        Xt = Tensor(Xv, requires_grad=True)
        loss = cross_entropy_loss(model(Xt), y)
        g = grad(loss, [Xt], create_graph=True)[0]
        return (g * g).sum()

    assert np.isfinite(grad_norm_sq(X0).item())
    # Analytic derivative of ||grad_x loss||^2 w.r.t. X, via double backward:
    Xt = Tensor(X0.copy(), requires_grad=True)
    loss = cross_entropy_loss(model(Xt), y)
    g = grad(loss, [Xt], create_graph=True)[0]
    scalar = (g * g).sum()
    analytic = grad(scalar, [Xt])[0].data
    eps = 1e-6
    numeric = np.zeros_like(X0)
    for idx in np.ndindex(X0.shape):
        plus = X0.copy(); plus[idx] += eps
        minus = X0.copy(); minus[idx] -= eps
        numeric[idx] = (grad_norm_sq(plus).item() - grad_norm_sq(minus).item()) / (2 * eps)
    assert analytic == pytest.approx(numeric, abs=1e-4)


def test_newton_step_solves_quadratic_in_one_step():
    # Minimise f(x) = 0.5 x^T A x - b^T x with A SPD via one Newton step
    # x1 = x0 - H^{-1} g, using TensorForge's own grad + hessian.
    rng = np.random.default_rng(9)
    M = rng.normal(size=(5, 5))
    A = M @ M.T + 5.0 * np.eye(5)
    b = rng.normal(size=5)

    def f(v):
        Av = (Tensor(A) @ v.reshape(5, 1)).reshape(5)
        return (0.5 * v * Av).sum() - (v * Tensor(b)).sum()

    x = Tensor(rng.normal(size=5), requires_grad=True)
    g = grad(f(x), [x])[0].data
    H = hessian(f, x).data
    x1 = x.data - np.linalg.solve(H, g)
    x_star = np.linalg.solve(A, b)
    assert x1 == pytest.approx(x_star, abs=1e-8)


def test_grad_of_unconnected_input_is_none():
    x = Tensor([1.0, 2.0], requires_grad=True)
    z = Tensor([3.0], requires_grad=True)
    out = grad((x * x).sum(), [x, z])
    assert out[0].data == pytest.approx([2.0, 4.0])
    assert out[1] is None
