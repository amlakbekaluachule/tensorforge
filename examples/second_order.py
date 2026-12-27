"""Second-order optimisation demo: Newton and gradient descent, head to head.

Because TensorForge gradients are themselves differentiable, a full Newton
method is a few lines: ``g = grad(f, x, create_graph=True)``,
``H = hessian(f, x)``, ``x <- x - H^{-1} g``. This script races plain
gradient descent, gradient descent with momentum, and Newton on the
classic Rosenbrock banana function from (-1.2, 1.0) — Newton converges in
a handful of iterations where first-order methods need hundreds, at the
price of an O(n^3) solve per step. It also prints the Hessian at the
start point so the curvature story is visible, and verifies one
Hessian-vector product against a finite difference of the gradient.

Run:  python examples/second_order.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorforge import Tensor
from tensorforge.autograd import grad, hessian, hvp


def rosenbrock(v: Tensor) -> Tensor:
    x, y = v[0], v[1]
    return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2


def gradient_descent(x0, steps, lr, momentum=0.0):
    x = Tensor(x0.copy(), requires_grad=True)
    velocity = np.zeros_like(x0)
    history = [rosenbrock(x).item()]
    for _ in range(steps):
        x.zero_grad()
        rosenbrock(x).backward()
        velocity = momentum * velocity - lr * x.grad
        x.data = x.data + velocity
        history.append(rosenbrock(x).item())
    return x.data, history


def newton(x0, steps):
    x = Tensor(x0.copy(), requires_grad=True)
    history = [rosenbrock(x).item()]
    for _ in range(steps):
        g = grad(rosenbrock(x), [x], create_graph=True)[0].data
        H = hessian(rosenbrock, x).data
        step = np.linalg.solve(H, g)
        # Damped safeguard: cap the step so a bad quadratic model early on
        # cannot throw the iterate across the valley.
        norm = np.linalg.norm(step)
        if norm > 1.0:
            step = step / norm
        x = Tensor(x.data - step, requires_grad=True)
        history.append(rosenbrock(x).item())
    return x.data, history


def main():
    x0 = np.array([-1.2, 1.0])
    print(f"Rosenbrock from {x0}: f = {rosenbrock(Tensor(x0)).item():.3f} "
          f"(minimum f=0 at (1, 1))")

    x = Tensor(x0, requires_grad=True)
    print("\nHessian at the start point:")
    print(hessian(rosenbrock, x).data)
    print("gradient at the start point:", grad(rosenbrock(x), [x])[0].data)

    v = np.array([1.0, -1.0])
    product = hvp(rosenbrock, x, v).data
    eps = 1e-6
    xp = Tensor(x0 + eps * v, requires_grad=True)
    xm = Tensor(x0 - eps * v, requires_grad=True)
    gp = grad(rosenbrock(xp), [xp])[0].data
    gm = grad(rosenbrock(xm), [xm])[0].data
    print(f"\nH @ {v} = {product}  (finite difference of grad: {(gp - gm) / (2 * eps)})")

    for name, runner in [
        ("gradient descent (lr 0.001)", lambda: gradient_descent(x0, 2000, lr=0.001)),
        ("GD + momentum 0.9 (lr 0.001)", lambda: gradient_descent(x0, 2000, lr=0.001, momentum=0.9)),
        ("Newton (damped)", lambda: newton(x0, 25)),
    ]:
        xf, history = runner()
        marks = [history[i] for i in (0, len(history) // 4, len(history) // 2, -1)]
        print(f"\n{name}: f {marks[0]:.3f} -> {marks[1]:.4f} -> {marks[2]:.5f} -> "
              f"{marks[3]:.2e} after {len(history) - 1} steps, x = {xf.round(4)}")


if __name__ == "__main__":
    main()
