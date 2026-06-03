"""Self-contained benchmark functions for lab-4 optimization experiments."""

from __future__ import annotations

from typing import Callable

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]
ScalarFn = Callable[[Vec], float]
GradFn = Callable[[Vec], Vec]
HessFn = Callable[[Vec], Mat]
Bounds = list[tuple[float, float]]


class BenchmarkFunction:
    """Objective function bundled with derivatives and plotting metadata."""

    def __init__(
        self,
        name: str,
        f: ScalarFn,
        grad: GradFn,
        hess: HessFn,
        minimum_point: list[float] | Vec,
        minimum_value: float,
        bounds: Bounds,
    ) -> None:
        self.name = name
        self._f = f
        self._grad = grad
        self._hess = hess
        self.minimum_point = np.asarray(minimum_point, dtype=float)
        self.minimum_value = float(minimum_value)
        self.bounds = bounds

    def f(self, x: Vec | list[float]) -> float:
        return self._f(np.asarray(x, dtype=float))

    def grad(self, x: Vec | list[float]) -> Vec:
        return self._grad(np.asarray(x, dtype=float))

    def hess(self, x: Vec | list[float]) -> Mat:
        return self._hess(np.asarray(x, dtype=float))

    def __repr__(self) -> str:
        return f"BenchmarkFunction({self.name!r})"


def _sphere_f(x: Vec) -> float:
    return float(np.dot(x, x))


def _sphere_grad(x: Vec) -> Vec:
    return 2.0 * x


def _sphere_hess(x: Vec) -> Mat:
    return 2.0 * np.eye(x.size)


sphere = BenchmarkFunction(
    name="Sphere",
    f=_sphere_f,
    grad=_sphere_grad,
    hess=_sphere_hess,
    minimum_point=[0.0, 0.0],
    minimum_value=0.0,
    bounds=[(-5.0, 5.0), (-5.0, 5.0)],
)


def _booth_f(x: Vec) -> float:
    return float((x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2)


def _booth_grad(x: Vec) -> Vec:
    dx0 = 2 * (x[0] + 2 * x[1] - 7) + 4 * (2 * x[0] + x[1] - 5)
    dx1 = 4 * (x[0] + 2 * x[1] - 7) + 2 * (2 * x[0] + x[1] - 5)
    return np.array([dx0, dx1], dtype=float)


def _booth_hess(_x: Vec) -> Mat:
    return np.array([[10.0, 8.0], [8.0, 10.0]], dtype=float)


booth = BenchmarkFunction(
    name="Booth",
    f=_booth_f,
    grad=_booth_grad,
    hess=_booth_hess,
    minimum_point=[1.0, 3.0],
    minimum_value=0.0,
    bounds=[(-10.0, 10.0), (-10.0, 10.0)],
)


def _rosenbrock_f(x: Vec) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _rosenbrock_grad(x: Vec) -> Vec:
    n = x.size
    g = np.zeros(n)
    g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def _rosenbrock_hess(x: Vec) -> Mat:
    n = x.size
    H = np.zeros((n, n))
    for i in range(n - 1):
        H[i, i] += 1200.0 * x[i] ** 2 - 400.0 * x[i + 1] + 2.0
        H[i, i + 1] += -400.0 * x[i]
        H[i + 1, i] += -400.0 * x[i]
        H[i + 1, i + 1] += 200.0
    return H


def make_rosenbrock(n: int = 2) -> BenchmarkFunction:
    if n < 2:
        raise ValueError("Rosenbrock dimension must be at least 2")
    return BenchmarkFunction(
        name=f"Rosenbrock ({n}D)" if n > 2 else "Rosenbrock",
        f=_rosenbrock_f,
        grad=_rosenbrock_grad,
        hess=_rosenbrock_hess,
        minimum_point=[1.0] * n,
        minimum_value=0.0,
        bounds=[(-2.0, 2.0), (-1.0, 3.0)] if n == 2 else [(-3.0, 3.0)] * n,
    )


rosenbrock = make_rosenbrock(2)


def _rastrigin_f(x: Vec) -> float:
    return float(10.0 * x.size + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


def _rastrigin_grad(x: Vec) -> Vec:
    return 2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)


def _rastrigin_hess(x: Vec) -> Mat:
    return np.diag(2.0 + 40.0 * np.pi ** 2 * np.cos(2.0 * np.pi * x))


rastrigin = BenchmarkFunction(
    name="Rastrigin",
    f=_rastrigin_f,
    grad=_rastrigin_grad,
    hess=_rastrigin_hess,
    minimum_point=[0.0, 0.0],
    minimum_value=0.0,
    bounds=[(-5.12, 5.12), (-5.12, 5.12)],
)


def _himmelblau_f(x: Vec) -> float:
    return float((x[0] ** 2 + x[1] - 11.0) ** 2 + (x[0] + x[1] ** 2 - 7.0) ** 2)


def _himmelblau_grad(x: Vec) -> Vec:
    a = x[0] ** 2 + x[1] - 11.0
    b = x[0] + x[1] ** 2 - 7.0
    return np.array([4.0 * x[0] * a + 2.0 * b, 2.0 * a + 4.0 * x[1] * b])


def _himmelblau_hess(x: Vec) -> Mat:
    h00 = 12.0 * x[0] ** 2 + 4.0 * x[1] - 42.0
    h11 = 4.0 * x[0] + 12.0 * x[1] ** 2 - 26.0
    h01 = 4.0 * x[0] + 4.0 * x[1]
    return np.array([[h00, h01], [h01, h11]])


himmelblau = BenchmarkFunction(
    name="Himmelblau",
    f=_himmelblau_f,
    grad=_himmelblau_grad,
    hess=_himmelblau_hess,
    minimum_point=[3.0, 2.0],
    minimum_value=0.0,
    bounds=[(-5.0, 5.0), (-5.0, 5.0)],
)


def make_ill_conditioned_quadratic(kappa: float = 100.0) -> BenchmarkFunction:
    A = np.array([[1.0, 0.0], [0.0, float(kappa)]])

    def f(x: Vec) -> float:
        return float(0.5 * x @ A @ x)

    def grad(x: Vec) -> Vec:
        return A @ x

    def hess(_x: Vec) -> Mat:
        return A

    return BenchmarkFunction(
        name=f"Quadratic (kappa={kappa:g})",
        f=f,
        grad=grad,
        hess=hess,
        minimum_point=[0.0, 0.0],
        minimum_value=0.0,
        bounds=[(-5.0, 5.0), (-1.0, 1.0)],
    )


ill_conditioned_quadratic = make_ill_conditioned_quadratic(100.0)

ALL_BENCHMARKS = [
    sphere,
    booth,
    rosenbrock,
    rastrigin,
    himmelblau,
    ill_conditioned_quadratic,
]
