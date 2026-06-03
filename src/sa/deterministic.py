"""Compact deterministic baselines mirroring methods from labs 1 and 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]
ScalarFn = Callable[[Vec], float]
GradFn = Callable[[Vec], Vec]
HessFn = Callable[[Vec], Mat]


@dataclass
class DeterministicResult:
    x: Vec
    f_val: float
    n_iter: int
    n_f_evals: int
    n_grad_evals: int
    n_hess_evals: int = 0
    trajectory: list[Vec] = field(default_factory=list)
    f_history: list[float] = field(default_factory=list)
    converged: bool = False
    message: str = "max_iter reached"


class GradientDescentArmijo:
    """Gradient descent with Armijo backtracking line search."""

    def __init__(self, tol: float = 1e-8, max_iter: int = 2000, alpha0: float = 1.0, c1: float = 1e-4, beta: float = 0.5) -> None:
        self.tol = tol
        self.max_iter = max_iter
        self.alpha0 = alpha0
        self.c1 = c1
        self.beta = beta

    def minimize(self, f: ScalarFn, grad: GradFn, x0: Vec | list[float]) -> DeterministicResult:
        x = np.asarray(x0, dtype=float)
        y = float(f(x))
        g = grad(x)
        n_f = 1
        n_g = 1
        trajectory = [x.copy()]
        f_history = [y]

        for k in range(1, self.max_iter + 1):
            if float(np.linalg.norm(g)) < self.tol:
                return DeterministicResult(x, y, k - 1, n_f, n_g, 0, trajectory, f_history, True, "grad_norm < tol")
            d = -g
            alpha = self.alpha0
            gtd = float(np.dot(g, d))
            while True:
                x_candidate = x + alpha * d
                y_candidate = float(f(x_candidate))
                n_f += 1
                if y_candidate <= y + self.c1 * alpha * gtd or alpha < 1e-14:
                    break
                alpha *= self.beta
            x = x_candidate
            y = y_candidate
            g = grad(x)
            n_g += 1
            trajectory.append(x.copy())
            f_history.append(y)
        return DeterministicResult(x, y, self.max_iter, n_f, n_g, 0, trajectory, f_history, False)


class NewtonArmijo:
    """Damped Newton method with simple Hessian positive-definite safeguard."""

    def __init__(self, tol: float = 1e-8, max_iter: int = 300, c1: float = 1e-4, beta: float = 0.5) -> None:
        self.tol = tol
        self.max_iter = max_iter
        self.c1 = c1
        self.beta = beta

    def minimize(self, f: ScalarFn, grad: GradFn, hess: HessFn, x0: Vec | list[float]) -> DeterministicResult:
        x = np.asarray(x0, dtype=float)
        y = float(f(x))
        g = grad(x)
        n_f, n_g, n_h = 1, 1, 0
        trajectory = [x.copy()]
        f_history = [y]
        for k in range(1, self.max_iter + 1):
            if float(np.linalg.norm(g)) < self.tol:
                return DeterministicResult(x, y, k - 1, n_f, n_g, n_h, trajectory, f_history, True, "grad_norm < tol")
            H = _make_positive_definite(hess(x))
            n_h += 1
            try:
                d = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                d = -g
            if float(np.dot(g, d)) >= 0.0:
                d = -g
            alpha = 1.0
            gtd = float(np.dot(g, d))
            while True:
                x_candidate = x + alpha * d
                y_candidate = float(f(x_candidate))
                n_f += 1
                if y_candidate <= y + self.c1 * alpha * gtd or alpha < 1e-14:
                    break
                alpha *= self.beta
            x, y = x_candidate, y_candidate
            g = grad(x)
            n_g += 1
            trajectory.append(x.copy())
            f_history.append(y)
        return DeterministicResult(x, y, self.max_iter, n_f, n_g, n_h, trajectory, f_history, False)


class BFGSArmijo:
    """Small inverse-Hessian BFGS baseline with Armijo line search."""

    def __init__(self, tol: float = 1e-8, max_iter: int = 700, c1: float = 1e-4, beta: float = 0.5) -> None:
        self.tol = tol
        self.max_iter = max_iter
        self.c1 = c1
        self.beta = beta

    def minimize(self, f: ScalarFn, grad: GradFn, x0: Vec | list[float]) -> DeterministicResult:
        x = np.asarray(x0, dtype=float)
        n = x.size
        H_inv = np.eye(n)
        y = float(f(x))
        g = grad(x)
        n_f, n_g = 1, 1
        trajectory = [x.copy()]
        f_history = [y]
        for k in range(1, self.max_iter + 1):
            if float(np.linalg.norm(g)) < self.tol:
                return DeterministicResult(x, y, k - 1, n_f, n_g, 0, trajectory, f_history, True, "grad_norm < tol")
            d = -H_inv @ g
            if float(np.dot(g, d)) >= 0.0:
                d = -g
                H_inv = np.eye(n)
            alpha = 1.0
            gtd = float(np.dot(g, d))
            while True:
                x_candidate = x + alpha * d
                y_candidate = float(f(x_candidate))
                n_f += 1
                if y_candidate <= y + self.c1 * alpha * gtd or alpha < 1e-14:
                    break
                alpha *= self.beta
            g_candidate = grad(x_candidate)
            n_g += 1
            s = x_candidate - x
            diff = g_candidate - g
            sy = float(np.dot(s, diff))
            if sy > 1e-12:
                rho = 1.0 / sy
                I = np.eye(n)
                V = I - rho * np.outer(s, diff)
                H_inv = V @ H_inv @ V.T + rho * np.outer(s, s)
            x, y, g = x_candidate, y_candidate, g_candidate
            trajectory.append(x.copy())
            f_history.append(y)
        return DeterministicResult(x, y, self.max_iter, n_f, n_g, 0, trajectory, f_history, False)


def _make_positive_definite(H: Mat, beta: float = 1e-6) -> Mat:
    H = np.asarray(H, dtype=float)
    tau = 0.0
    min_diag = float(np.min(np.diag(H)))
    if min_diag <= 0.0:
        tau = -min_diag + beta
    I = np.eye(H.shape[0])
    for _ in range(60):
        H_mod = H + tau * I
        try:
            np.linalg.cholesky(H_mod)
            return H_mod
        except np.linalg.LinAlgError:
            tau = max(beta, 2.0 * tau if tau > 0.0 else beta)
    return H + tau * I
