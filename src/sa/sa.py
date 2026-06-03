"""Simulated annealing and random-search optimizers for lab 4.

The implementations are intentionally NumPy-first and derivative-free.  Both
optimizers expose seedable random generators, bounded search spaces, and full
histories so the notebook can compare stochastic trajectories and repeat runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Literal

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]
ScalarFn = Callable[[Vec], float]
Bounds = list[tuple[float, float]]
CoolingSchedule = Literal["exponential", "fast", "logarithmic"]
ProposalKind = Literal["gaussian"]


@dataclass
class OptimizationResult:
    """Container shared by lab-4 derivative-free optimizers."""

    x: Vec
    f_val: float
    n_iter: int
    n_f_evals: int
    trajectory: list[Vec] = field(default_factory=list)
    f_history: list[float] = field(default_factory=list)
    best_history: list[float] = field(default_factory=list)
    accepted_history: list[bool] = field(default_factory=list)
    temperature_history: list[float] = field(default_factory=list)
    converged: bool = False
    message: str = "max_iter reached"
    config: object | None = None

    @property
    def acceptance_rate(self) -> float:
        if not self.accepted_history:
            return 0.0
        return float(np.mean(self.accepted_history))


@dataclass
class SimulatedAnnealingConfig:
    """Hyper-parameters for simulated annealing.

    Parameters
    ----------
    initial_temperature:
        Starting temperature T_1.  Higher values accept more uphill moves.
    cooling:
        One of ``exponential``, ``fast`` or ``logarithmic``.
    cooling_rate:
        Decay multiplier for exponential cooling.
    proposal_scale:
        Scalar or coordinate-wise standard deviation of the Gaussian proposal.
    max_iter:
        Number of proposal moves.
    tol:
        Stop when the best objective has not improved by more than this value
        during ``patience`` iterations.
    patience:
        Number of iterations used by the stagnation stop criterion.  Set to
        ``None`` to disable early stopping.
    random_state:
        Seed for reproducible pseudo-random runs.
    """

    initial_temperature: float = 10.0
    cooling: CoolingSchedule = "fast"
    cooling_rate: float = 0.97
    proposal_scale: float | list[float] | Vec = 1.0
    max_iter: int = 2000
    tol: float = 1e-10
    patience: int | None = 300
    random_state: int | None = 42
    proposal: ProposalKind = "gaussian"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class SimulatedAnnealing:
    """Metropolis simulated annealing with bounded Gaussian proposals."""

    def __init__(self, config: SimulatedAnnealingConfig | None = None, **kwargs) -> None:
        self.config = config if config is not None else SimulatedAnnealingConfig(**kwargs)
        if self.config.initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive")
        if not (0 < self.config.cooling_rate < 1):
            raise ValueError("cooling_rate must lie in (0, 1)")
        if self.config.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if self.config.proposal != "gaussian":
            raise ValueError("Only gaussian proposals are supported")

    def minimize(
        self,
        f: ScalarFn,
        x0: Vec | list[float],
        bounds: Bounds | None = None,
    ) -> OptimizationResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.random_state)
        x = np.asarray(x0, dtype=float)
        n_dim = x.size
        lo, hi = _bounds_arrays(bounds, n_dim)
        x = np.clip(x, lo, hi)
        scale = _proposal_scale_array(cfg.proposal_scale, n_dim)

        y = float(f(x))
        n_f_evals = 1
        x_best = x.copy()
        y_best = y
        last_improvement = 0

        trajectory: list[Vec] = [x.copy()]
        f_history: list[float] = [y]
        best_history: list[float] = [y_best]
        accepted_history: list[bool] = []
        temperature_history: list[float] = []

        converged = False
        message = "max_iter reached"

        for k in range(1, cfg.max_iter + 1):
            temperature = self.temperature(k)
            temperature_history.append(temperature)

            candidate = x + rng.normal(loc=0.0, scale=scale, size=n_dim)
            candidate = np.clip(candidate, lo, hi)
            y_candidate = float(f(candidate))
            n_f_evals += 1
            delta = y_candidate - y

            accepted = delta <= 0.0 or rng.random() < np.exp(-delta / max(temperature, 1e-300))
            accepted_history.append(bool(accepted))
            if accepted:
                x = candidate
                y = y_candidate

            if y_candidate < y_best:
                improvement = y_best - y_candidate
                x_best = candidate.copy()
                y_best = y_candidate
                if improvement > cfg.tol:
                    last_improvement = k

            trajectory.append(x.copy())
            f_history.append(y)
            best_history.append(y_best)

            if cfg.patience is not None and k - last_improvement >= cfg.patience:
                converged = True
                message = "no best-value improvement"
                break

        return OptimizationResult(
            x=x_best,
            f_val=y_best,
            n_iter=len(accepted_history),
            n_f_evals=n_f_evals,
            trajectory=trajectory,
            f_history=f_history,
            best_history=best_history,
            accepted_history=accepted_history,
            temperature_history=temperature_history,
            converged=converged,
            message=message,
            config=cfg,
        )

    def temperature(self, k: int) -> float:
        """Return temperature at one-based iteration ``k``."""

        cfg = self.config
        if cfg.cooling == "exponential":
            return float(cfg.initial_temperature * cfg.cooling_rate ** (k - 1))
        if cfg.cooling == "fast":
            return float(cfg.initial_temperature / k)
        if cfg.cooling == "logarithmic":
            return float(cfg.initial_temperature * np.log(2.0) / np.log(k + 1.0))
        raise ValueError(f"Unknown cooling schedule: {cfg.cooling!r}")


@dataclass
class RandomSearchConfig:
    """Hyper-parameters for bounded random search."""

    max_iter: int = 2000
    batch_size: int = 1
    random_state: int | None = 42

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class RandomSearch:
    """Uniform bounded random search with optional batched sampling."""

    def __init__(self, config: RandomSearchConfig | None = None, **kwargs) -> None:
        self.config = config if config is not None else RandomSearchConfig(**kwargs)
        if self.config.max_iter < 1:
            raise ValueError("max_iter must be positive")
        if self.config.batch_size < 1:
            raise ValueError("batch_size must be positive")

    def minimize(self, f: ScalarFn, bounds: Bounds) -> OptimizationResult:
        cfg = self.config
        rng = np.random.default_rng(cfg.random_state)
        lo, hi = _bounds_arrays(bounds, len(bounds))
        n_dim = len(bounds)

        x_best = rng.uniform(lo, hi)
        y_best = float(f(x_best))
        n_f_evals = 1
        trajectory: list[Vec] = [x_best.copy()]
        f_history: list[float] = [y_best]
        best_history: list[float] = [y_best]

        n_batches = int(np.ceil(cfg.max_iter / cfg.batch_size))
        for _ in range(n_batches):
            remaining = cfg.max_iter - (n_f_evals - 1)
            if remaining <= 0:
                break
            current_batch = min(cfg.batch_size, remaining)
            samples = rng.uniform(lo, hi, size=(current_batch, n_dim))
            values = np.array([float(f(sample)) for sample in samples])
            n_f_evals += current_batch
            best_idx = int(np.argmin(values))
            if values[best_idx] < y_best:
                x_best = samples[best_idx].copy()
                y_best = float(values[best_idx])
            trajectory.append(x_best.copy())
            f_history.append(float(values[best_idx]))
            best_history.append(y_best)

        return OptimizationResult(
            x=x_best,
            f_val=y_best,
            n_iter=n_batches,
            n_f_evals=n_f_evals,
            trajectory=trajectory,
            f_history=f_history,
            best_history=best_history,
            converged=False,
            message="fixed sampling budget",
            config=cfg,
        )


def _bounds_arrays(bounds: Bounds | None, n_dim: int) -> tuple[Vec, Vec]:
    if bounds is None:
        lo = np.full(n_dim, -np.inf, dtype=float)
        hi = np.full(n_dim, np.inf, dtype=float)
        return lo, hi
    if len(bounds) != n_dim:
        raise ValueError("bounds length must match the dimension of x0")
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    if np.any(lo >= hi):
        raise ValueError("each bound must satisfy lower < upper")
    return lo, hi


def _proposal_scale_array(scale: float | list[float] | Vec, n_dim: int) -> Vec:
    arr = np.asarray(scale, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n_dim, float(arr), dtype=float)
    if arr.shape != (n_dim,):
        raise ValueError("proposal_scale must be a scalar or a vector matching x0")
    if np.any(arr <= 0):
        raise ValueError("proposal_scale values must be positive")
    return arr
