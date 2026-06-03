"""Experiment utilities for stochastic optimization comparisons."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from .benchmarks import BenchmarkFunction
from .deterministic import BFGSArmijo, GradientDescentArmijo, NewtonArmijo
from .sa import RandomSearch, RandomSearchConfig, SimulatedAnnealing, SimulatedAnnealingConfig


def stochastic_repeats(
    benchmark: BenchmarkFunction,
    x0: list[float] | np.ndarray,
    sa_config: SimulatedAnnealingConfig,
    seeds: Iterable[int],
    success_tol: float = 1e-3,
) -> tuple[list, list[dict[str, float | int | bool | str]]]:
    """Run simulated annealing with several seeds and summarize each run."""

    results = []
    rows: list[dict[str, float | int | bool | str]] = []
    for seed in seeds:
        cfg = replace(sa_config, random_state=int(seed))
        result = SimulatedAnnealing(cfg).minimize(benchmark.f, x0, benchmark.bounds)
        results.append(result)
        rows.append(stochastic_result_row("SA", benchmark, result, int(seed), success_tol))
    return results, rows


def random_search_repeats(
    benchmark: BenchmarkFunction,
    config: RandomSearchConfig,
    seeds: Iterable[int],
    success_tol: float = 1e-3,
) -> tuple[list, list[dict[str, float | int | bool | str]]]:
    """Run random search with several seeds and summarize each run."""

    results = []
    rows: list[dict[str, float | int | bool | str]] = []
    for seed in seeds:
        cfg = replace(config, random_state=int(seed))
        result = RandomSearch(cfg).minimize(benchmark.f, benchmark.bounds)
        results.append(result)
        rows.append(stochastic_result_row("Random Search", benchmark, result, int(seed), success_tol))
    return results, rows


def stochastic_result_row(
    method: str,
    benchmark: BenchmarkFunction,
    result,
    seed: int,
    success_tol: float = 1e-3,
) -> dict[str, float | int | bool | str]:
    gap = float(result.f_val - benchmark.minimum_value)
    return {
        "function": benchmark.name,
        "method": method,
        "seed": seed,
        "f_best": float(result.f_val),
        "gap": gap,
        "success": bool(abs(gap) <= success_tol),
        "iter": int(result.n_iter),
        "n_f": int(result.n_f_evals),
        "acceptance_rate": float(getattr(result, "acceptance_rate", 0.0)),
    }


def deterministic_comparison(benchmark: BenchmarkFunction, x0: list[float] | np.ndarray) -> list[dict[str, float | int | bool | str]]:
    """Run GD, Newton and BFGS baselines from earlier labs."""

    specs = {
        "GD Armijo": GradientDescentArmijo(max_iter=3000),
        "Newton Armijo": NewtonArmijo(max_iter=300),
        "BFGS Armijo": BFGSArmijo(max_iter=700),
    }
    rows: list[dict[str, float | int | bool | str]] = []
    for name, optimizer in specs.items():
        if name == "Newton Armijo":
            result = optimizer.minimize(benchmark.f, benchmark.grad, benchmark.hess, x0)
        else:
            result = optimizer.minimize(benchmark.f, benchmark.grad, x0)
        rows.append(
            {
                "function": benchmark.name,
                "method": name,
                "f_best": float(result.f_val),
                "gap": float(result.f_val - benchmark.minimum_value),
                "iter": int(result.n_iter),
                "n_f": int(result.n_f_evals),
                "n_grad": int(result.n_grad_evals),
                "n_hess": int(result.n_hess_evals),
                "converged": bool(result.converged),
            }
        )
    return rows


def aggregate_stochastic_rows(rows: list[dict[str, float | int | bool | str]]):
    """Return a pandas aggregation table for stochastic repeats."""

    import pandas as pd

    df = pd.DataFrame(rows)
    return (
        df.groupby(["function", "method"], as_index=False)
        .agg(
            median_f=("f_best", "median"),
            best_f=("f_best", "min"),
            worst_f=("f_best", "max"),
            median_gap=("gap", "median"),
            success_rate=("success", "mean"),
            median_n_f=("n_f", "median"),
            acceptance_rate=("acceptance_rate", "mean"),
        )
        .sort_values(["function", "method"])
    )
