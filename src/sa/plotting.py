"""Plotting helpers for lab-4 reports."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from .benchmarks import BenchmarkFunction


def plot_contour(
    benchmark: BenchmarkFunction,
    ax: Axes | None = None,
    levels: int = 35,
    grid_n: int = 250,
    log_levels: bool = False,
    title: str | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    (x_lo, x_hi), (y_lo, y_hi) = benchmark.bounds[:2]
    xs = np.linspace(x_lo, x_hi, grid_n)
    ys = np.linspace(y_lo, y_hi, grid_n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.vectorize(lambda a, b: benchmark.f([a, b]))(X, Y)
    if log_levels:
        z_min = max(float(np.nanmin(Z)), 1e-6)
        z_max = float(np.nanmax(Z))
        level_values = np.geomspace(z_min, z_max, levels)
    else:
        level_values = levels
    ax.contourf(X, Y, Z, levels=level_values, cmap="viridis", alpha=0.35)
    ax.contour(X, Y, Z, levels=level_values, cmap="viridis", alpha=0.65)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title or benchmark.name)
    return ax


def plot_trajectory(trajectory, ax: Axes, label: str | None = None, color: str | None = None, linewidth: float = 1.0) -> Axes:
    traj = np.asarray(trajectory, dtype=float)
    ax.plot(traj[:, 0], traj[:, 1], "o-", markersize=2, linewidth=linewidth, label=label, color=color)
    ax.plot(traj[0, 0], traj[0, 1], "gs", markersize=7)
    ax.plot(traj[-1, 0], traj[-1, 1], "r*", markersize=10)
    return ax


def compare_trajectories(
    benchmark: BenchmarkFunction,
    runs: dict[str, object],
    ax: Axes | None = None,
    log_levels: bool = False,
    title: str | None = None,
) -> Axes:
    ax = plot_contour(benchmark, ax=ax, log_levels=log_levels, title=title)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (name, result) in enumerate(runs.items()):
        plot_trajectory(result.trajectory, ax, label=name, color=palette[i % len(palette)])
    ax.plot(*benchmark.minimum_point[:2], "k*", markersize=11, label="known optimum")
    ax.legend(fontsize=8)
    return ax


def plot_best_histories(runs: dict[str, object], f_star: float = 0.0, ax: Axes | None = None, title: str | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for name, result in runs.items():
        hist = getattr(result, "best_history", getattr(result, "f_history"))
        gap = np.maximum(np.abs(np.asarray(hist, dtype=float) - f_star), 1e-14)
        ax.semilogy(gap, label=name)
    ax.set_xlabel("iteration")
    ax.set_ylabel("$|f_{best} - f^*|$")
    ax.set_title(title or "Best-value convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def plot_temperature_and_acceptance(result, ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    temps = np.asarray(result.temperature_history, dtype=float)
    ax.semilogy(temps, label="temperature")
    window = max(20, len(result.accepted_history) // 30)
    accepted = np.asarray(result.accepted_history, dtype=float)
    if accepted.size >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(accepted, kernel, mode="valid")
        twin = ax.twinx()
        twin.plot(np.arange(window - 1, window - 1 + smoothed.size), smoothed, color="tab:orange", label="acceptance")
        twin.set_ylabel("acceptance rate")
        twin.set_ylim(0, 1)
    ax.set_xlabel("iteration")
    ax.set_ylabel("temperature")
    ax.set_title("Temperature schedule and acceptance")
    ax.grid(True, alpha=0.3)
    return ax


def plot_ml_objective(task, ax: Axes | None = None, grid_n: int = 60, title: str = "ElasticNet validation RMSE") -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    x = np.linspace(task.bounds[0][0], task.bounds[0][1], grid_n)
    y = np.linspace(task.bounds[1][0], task.bounds[1][1], grid_n)
    X, Y = np.meshgrid(x, y)
    Z = np.vectorize(lambda a, b: task.objective([a, b]))(X, Y)
    cnt = ax.contourf(X, Y, Z, levels=30, cmap="magma", alpha=0.75)
    ax.contour(X, Y, Z, levels=30, colors="white", linewidths=0.25, alpha=0.6)
    ax.figure.colorbar(cnt, ax=ax, label="RMSE")
    ax.set_xlabel("$\\log_{10}(\\alpha)$")
    ax.set_ylabel("l1_ratio")
    ax.set_title(title)
    return ax
