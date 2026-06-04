"""Machine-learning objectives used in lab-4 black-box optimization.

The ML extension tunes Adam hyperparameters with derivative-free outer
optimizers.  For every candidate hyperparameter vector, Adam trains ordinary
linear-regression weights from scratch, and the objective returns validation
RMSE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]


@dataclass
class AdamHyperparameterTask:
    """Train/validation split for Adam hyperparameter optimization.

    The black-box search vector is ``[log10(lr), beta1]``.  For every vector,
    Adam trains ordinary linear-regression weights from scratch, and the
    objective returns validation RMSE.
    """

    X_train: npt.NDArray[np.floating]
    X_val: npt.NDArray[np.floating]
    y_train: Vec
    y_val: Vec
    bounds: list[tuple[float, float]]
    max_epochs: int = 180
    batch_size: int = 32
    beta2: float = 0.999
    eps: float = 1e-8
    random_state: int = 42

    def objective(self, z: Vec | list[float]) -> float:
        """Return validation RMSE after training weights with Adam."""

        params = self.decode(z)
        return _adam_linear_regression_rmse(
            self.X_train,
            self.X_val,
            self.y_train,
            self.y_val,
            lr=params["lr"],
            beta1=params["beta1"],
            beta2=params["beta2"],
            eps=params["eps"],
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            random_state=self.random_state,
        )

    def decode(self, z: Vec | list[float]) -> dict[str, float]:
        z = np.asarray(z, dtype=float)
        return {
            "lr": float(10.0 ** np.clip(z[0], self.bounds[0][0], self.bounds[0][1])),
            "beta1": float(np.clip(z[1], self.bounds[1][0], self.bounds[1][1])),
            "beta2": float(self.beta2),
            "eps": float(self.eps),
        }


def make_adam_hyperparameter_task(
    random_state: int = 42,
    val_size: float = 0.25,
    max_epochs: int = 180,
    batch_size: int = 32,
) -> AdamHyperparameterTask:
    """Create a standardized Diabetes task for tuning Adam hyperparameters."""

    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = load_diabetes()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data,
        data.target.astype(float),
        test_size=val_size,
        random_state=random_state,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_train = np.column_stack([np.ones(X_train.shape[0]), X_train])
    X_val = np.column_stack([np.ones(X_val.shape[0]), X_val])
    return AdamHyperparameterTask(
        X_train=X_train.astype(float),
        X_val=X_val.astype(float),
        y_train=y_train.astype(float),
        y_val=y_val.astype(float),
        bounds=[(-4.0, 1.0), (0.0, 0.99)],
        max_epochs=max_epochs,
        batch_size=batch_size,
        random_state=random_state,
    )


def grid_search_adam(task: AdamHyperparameterTask, n_lr: int = 13, n_beta1: int = 9) -> dict[str, float]:
    """Deterministic grid-search baseline for Adam hyperparameters."""

    best_z = None
    best_value = float("inf")
    for log_lr in np.linspace(task.bounds[0][0], task.bounds[0][1], n_lr):
        for beta1 in np.linspace(task.bounds[1][0], task.bounds[1][1], n_beta1):
            z = np.array([log_lr, beta1], dtype=float)
            value = task.objective(z)
            if value < best_value:
                best_value = value
                best_z = z
    decoded = task.decode(best_z)
    return {
        "method": "Grid Search",
        "val_RMSE": best_value,
        "lr": decoded["lr"],
        "beta1": decoded["beta1"],
        "beta2": decoded["beta2"],
        "max_epochs": int(task.max_epochs),
        "batch_size": int(task.batch_size),
        "n_f": int(n_lr * n_beta1),
    }


def adam_linear_regression_baseline(random_state: int = 42, max_epochs: int = 300) -> dict[str, float | int | str]:
    """Adam-style baseline for ordinary linear regression on Diabetes.

    This mirrors lab 3 conceptually: optimize the model weights directly with
    stochastic Adam, then report validation RMSE.  It is not a black-box
    hyperparameter optimizer, so it is used as a task-family reference.
    """

    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = load_diabetes()
    X_train, X_val, y_train, y_val = train_test_split(
        data.data,
        data.target.astype(float),
        test_size=0.25,
        random_state=random_state,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_train = np.column_stack([np.ones(X_train.shape[0]), X_train])
    X_val = np.column_stack([np.ones(X_val.shape[0]), X_val])

    lr = 5e-2
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch_size = 32
    rmse = _adam_linear_regression_rmse(
        X_train,
        X_val,
        y_train,
        y_val,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        batch_size=batch_size,
        max_epochs=max_epochs,
        random_state=random_state,
    )

    steps_per_epoch = int(np.ceil(X_train.shape[0] / batch_size))
    return {
        "method": "Fixed Adam",
        "val_RMSE": rmse,
        "lr": lr,
        "beta1": beta1,
        "beta2": beta2,
        "max_epochs": int(max_epochs),
        "batch_size": int(batch_size),
        "n_f": int(steps_per_epoch * max_epochs),
    }


def _adam_linear_regression_rmse(
    X_train: npt.NDArray[np.floating],
    X_val: npt.NDArray[np.floating],
    y_train: Vec,
    y_val: Vec,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    batch_size: int,
    max_epochs: int,
    random_state: int,
) -> float:
    rng = np.random.default_rng(random_state)
    w = np.zeros(X_train.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    step = 0
    for _ in range(max_epochs):
        order = rng.permutation(X_train.shape[0])
        for start in range(0, X_train.shape[0], batch_size):
            idx = order[start:start + batch_size]
            residual = X_train[idx] @ w - y_train[idx]
            grad = X_train[idx].T @ residual / idx.size
            step += 1
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad * grad
            m_hat = m / (1.0 - beta1 ** step)
            v_hat = v / (1.0 - beta2 ** step)
            w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
            if not np.all(np.isfinite(w)):
                return float("inf")

    pred = X_val @ w
    if not np.all(np.isfinite(pred)):
        return float("inf")
    return float(np.sqrt(np.mean((pred - y_val) ** 2)))
