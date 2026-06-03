"""Machine-learning objective used in lab-4 black-box optimization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]


@dataclass
class ElasticNetTask:
    """Train/validation split for ElasticNet hyperparameter optimization."""

    X_train: npt.NDArray[np.floating]
    X_val: npt.NDArray[np.floating]
    y_train: Vec
    y_val: Vec
    bounds: list[tuple[float, float]]

    def objective(self, z: Vec | list[float]) -> float:
        """Return validation RMSE for encoded hyperparameters.

        The search vector is ``[log10(alpha), l1_ratio]``.
        """

        from sklearn.linear_model import ElasticNet
        from sklearn.metrics import mean_squared_error

        z = np.asarray(z, dtype=float)
        alpha = 10.0 ** float(z[0])
        l1_ratio = float(np.clip(z[1], 0.0, 1.0))
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            fit_intercept=True,
            max_iter=20000,
            tol=1e-5,
            random_state=0,
        )
        model.fit(self.X_train, self.y_train)
        pred = model.predict(self.X_val)
        return float(np.sqrt(mean_squared_error(self.y_val, pred)))

    def decode(self, z: Vec | list[float]) -> dict[str, float]:
        z = np.asarray(z, dtype=float)
        return {"alpha": float(10.0 ** z[0]), "l1_ratio": float(np.clip(z[1], 0.0, 1.0))}


def make_elasticnet_task(random_state: int = 42, val_size: float = 0.25) -> ElasticNetTask:
    """Create a standardized Diabetes regression hyperparameter task."""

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
    return ElasticNetTask(
        X_train=X_train.astype(float),
        X_val=X_val.astype(float),
        y_train=y_train.astype(float),
        y_val=y_val.astype(float),
        bounds=[(-5.0, 1.0), (0.0, 1.0)],
    )


def grid_search_elasticnet(task: ElasticNetTask, n_alpha: int = 25, n_ratio: int = 21) -> dict[str, float]:
    """Simple deterministic grid-search baseline for the ML extension."""

    best_z = None
    best_value = float("inf")
    for log_alpha in np.linspace(task.bounds[0][0], task.bounds[0][1], n_alpha):
        for l1_ratio in np.linspace(task.bounds[1][0], task.bounds[1][1], n_ratio):
            z = np.array([log_alpha, l1_ratio])
            value = task.objective(z)
            if value < best_value:
                best_value = value
                best_z = z
    decoded = task.decode(best_z)
    return {
        "method": "Grid Search",
        "val_RMSE": best_value,
        "alpha": decoded["alpha"],
        "l1_ratio": decoded["l1_ratio"],
        "n_f": int(n_alpha * n_ratio),
    }


def adam_linear_regression_baseline(random_state: int = 42, max_epochs: int = 300) -> dict[str, float | int | str]:
    """Adam-style baseline for ordinary linear regression on Diabetes.

    This mirrors lab 3 conceptually: optimize the model weights directly with
    stochastic Adam, then report validation RMSE.  It is not a black-box
    hyperparameter optimizer, so it is used as a task-family reference.
    """

    from sklearn.datasets import load_diabetes
    from sklearn.metrics import mean_squared_error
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

    rng = np.random.default_rng(random_state)
    w = np.zeros(X_train.shape[1])
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    lr = 5e-2
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch_size = 32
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

    pred = X_val @ w
    return {
        "method": "Adam weights",
        "val_RMSE": float(np.sqrt(mean_squared_error(y_val, pred))),
        "alpha": np.nan,
        "l1_ratio": np.nan,
        "n_f": int(step),
    }
