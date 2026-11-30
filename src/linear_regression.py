"""Mathematical Simple Linear Regression implemented purely with Python and NumPy.

No scikit-learn or external regression libraries are used for model training or evaluation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

ArrayLike = Union[float, int, List[float], np.ndarray]


def load_house_price_dataset(csv_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load house area and price observations from a CSV file with validation."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    areas: List[float] = []
    prices: List[float] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"area_sqft", "price_lakhs"}.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "CSV must contain 'area_sqft' and 'price_lakhs' header columns."
            )
        for row_idx, row in enumerate(reader, start=2):
            try:
                area = float(row["area_sqft"])
                price = float(row["price_lakhs"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid numeric value in {path} at row {row_idx}: {row}"
                ) from exc
            if not np.isfinite(area) or not np.isfinite(price):
                raise ValueError(f"Non-finite value in {path} at row {row_idx}.")
            areas.append(area)
            prices.append(price)

    if len(areas) < 2:
        raise ValueError("Dataset must contain at least 2 observations.")

    return np.asarray(areas, dtype=np.float64), np.asarray(prices, dtype=np.float64)


def predict_linear(x: ArrayLike, slope: float, intercept: float) -> Union[float, np.ndarray]:
    """Compute linear prediction y_hat = m * x + c."""
    x_arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Input features must be finite numeric values.")
    y_hat = slope * x_arr + intercept
    if np.ndim(x) == 0:
        return float(y_hat)
    return y_hat


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Squared Error: MSE = (1 / n) * sum((y_true - y_pred)^2)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.mean((y_t - y_p) ** 2))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    return float(np.mean(np.abs(y_t - y_p)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Coefficient of Determination (R^2) without scikit-learn."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - (ss_res / ss_tot)


def compute_gradients(
    x: np.ndarray, y: np.ndarray, slope: float, intercept: float
) -> Tuple[float, float]:
    """Compute partial derivatives of MSE with respect to slope (m) and intercept (c).

    MSE(m, c) = (1 / n) * sum((m * x_i + c - y_i)^2)
    d(MSE)/dm = (2 / n) * sum((y_hat_i - y_i) * x_i)
    d(MSE)/dc = (2 / n) * sum(y_hat_i - y_i)
    """
    n = x.shape[0]
    y_hat = slope * x + intercept
    error = y_hat - y
    dm = (2.0 / n) * float(np.sum(error * x))
    dc = (2.0 / n) * float(np.sum(error))
    return dm, dc


@dataclass
class SimpleLinearRegressionGD:
    """Simple Linear Regression trained from scratch using Gradient Descent.

    Uses optional z-score standardization during optimization so gradient descent
    converges smoothly when feature magnitudes (e.g., 500-1500 sq ft) are large,
    then maps learned parameters back to the original feature scale.
    """

    learning_rate: float = 0.05
    n_iterations: int = 1000
    tolerance: float = 1e-12
    scale_features: bool = True

    slope_: float = field(default=0.0, init=False)
    intercept_: float = field(default=0.0, init=False)
    loss_history_: List[float] = field(default_factory=list, init=False)
    parameter_history_: List[Tuple[float, float]] = field(default_factory=list, init=False)
    is_fitted_: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.n_iterations <= 0:
            raise ValueError("n_iterations must be a positive integer.")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative.")

    def fit(self, x: ArrayLike, y: ArrayLike) -> "SimpleLinearRegressionGD":
        """Train slope and intercept iteratively using batch gradient descent."""
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()

        if x_arr.size < 2:
            raise ValueError("At least 2 samples are required to fit linear regression.")
        if x_arr.shape != y_arr.shape:
            raise ValueError("x and y must have the same number of elements.")
        if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("x and y must contain only finite numbers.")

        x_mean = float(np.mean(x_arr))
        x_std = float(np.std(x_arr))
        if x_std == 0.0:
            raise ValueError("Cannot fit slope when all input x values are identical.")

        if self.scale_features:
            x_work = (x_arr - x_mean) / x_std
        else:
            x_work = x_arr

        m_work = 0.0
        c_work = 0.0
        self.loss_history_ = []
        self.parameter_history_ = []

        prev_loss = float("inf")
        for _ in range(self.n_iterations):
            dm, dc = compute_gradients(x_work, y_arr, m_work, c_work)
            m_work -= self.learning_rate * dm
            c_work -= self.learning_rate * dc

            # Map parameters back to original units for tracking and evaluation
            if self.scale_features:
                m_orig = m_work / x_std
                c_orig = c_work - (m_work * x_mean / x_std)
            else:
                m_orig = m_work
                c_orig = c_work

            y_pred = predict_linear(x_arr, m_orig, c_orig)
            loss = mean_squared_error(y_arr, y_pred)
            self.loss_history_.append(loss)
            self.parameter_history_.append((m_orig, c_orig))

            if abs(prev_loss - loss) <= self.tolerance:
                break
            prev_loss = loss

        self.slope_, self.intercept_ = self.parameter_history_[-1]
        self.is_fitted_ = True
        return self

    def predict(self, x: ArrayLike) -> Union[float, np.ndarray]:
        """Predict target values using the fitted equation y_hat = m * x + c."""
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before calling predict().")
        return predict_linear(x, self.slope_, self.intercept_)

    def evaluate(self, x: ArrayLike, y: ArrayLike) -> Dict[str, float]:
        """Evaluate model predictions with MSE, RMSE, MAE, and R^2."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        y_pred = np.asarray(self.predict(x), dtype=np.float64).ravel()
        return {
            "mse": mean_squared_error(y_arr, y_pred),
            "rmse": root_mean_squared_error(y_arr, y_pred),
            "mae": mean_absolute_error(y_arr, y_pred),
            "r2": r2_score(y_arr, y_pred),
        }
