"""Automated unit and integration tests for Task 1: Simple Linear Regression."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from linear_regression import (
    SimpleLinearRegressionGD,
    compute_gradients,
    load_house_price_dataset,
    mean_squared_error,
    predict_linear,
    r2_score,
)
from main import run_pipeline


def test_predict_linear_scalar_and_array() -> None:
    assert predict_linear(1000, 0.05, 0.0) == pytest.approx(50.0)
    preds = predict_linear(np.array([500, 1000]), 0.05, 2.0)
    np.testing.assert_allclose(preds, np.array([27.0, 52.0]))


def test_mean_squared_error_and_gradients() -> None:
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([2.0, 4.0, 6.0])
    y_hat = np.array([1.0, 2.0, 3.0])
    # Errors: [-1, -2, -3] -> squared: [1, 4, 9] -> mean = 14/3
    assert mean_squared_error(y, y_hat) == pytest.approx(14.0 / 3.0)

    dm, dc = compute_gradients(x, y, slope=1.0, intercept=0.0)
    # error = y_hat - y = [-1, -2, -3]
    # dm = (2/3)*(-1*1 + -2*2 + -3*3) = -28/3, dc = (2/3)*(-6) = -4
    assert dm == pytest.approx(-28.0 / 3.0)
    assert dc == pytest.approx(-4.0)


def test_gradient_descent_converges_and_recovers_line() -> None:
    areas, prices = load_house_price_dataset(PROJECT_ROOT / "data" / "house_prices.csv")
    model = SimpleLinearRegressionGD(learning_rate=0.05, n_iterations=1000, tolerance=1e-12)
    model.fit(areas, prices)

    assert model.is_fitted_
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.loss_history_[-1] < 1e-8
    assert model.slope_ == pytest.approx(0.05, abs=1e-5)
    assert model.intercept_ == pytest.approx(0.0, abs=1e-3)
    assert model.predict(650.0) == pytest.approx(32.5, abs=1e-3)
    assert r2_score(prices, model.predict(areas)) == pytest.approx(1.0, abs=1e-6)


def test_noisy_linear_data_matches_closed_form_ols() -> None:
    rng = np.random.default_rng(42)
    x = np.linspace(10, 100, 30)
    y = 2.5 * x + 10.0 + rng.normal(0.0, 3.0, size=x.shape[0])

    model = SimpleLinearRegressionGD(learning_rate=0.1, n_iterations=2000, tolerance=1e-14)
    model.fit(x, y)

    # Analytical OLS closed-form reference for verification only
    x_mean, y_mean = np.mean(x), np.mean(y)
    ols_slope = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    ols_intercept = y_mean - ols_slope * x_mean

    assert model.slope_ == pytest.approx(ols_slope, rel=1e-4)
    assert model.intercept_ == pytest.approx(ols_intercept, rel=1e-4)


def test_validation_and_error_handling() -> None:
    model = SimpleLinearRegressionGD()
    with pytest.raises(RuntimeError):
        model.predict(100)
    with pytest.raises(ValueError):
        model.fit([100], [10])
    with pytest.raises(ValueError):
        model.fit([100, 100], [10, 20])
    with pytest.raises(ValueError):
        model.fit([100, 200], [10])


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    # Run directly against the project root and verify generated artifacts exist
    summary = run_pipeline(PROJECT_ROOT)
    assert summary["final_mse"] < 1e-8
    assert (PROJECT_ROOT / "results" / "regression_fit.png").exists()
    assert (PROJECT_ROOT / "results" / "loss_curve.png").exists()
    assert (PROJECT_ROOT / "results" / "training_summary.json").exists()
