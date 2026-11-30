"""Main execution script for Task 1: Mathematical Simple Linear Regression.

Preserves and extends the initial house-area and house-price example by
implementing gradient descent from scratch using NumPy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from linear_regression import (
    SimpleLinearRegressionGD,
    load_house_price_dataset,
    predict_linear,
)
from visualize import plot_loss_curve, plot_regression_fit


def run_pipeline(project_root: Path | None = None) -> dict:
    """Load data, train mathematical linear regression via GD, evaluate, and save plots."""
    root = project_root or Path(__file__).resolve().parent.parent
    data_path = root / "data" / "house_prices.csv"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load and inspect dataset (illustrative observations)
    house_areas, house_prices = load_house_price_dataset(data_path)
    print("=== Task 1: Mathematical Simple Linear Regression ===")
    print("Note: The 5 observations are illustrative examples, not real-world market data.")
    print(f"Loaded {house_areas.size} observations from {data_path.relative_to(root)}")
    print(f"House Areas (sq. ft.): {house_areas.tolist()}")
    print(f"House Prices (lakhs):  {house_prices.tolist()}")
    print(
        f"Area Summary -> min: {house_areas.min():.1f}, max: {house_areas.max():.1f}, "
        f"mean: {house_areas.mean():.1f}, std: {house_areas.std():.2f}"
    )

    # Baseline comparison with the initial manual parameters from starter code
    baseline_m, baseline_c = 0.06, 5.0
    baseline_preds = predict_linear(house_areas, baseline_m, baseline_c)
    baseline_mse = float(np.mean((house_prices - baseline_preds) ** 2))
    print(
        f"\nInitial starter guess (m={baseline_m}, c={baseline_c}) -> "
        f"Training MSE: {baseline_mse:.4f}"
    )

    # 2. Train model mathematically using Gradient Descent
    model = SimpleLinearRegressionGD(
        learning_rate=0.05,
        n_iterations=1000,
        tolerance=1e-12,
        scale_features=True,
    )
    model.fit(house_areas, house_prices)

    print("\n=== Training Summary ===")
    print(f"Iterations completed: {len(model.loss_history_)}")
    print(f"Learned Slope (m):    {model.slope_:.8f}")
    print(f"Learned Intercept (c):{model.intercept_:.8f}")
    print(f"Initial MSE (iter 1): {model.loss_history_[0]:.6f}")
    print(f"Final MSE:            {model.loss_history_[-1]:.12e}")

    # 3. Evaluate predictions on observed data
    metrics = model.evaluate(house_areas, house_prices)
    train_preds = model.predict(house_areas)
    print("\n=== Observed Data Evaluation ===")
    for area, actual, pred in zip(house_areas, house_prices, train_preds):
        print(f"  Area: {area:6.1f} | Actual: {actual:5.1f} | Predicted: {pred:8.4f}")
    print(
        f"Metrics -> MSE: {metrics['mse']:.12e}, RMSE: {metrics['rmse']:.12e}, "
        f"MAE: {metrics['mae']:.12e}, R2: {metrics['r2']:.12f}"
    )

    # 4. Predict on unseen input values
    unseen_areas = np.array([650.0, 1000.0, 1350.0, 1800.0])
    unseen_preds = model.predict(unseen_areas)
    print("\n=== Unseen Input Predictions (Illustrative Extrapolation/Interpolation) ===")
    unseen_records = []
    for area, pred in zip(unseen_areas, unseen_preds):
        print(f"  House Area: {area:6.1f} sq. ft. -> Predicted Price: {pred:7.3f} lakhs")
        unseen_records.append({"area_sqft": float(area), "predicted_price_lakhs": float(pred)})

    # 5. Generate visualizations
    fit_plot = plot_regression_fit(
        house_areas,
        house_prices,
        model.slope_,
        model.intercept_,
        results_dir / "regression_fit.png",
        unseen_x=unseen_areas,
        unseen_y=unseen_preds,
    )
    loss_plot = plot_loss_curve(model.loss_history_, results_dir / "loss_curve.png")

    summary = {
        "n_observations": int(house_areas.size),
        "iterations_run": len(model.loss_history_),
        "learning_rate": model.learning_rate,
        "learned_slope": model.slope_,
        "learned_intercept": model.intercept_,
        "initial_mse": model.loss_history_[0],
        "final_mse": metrics["mse"],
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "baseline_mse": baseline_mse,
        "unseen_predictions": unseen_records,
        "plots": [fit_plot.name, loss_plot.name],
    }
    summary_path = results_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved plots and summary to {results_dir.relative_to(root)}")
    return summary


if __name__ == "__main__":
    run_pipeline()
