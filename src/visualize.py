"""Visualization helpers for Task 1: Simple Linear Regression."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_regression_fit(
    x: np.ndarray,
    y: np.ndarray,
    slope: float,
    intercept: float,
    output_path: Union[str, Path],
    unseen_x: np.ndarray | None = None,
    unseen_y: np.ndarray | None = None,
) -> Path:
    """Plot observed data points, fitted regression line, and optional unseen predictions."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color="#1f77b4", s=70, label="Observed Data (Illustrative)", zorder=3)

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if unseen_x is not None and unseen_x.size > 0:
        x_min = min(x_min, float(np.min(unseen_x)))
        x_max = max(x_max, float(np.max(unseen_x)))

    line_x = np.linspace(x_min * 0.9, x_max * 1.05, 200)
    line_y = slope * line_x + intercept
    ax.plot(
        line_x,
        line_y,
        color="#d62728",
        linewidth=2.0,
        label=f"Fitted Line: y = {slope:.4f}x + {intercept:.4f}",
        zorder=2,
    )

    if unseen_x is not None and unseen_y is not None and unseen_x.size > 0:
        ax.scatter(
            unseen_x,
            unseen_y,
            color="#2ca02c",
            marker="D",
            s=75,
            label="Unseen Input Predictions",
            zorder=4,
        )

    ax.set_title("Simple Linear Regression (Gradient Descent): House Area vs. Price")
    ax.set_xlabel("House Area (sq. ft.)")
    ax.set_ylabel("House Price (lakhs)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_loss_curve(
    loss_history: Sequence[float],
    output_path: Union[str, Path],
) -> Path:
    """Plot Mean Squared Error convergence across gradient descent iterations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    iterations = np.arange(1, len(loss_history) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(iterations, loss_history, color="#1f77b4", linewidth=2.0)
    ax.set_title("Gradient Descent Convergence (MSE vs. Iteration)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
