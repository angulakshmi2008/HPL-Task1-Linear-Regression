# Task 1 — Mathematical Simple Linear Regression

## 1. Internship Task Objective
Implement Simple Linear Regression mathematically from scratch using Python and NumPy (without using `scikit-learn` or any pre-built regression training library), train it with batch gradient descent, evaluate its convergence and error, demonstrate predictions on unseen inputs, and visualize the fitted regression line.

## 2. Problem Statement
Given paired observations of house area (in square feet) and house price (in lakhs), model the linear relationship:

$$\hat{y} = m x + c$$

where $x$ is the house area, $\hat{y}$ is the predicted price, $m$ is the slope (price per square foot), and $c$ is the y-intercept.

> **Important Note on the Dataset:** The 5-point dataset (`[500, 800, 1000, 1200, 1500]` sq. ft. and `[25, 40, 50, 60, 75]` lakhs) is an **illustrative toy dataset** created for demonstrating the mathematics of gradient descent—not real-world housing market records. Zero residual error on these 5 collinear points does **not** imply perfect real-world generalization.

## 3. Technologies Used
- **Python 3.13**
- **NumPy** — vectorized numerical computations and gradient updates
- **Matplotlib** — visualization of the fitted line and MSE convergence curve
- **Pytest** — automated unit and integration tests

## 4. Dataset Information and Source
- **File:** `data/house_prices.csv`
- **Source:** Preserved illustrative example from starter `src/main.py`
- **Observations:** 5 rows, 2 numeric columns:
  - `area_sqft`: `[500, 800, 1000, 1200, 1500]`
  - `price_lakhs`: `[25, 40, 50, 60, 75]`

## 5. Project Structure
```text
Task1_Linear_Regression/
├── data/
│   └── house_prices.csv          # Illustrative 5-observation dataset
├── results/
│   ├── loss_curve.png            # MSE vs. iteration plot
│   ├── regression_fit.png        # Observed points, fitted line, unseen predictions
│   └── training_summary.json     # Saved metrics and learned parameters
├── src/
│   ├── linear_regression.py      # Mathematical GD implementation, metrics, CSV loader
│   ├── visualize.py              # Plotting helpers
│   └── main.py                   # End-to-end training, evaluation, and prediction script
├── tests/
│   └── test_linear_regression.py # Automated test suite (6 tests)
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Installation Instructions
From the `Task1_Linear_Regression` project root:

```powershell
# Activate the existing virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Install dependencies (if not already installed)
pip install -r requirements.txt
```

## 7. Execution Instructions
Run the end-to-end training, evaluation, and plotting pipeline from the project root:

```powershell
python src\main.py
```

Run the automated test suite:

```powershell
pytest -v
```

## 8. Methodology & Mathematical Concepts

### Linear Equation & Prediction
For each observation $x_i$:
$$\hat{y}_i = m x_i + c$$

### Cost Function: Mean Squared Error (MSE)
$$\text{MSE}(m, c) = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \frac{1}{n} \sum_{i=1}^{n} (m x_i + c - y_i)^2$$

### Gradients (Partial Derivatives)
Taking partial derivatives of MSE with respect to $m$ and $c$:
$$\frac{\partial \text{MSE}}{\partial m} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) x_i$$
$$\frac{\partial \text{MSE}}{\partial c} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)$$

### Iterative Parameter Update Rule
At each iteration $t$, with learning rate $\alpha$:
$$m := m - \alpha \frac{\partial \text{MSE}}{\partial m}, \qquad c := c - \alpha \frac{\partial \text{MSE}}{\partial c}$$

### Why Feature Scaling Is Used During Gradient Descent
Because `area_sqft` spans `500–1500` while the bias term corresponds to `1`, raw gradient descent has an ill-conditioned loss surface (a very steep valley along $m$ and flat along $c$). We standardize $x$ internally using $z = (x - \mu_x) / \sigma_x$, run gradient descent stably with $\alpha = 0.05$, and then map the learned parameters back to original units exactly:
$$m = \frac{m_z}{\sigma_x}, \qquad c = c_z - \frac{m_z \mu_x}{\sigma_x}$$

## 9. Model Explanation
`SimpleLinearRegressionGD` (in `src/linear_regression.py`) initializes $(m_z, c_z) = (0, 0)$, computes gradients analytically at every step, tracks MSE and parameter history, and stops early once the change in MSE falls below `tolerance = 1e-12` (or after `n_iterations = 1000`).

## 10. Actual Results and Metrics
Observed output from running `python src\main.py`:

| Metric / Parameter | Starter Guess (`m=0.06, c=5`) | Trained GD Model |
|---|---:|---:|
| Learned Slope ($m$) | 0.06 | `0.05000000` |
| Learned Intercept ($c$) | 5.0 | `0.00000000` |
| Iterations Run | — | `162` |
| Initial MSE (iter 1) | — | `2259.900000` |
| Final MSE | `236.6000` | `4.170396e-12` |
| RMSE | — | `2.042155e-06` |
| MAE | — | `1.933110e-06` |
| $R^2$ | — | `1.000000000000` |

### Example Predictions on Unseen Inputs
- `650.0` sq. ft. → `32.500` lakhs
- `1000.0` sq. ft. → `50.000` lakhs
- `1350.0` sq. ft. → `67.500` lakhs
- `1800.0` sq. ft. → `90.000` lakhs

## 11. Visual Results
Running `python src\main.py` generates:
- `results/regression_fit.png` — scatter plot of observed points, fitted line, and unseen predictions
- `results/loss_curve.png` — MSE convergence curve over 162 iterations

## 12. Limitations
1. **Illustrative sample size ($n = 5$):** Five perfectly collinear points do not capture real-world housing variance (location, age, amenities, noise).
2. **Single feature:** Models price strictly as a linear function of area alone.
3. **Extrapolation risk:** Predictions far outside `[500, 1500]` sq. ft. assume linearity holds indefinitely.

## 13. Future Improvements
- Extend to multivariate linear regression using matrix/vectorized gradient descent on real housing datasets.
- Add train/test split evaluation and L2 (Ridge) regularization for multi-feature datasets.

## 14. Troubleshooting
- **`ModuleNotFoundError: No module named 'matplotlib'`**: Ensure you activated `.\venv\Scripts\Activate.ps1` and ran `pip install -r requirements.txt`.
- **Running from a subdirectory fails**: Always run commands from `Task1_Linear_Regression/` root so relative paths (`data/house_prices.csv`, `results/`) resolve cleanly.
