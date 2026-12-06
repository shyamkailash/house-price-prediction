# Phase 4 Report – Linear Regression Model Training and Evaluation

## 1. Project Overview

The **House Price Prediction System** predicts residential sale prices (`SalePrice`) on the Ames Housing Dataset using Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Joblib. Following dataset collection (Phase 1), cleaning and EDA (Phase 2), and feature engineering/preprocessing (Phase 3), Phase 4 implements, trains, evaluates, and persists a baseline **Linear Regression** model.

> **Scope Note:** This is a baseline regression model built for educational and experimental evaluation, **not** a production-ready real estate valuation system. It has not undergone clinical, financial, or commercial validation.

---

## 2. Phase 4 Objectives

1. Reproduce the exact Phase 3 train-test split and load the saved Phase 3 preprocessing pipeline (`models/preprocessor.joblib`) without data leakage.
2. Implement and initialize a baseline `LinearRegression` model (`sklearn.linear_model.LinearRegression`).
3. Train the model exclusively on the processed sparse training set (`X_train_processed`, `y_train`).
4. Generate and validate predictions on the held-out test set (`X_test_processed`).
5. Evaluate test performance using MAE, MSE, RMSE, and $R^2$.
6. Visualize actual vs. predicted prices and residual behavior.
7. Save the trained model (`models/linear_regression_model.joblib`) and validate reload consistency using `np.allclose()`.
8. Document all procedures, measured results, challenges, and limitations.

---

## 3. Dataset Information

- **Source file:** `data/processed/ames_housing_featured.csv`
- **Total records:** 2,930
- **Predictor features before encoding:** 85 (42 numerical, 43 categorical; `Order` and `PID` excluded)
- **Target variable:** `SalePrice` (kept unscaled in USD; range `$12,789`–`$755,000` in train, `$44,000`–`$625,000` in test)
- **Encoded features after preprocessing:** 321 (`scipy.sparse.csr_matrix`, 0 missing values)

---

## 4. Training and Testing Configuration

- **Train-test split:** `test_size=0.20`, `random_state=42` (identical to Phase 3)
- **Training set:** 2,344 records (80.0%) × 321 encoded features
- **Testing set:** 586 records (20.0%) × 321 encoded features
- **Preprocessing:** Loaded from `models/preprocessor.joblib` (`ColumnTransformer` with median imputation + `StandardScaler` for numericals; constant `"None"` / `most_frequent` imputation + `OneHotEncoder(handle_unknown="ignore", sparse_output=True)` for categoricals). No refitting was performed on test data.

---

## 5. Linear Regression Algorithm Explanation

Ordinary Least Squares (OLS) `LinearRegression` models the target `SalePrice` as a linear combination of the 321 preprocessed predictor features plus an intercept term:

$$\hat{y} = \beta_0 + \sum_{j=1}^{321} \beta_j x_j$$

The parameters $(\beta_0, \beta_1, \dots, \beta_{321})$ are estimated by minimizing the residual sum of squares on the training data. Scikit-learn's `LinearRegression` natively supports sparse `csr_matrix` inputs, avoiding unnecessary dense array conversion.

---

## 6. Model Training Procedure

Implemented in `src/train_model.py`:
- `initialize_linear_regression()` instantiates `LinearRegression()` separately from fitting.
- `train_linear_regression()` calls `model.fit(X_train_processed, y_train)` on the 2,344 × 321 sparse training matrix and verifies `coef_` and `intercept_` via `check_is_fitted`.
- **Observed fitted parameters:**
  - Intercept: `-8,481.79`
  - Coefficients shape: `(321,)` (range: `-618,930.50` to `130,813.64`; all finite)

---

## 7. Prediction Procedure

- `generate_predictions()` runs `model.predict(X_test_processed)` on the 586 held-out test records.
- Verified 586 predictions matching 586 actual `SalePrice` values, with 0 `NaN` values and all values numeric and finite.
- Predictions and errors were saved to `reports/predictions.csv` while preserving the original dataset indices.

---

## 8. MAE, MSE, RMSE, and $R^2$ Results

Evaluated strictly on the 586 test records and saved to `reports/phase_4_metrics.csv`:

| Metric | Measured Value | Interpretation |
|---|---:|---|
| **MAE** | `$15,652.70` | Lower is better (average absolute error in USD) |
| **MSE** | `819,695,882.72` | Lower is better (squared error in $\text{USD}^2$) |
| **RMSE** | `$28,630.33` | Lower is better (root mean squared error in USD) |
| **$R^2$ Score** | `0.897762` | Higher is better (~89.78% of variance explained) |

---

## 9. Actual vs Predicted Analysis

- **Figure:** `reports/figures/actual_vs_predicted.png`
- Most test observations cluster closely along the ideal $y = x$ reference line across low- and mid-priced homes (`$100,000`–`$350,000`).
- Larger deviations appear on extreme high-value homes and unusual partial-sale records (such as the large Edwards `Partial` sales documented in Phase 3), where linear extrapolation overpredicts or underpredicts the actual transaction price.

---

## 10. Residual Analysis

- **Figures:**
  - `reports/figures/residual_distribution.png`
  - `reports/figures/residuals_vs_predicted.png`
- **Measured residual statistics (`Actual - Predicted`, $n = 586$):**
  - Mean: `$828.33` (near zero, indicating minimal overall bias)
  - Median (50%): `$328.41`
  - IQR (25% to 75%): `-$9,843.32` to `$10,126.00`
  - Standard deviation: `$28,642.80`
  - Min / Max: `-$408,485.47` / `$157,636.64`
- The residual distribution is centered near zero and roughly bell-shaped for typical homes, with a heavy left tail driven by extreme outlier predictions (consistent with RMSE `$28,630.33` being notably larger than MAE `$15,652.70`).

---

## 11. Model Saving and Reload Validation

- Trained model saved to `models/linear_regression_model.joblib` (kept separate from `models/preprocessor.joblib`).
- Reloaded via `joblib.load()` without retraining and used to predict on `X_test_processed`.
- Verified with `np.allclose(y_pred_original, y_pred_reloaded, rtol=1e-9, atol=1e-9)` → **`True`** (maximum absolute difference: `0.00e+00`).
- Comparison predictions saved to `reports/predictions.csv` (586 rows).

---

## 12. Challenges Encountered

1. **High-dimensional one-hot encoded space (321 features):** Unregularized OLS produced large coefficient magnitudes (`-618,930.50` to `130,813.64`) due to collinearity among one-hot encoded categories and engineered/original features (e.g., `Total SF` alongside `Gr Liv Area` and `Total Bsmt SF`).
2. **Extreme outlier sensitivity:** Large `Partial` sales and luxury homes create high squared errors, inflating RMSE relative to MAE (`$28,630.33` vs. `$15,652.70`) and producing a minimum residual of `-$408,485.47`.

---

## 13. Limitations

1. **Unregularized linear model:** Ordinary `LinearRegression` lacks L1/L2 regularization to stabilize correlated features or rare one-hot categories.
2. **Linearity and homoscedasticity assumptions:** House prices exhibit non-linear relationships and heteroscedastic variance at higher price tiers.
3. **Target distribution:** `SalePrice` was modeled directly in raw USD rather than log-transformed, increasing sensitivity to high-price outliers.
4. **Baseline status:** This model is a Phase 4 baseline and is not validated for commercial, financial, or automated appraisal use.

---

## 14. Conclusion

Phase 4 successfully trained, evaluated, visualized, and persisted a baseline `LinearRegression` model on the Ames Housing dataset (`R² = 0.897762`, `MAE = $15,652.70`, `RMSE = $28,630.33` on 586 test records) with zero data leakage and verified Joblib persistence.

---

## 15. Next-Phase Recommendations

1. Evaluate regularized linear models (**Ridge**, **Lasso**, **ElasticNet**) to address multicollinearity across the 321 encoded features.
2. Compare against non-linear ensemble models (**Random Forest**, **Gradient Boosting**) and test `log1p(SalePrice)` target transformation.
3. Perform cross-validation on the training set and analyze the impact of the Phase 3 flagged `Partial` sale outliers before building any user-facing application in Phase 5.
