"""
Phase 4: Linear Regression Model Training (Stages 1-7)
--------------------------------------------------------
- Stage 1: Reuses the exact Phase 3 train-test split configuration
  (test_size=0.20, random_state=42) and loads the fitted Phase 3
  preprocessing pipeline (models/preprocessor.joblib) to transform
  X_train and X_test without data leakage.
- Stage 2: Initializes the baseline LinearRegression model separately
  from model fitting.
- Stage 3: Fits LinearRegression directly on the sparse training matrix
  (X_train_processed, y_train) and verifies coefficients and intercept.
- Stage 4: Generates predictions on X_test_processed, builds a comparison
  DataFrame preserving original test indices, and validates predictions.
- Stage 5: Evaluates test performance using MAE, MSE, RMSE, and R^2 and saves
  metrics to reports/phase_4_metrics.csv.
- Stage 6: Generates Actual vs Predicted, Residual Distribution, and
  Residuals vs Predicted plots in reports/figures/.
- Stage 7: Saves the trained model to models/linear_regression_model.joblib,
  reloads it without retraining, verifies predictions match via np.allclose(),
  and saves comparison predictions to reports/predictions.csv.
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from prepare_data import (
    FEATURED_DATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    load_featured_dataset,
    separate_features_and_target,
    validate_prepared_data,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "linear_regression_model.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "phase_4_metrics.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "predictions.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def load_saved_preprocessor(preprocessor_path: Path = PREPROCESSOR_PATH):
    """Load the fitted Phase 3 preprocessing pipeline from disk."""
    if not preprocessor_path.is_file():
        raise FileNotFoundError(
            f"Saved preprocessor not found at {preprocessor_path}. "
            "Run src/prepare_data.py first."
        )
    return joblib.load(preprocessor_path)


def prepare_phase4_data(
    data_path: Path = FEATURED_DATA_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Reproduce the Phase 3 train-test split and transform predictors using
    the saved Phase 3 preprocessor (no refitting on test data).
    """
    df = load_featured_dataset(data_path)
    X, y = separate_features_and_target(df)

    # Split before transforming to mirror Phase 3 identically
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = load_saved_preprocessor(preprocessor_path)

    # Transform using the already-fitted Phase 3 preprocessor
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    validate_prepared_data(
        X_train_processed, X_test_processed, y_train, y_test, preprocessor
    )

    if X_train_processed.shape != (2344, 321):
        raise AssertionError(
            f"Expected X_train_processed shape (2344, 321), got {X_train_processed.shape}"
        )
    if X_test_processed.shape != (586, 321):
        raise AssertionError(
            f"Expected X_test_processed shape (586, 321), got {X_test_processed.shape}"
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
    }


def initialize_linear_regression() -> LinearRegression:
    """Initialize and return an unfitted Scikit-learn LinearRegression model."""
    return LinearRegression()


def train_linear_regression(
    model: LinearRegression,
    X_train_processed,
    y_train: pd.Series,
) -> LinearRegression:
    """
    Fit the LinearRegression model on processed training data (supports sparse
    matrices directly without dense conversion) and verify fitted state.
    """
    if X_train_processed.shape[0] != len(y_train):
        raise ValueError("Mismatch between X_train_processed rows and y_train length.")

    model.fit(X_train_processed, y_train)
    check_is_fitted(model, attributes=["coef_", "intercept_"])

    if len(model.coef_) != X_train_processed.shape[1]:
        raise AssertionError(
            f"Expected {X_train_processed.shape[1]} coefficients, got {len(model.coef_)}"
        )
    if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_):
        raise ValueError("Model coefficients or intercept contain non-finite values.")

    return model


def generate_predictions(
    model: LinearRegression,
    X_test_processed,
    y_test: pd.Series,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Generate predictions on processed test data, validate finiteness and
    counts, and build a comparison DataFrame preserving original test indices.
    """
    check_is_fitted(model, attributes=["coef_", "intercept_"])
    y_pred = model.predict(X_test_processed)

    if len(y_pred) != len(y_test):
        raise AssertionError(
            f"Prediction count ({len(y_pred)}) != actual count ({len(y_test)})."
        )
    if np.isnan(y_pred).any():
        raise ValueError("Predictions contain missing (NaN) values.")
    if not np.issubdtype(y_pred.dtype, np.number) or not np.isfinite(y_pred).all():
        raise ValueError("Predictions must be numeric and finite.")

    prediction_error = y_test - y_pred
    comparison_df = pd.DataFrame(
        {
            "Actual SalePrice": y_test,
            "Predicted SalePrice": y_pred,
            "Prediction Error": prediction_error,
            "Absolute Error": prediction_error.abs(),
        },
        index=y_test.index,
    )

    return y_pred, comparison_df


def evaluate_model(
    y_test: pd.Series,
    y_pred: np.ndarray,
    metrics_path: Path = METRICS_PATH,
) -> pd.DataFrame:
    """
    Compute MAE, MSE, RMSE, and R^2 on test predictions and save to CSV.
    """
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    metrics_df = pd.DataFrame(
        [
            {"Metric": "MAE", "Value": round(mae, 4), "Interpretation": "Lower is better (USD)"},
            {"Metric": "MSE", "Value": round(mse, 4), "Interpretation": "Lower is better (USD^2)"},
            {"Metric": "RMSE", "Value": round(rmse, 4), "Interpretation": "Lower is better (USD)"},
            {"Metric": "R2", "Value": round(r2, 6), "Interpretation": "Higher is better (max 1.0)"},
        ]
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)

    return metrics_df


def create_evaluation_plots(
    comparison_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """
    Generate and save Actual vs Predicted, Residual Distribution, and
    Residuals vs Predicted plots in reports/figures/.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    actual = comparison_df["Actual SalePrice"]
    predicted = comparison_df["Predicted SalePrice"]
    residuals = comparison_df["Prediction Error"]

    saved_paths: list[Path] = []

    # 1. Actual vs Predicted Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predicted, alpha=0.6, edgecolors="k", linewidth=0.3, label="Test Observations")
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Prediction (y = x)")
    ax.set_title("Actual vs Predicted SalePrice (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Actual SalePrice ($)")
    ax.set_ylabel("Predicted SalePrice ($)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    actual_vs_pred_path = figures_dir / "actual_vs_predicted.png"
    fig.savefig(actual_vs_pred_path, dpi=300)
    plt.close(fig)
    saved_paths.append(actual_vs_pred_path)

    # 2. Residual Distribution Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(residuals, bins=40, kde=True, ax=ax, color="steelblue", label="Residuals")
    ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Zero Residual (0)")
    ax.set_title("Residual Distribution (Actual - Predicted SalePrice)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Residual ($)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    residual_dist_path = figures_dir / "residual_distribution.png"
    fig.savefig(residual_dist_path, dpi=300)
    plt.close(fig)
    saved_paths.append(residual_dist_path)

    # 3. Residuals vs Predicted Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(predicted, residuals, alpha=0.6, edgecolors="k", linewidth=0.3, label="Residuals")
    ax.axhline(0, color="red", linestyle="--", linewidth=2, label="Zero Residual Line (y = 0)")
    ax.set_title("Residuals vs Predicted SalePrice (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted SalePrice ($)")
    ax.set_ylabel("Residual (Actual - Predicted) ($)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    residuals_vs_pred_path = figures_dir / "residuals_vs_predicted.png"
    fig.savefig(residuals_vs_pred_path, dpi=300)
    plt.close(fig)
    saved_paths.append(residuals_vs_pred_path)

    return saved_paths


def save_and_validate_model(
    model: LinearRegression,
    X_test_processed,
    y_pred_original: np.ndarray,
    comparison_df: pd.DataFrame,
    model_path: Path = MODEL_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
) -> float:
    """
    Save the trained model to disk, reload it without retraining, verify
    predictions match via np.allclose(), and save comparison predictions CSV.
    """
    if model_path.resolve() == preprocessor_path.resolve():
        raise ValueError("Model path must be separate from preprocessor path.")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    if not model_path.is_file() or not preprocessor_path.is_file():
        raise FileNotFoundError("Both model and preprocessor files must exist on disk.")

    # Reload model without retraining
    reloaded_model = joblib.load(model_path)
    check_is_fitted(reloaded_model, attributes=["coef_", "intercept_"])

    y_pred_reloaded = reloaded_model.predict(X_test_processed)
    if not np.allclose(y_pred_original, y_pred_reloaded, rtol=1e-9, atol=1e-9):
        raise AssertionError("Reloaded model predictions do not match original predictions.")

    max_diff = float(np.max(np.abs(y_pred_original - y_pred_reloaded)))

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(predictions_path, index_label="Dataset_Index")

    return max_diff


def _count_missing(matrix) -> int:
    """Count NaN values in a sparse or dense matrix."""
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


def main() -> None:
    """Execute and validate Stages 1-7."""
    print("========== STAGE 1: TRAINING & TESTING DATA PREPARATION ==========")
    data = prepare_phase4_data()
    X_train_proc = data["X_train_processed"]
    X_test_proc = data["X_test_processed"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    print(f"X_train_processed shape: {X_train_proc.shape} ({type(X_train_proc).__name__})")
    print(f"X_test_processed shape:  {X_test_proc.shape} ({type(X_test_proc).__name__})")
    print(
        f"Missing values (train / test): "
        f"{_count_missing(X_train_proc)} / {_count_missing(X_test_proc)}"
    )

    print("\n========== STAGE 2 & 3: INITIALIZATION & MODEL TRAINING ==========")
    model = initialize_linear_regression()
    model = train_linear_regression(model, X_train_proc, y_train)
    print(f"Trained model: {model} on {X_train_proc.shape[0]} samples, {X_train_proc.shape[1]} features")
    print(f"Intercept: {model.intercept_:,.2f}")

    print("\n========== STAGE 4: PREDICTION ==========")
    y_pred, comparison_df = generate_predictions(model, X_test_proc, y_test)
    print(f"Predictions count: {len(y_pred)} | Actual values count: {len(y_test)}")

    print("\n========== STAGE 5: MODEL EVALUATION ==========")
    metrics_df = evaluate_model(y_test, y_pred)
    print(metrics_df.to_string(index=False))
    print(f"Metrics saved to: {METRICS_PATH}")

    print("\n========== STAGE 6: VISUALIZATION ==========")
    saved_plots = create_evaluation_plots(comparison_df)
    for plot_path in saved_plots:
        print(f"Saved plot: {plot_path} (exists={plot_path.is_file()})")

    print("\n========== STAGE 7: MODEL SAVING & RELOAD VALIDATION ==========")
    max_diff = save_and_validate_model(model, X_test_proc, y_pred, comparison_df)
    print(f"Saved model:        {MODEL_PATH} (exists={MODEL_PATH.is_file()})")
    print(f"Saved preprocessor: {PREPROCESSOR_PATH} (exists={PREPROCESSOR_PATH.is_file()})")
    print(f"Reloaded predictions match original (np.allclose): True (max diff={max_diff:.2e})")
    print(f"Saved predictions CSV: {PREDICTIONS_PATH} (rows={len(comparison_df)})")
    print("\nResidual summary (Actual - Predicted):")
    print(comparison_df["Prediction Error"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
