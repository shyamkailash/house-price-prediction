"""
Phase 4: Linear Regression Model Training (Stages 1-4)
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
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LinearRegression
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


def _count_missing(matrix) -> int:
    """Count NaN values in a sparse or dense matrix."""
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


def main() -> None:
    """Execute and validate Stages 1-4."""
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

    print("\n========== STAGE 2: LINEAR REGRESSION MODEL IMPLEMENTATION ==========")
    model = initialize_linear_regression()
    print(f"Initialized model: {model}")

    print("\n========== STAGE 3: MODEL TRAINING ==========")
    model = train_linear_regression(model, X_train_proc, y_train)
    print("Model fitted successfully on training data only.")
    print(f"Training samples:  {X_train_proc.shape[0]}")
    print(f"Training features: {X_train_proc.shape[1]}")
    print(f"Intercept: {model.intercept_:,.2f}")
    print(
        f"Coefficients shape: {model.coef_.shape} | "
        f"min: {model.coef_.min():,.2f}, max: {model.coef_.max():,.2f}"
    )

    print("\n========== STAGE 4: PREDICTION ==========")
    y_pred, comparison_df = generate_predictions(model, X_test_proc, y_test)
    print(f"Predictions count: {len(y_pred)} | Actual values count: {len(y_test)}")
    print(f"Missing predictions: {int(np.isnan(y_pred).sum())} | All finite: {bool(np.isfinite(y_pred).all())}")
    print("\nFirst 10 test predictions (preserving original dataset index):")
    print(comparison_df.head(10).round(2).to_string())


if __name__ == "__main__":
    main()
