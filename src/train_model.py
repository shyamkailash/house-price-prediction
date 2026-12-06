"""
Phase 4: Linear Regression Model Training (Stages 1 & 2)
--------------------------------------------------------
- Stage 1: Reuses the exact Phase 3 train-test split configuration
  (test_size=0.20, random_state=42) and loads the fitted Phase 3
  preprocessing pipeline (models/preprocessor.joblib) to transform
  X_train and X_test without data leakage.
- Stage 2: Initializes the baseline LinearRegression model separately
  from model fitting.
"""

from pathlib import Path
import joblib
import numpy as np
from scipy import sparse
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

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

    # Run Phase 3 validation checks
    validate_prepared_data(
        X_train_processed, X_test_processed, y_train, y_test, preprocessor
    )

    # Explicit Stage 1 dimension assertions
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


def _count_missing(matrix) -> int:
    """Count NaN values in a sparse or dense matrix."""
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


def main() -> None:
    """Validate Stage 1 (data preparation) and Stage 2 (model initialization)."""
    print("========== STAGE 1: TRAINING & TESTING DATA PREPARATION ==========")
    data = prepare_phase4_data()

    X_train_proc = data["X_train_processed"]
    X_test_proc = data["X_test_processed"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    print(f"Loaded preprocessor from: {PREPROCESSOR_PATH}")
    print(f"Split configuration: test_size={TEST_SIZE}, random_state={RANDOM_STATE}")
    print(f"X_train_processed shape: {X_train_proc.shape} ({type(X_train_proc).__name__})")
    print(f"X_test_processed shape:  {X_test_proc.shape} ({type(X_test_proc).__name__})")
    print(
        f"y_train shape: {y_train.shape} | unscaled range: "
        f"[${y_train.min():,.0f}, ${y_train.max():,.0f}]"
    )
    print(
        f"y_test shape:  {y_test.shape} | unscaled range: "
        f"[${y_test.min():,.0f}, ${y_test.max():,.0f}]"
    )
    print(
        f"Missing values after transformation (train / test): "
        f"{_count_missing(X_train_proc)} / {_count_missing(X_test_proc)}"
    )

    print("\n========== STAGE 2: LINEAR REGRESSION MODEL IMPLEMENTATION ==========")
    model = initialize_linear_regression()
    print(f"Initialized baseline model: {model}")
    print("Model is initialized and unfitted (ready for Stage 3 training).")


if __name__ == "__main__":
    main()
