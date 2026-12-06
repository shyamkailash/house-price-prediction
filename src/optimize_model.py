"""
Phase 5: Model Improvement and Optimization (Stages 1 & 2)
----------------------------------------------------------
- Stage 1: Loads the featured dataset, reproduces the exact Phase 3/4
  80:20 train-test split (random_state=42), loads the Phase 3 preprocessor
  configuration and Phase 4 baseline metrics, and verifies data integrity.
- Stage 2: Implements a reusable Pipeline factory that clones the unfitted
  Phase 3 preprocessor for each candidate model and initializes regularized
  linear models (Ridge, Lasso, ElasticNet) with reproducible parameters.
"""

from pathlib import Path
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from prepare_data import (
    FEATURED_DATA_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    load_featured_dataset,
    separate_features_and_target,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PHASE4_METRICS_PATH = PROJECT_ROOT / "reports" / "phase_4_metrics.csv"


def load_phase4_baseline(metrics_path: Path = PHASE4_METRICS_PATH) -> pd.DataFrame:
    """Load Phase 4 Linear Regression baseline metrics for comparison."""
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Phase 4 metrics file not found: {metrics_path}")
    return pd.read_csv(metrics_path)


def prepare_optimization_data(
    data_path: Path = FEATURED_DATA_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Reconstruct raw X_train, X_test, y_train, y_test using the exact Phase 3/4
    split and load the Phase 3 preprocessor configuration.
    """
    df = load_featured_dataset(data_path)
    X, y = separate_features_and_target(df)

    if "SalePrice" in X.columns or "Order" in X.columns or "PID" in X.columns:
        raise AssertionError("Target or identifier columns found in predictors X.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if len(X_train) != 2344 or len(X_test) != 586:
        raise AssertionError(
            f"Unexpected split sizes: train={len(X_train)}, test={len(X_test)}"
        )

    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")
    fitted_preprocessor = joblib.load(preprocessor_path)

    # Verify compatibility with raw X_train without touching X_test
    X_train_check = fitted_preprocessor.transform(X_train)
    if X_train_check.shape != (2344, 321):
        raise AssertionError(
            f"Expected transformed X_train shape (2344, 321), got {X_train_check.shape}"
        )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "fitted_preprocessor": fitted_preprocessor,
        "X_train_transformed_shape": X_train_check.shape,
        "X_train_transformed_type": type(X_train_check).__name__,
    }


def build_model_pipeline(
    base_preprocessor: Pipeline,
    estimator: BaseEstimator,
) -> Pipeline:
    """
    Clone an unfitted copy of the Phase 3 preprocessor and combine it with
    the given estimator in a Scikit-learn Pipeline to prevent CV leakage.
    """
    unfitted_preprocessor = clone(base_preprocessor)
    return Pipeline(
        steps=[
            ("preprocessor", unfitted_preprocessor),
            ("model", estimator),
        ]
    )


def get_regularized_linear_models(random_state: int = RANDOM_STATE) -> dict[str, BaseEstimator]:
    """Initialize baseline Ridge, Lasso, and ElasticNet regressors."""
    return {
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "Lasso": Lasso(alpha=1.0, max_iter=10000, random_state=random_state),
        "ElasticNet": ElasticNet(
            alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=random_state
        ),
    }


def main() -> None:
    """Validate Stages 1 and 2."""
    print("========== STAGE 1: DATASET & BASELINE PREPARATION ==========")
    data = prepare_optimization_data()
    baseline_df = load_phase4_baseline()

    print(f"X_train shape: {data['X_train'].shape} | y_train shape: {data['y_train'].shape}")
    print(f"X_test shape:  {data['X_test'].shape} | y_test shape:  {data['y_test'].shape}")
    print(
        f"Preprocessor compatibility verified: "
        f"{data['X_train_transformed_shape']} ({data['X_train_transformed_type']})"
    )
    print("\nPhase 4 Linear Regression baseline metrics:")
    print(baseline_df.to_string(index=False))

    print("\n========== STAGE 2: REGULARIZED LINEAR REGRESSION MODELS ==========")
    models = get_regularized_linear_models()
    pipelines = {
        name: build_model_pipeline(data["fitted_preprocessor"], estimator)
        for name, estimator in models.items()
    }

    for name, pipe in pipelines.items():
        preproc_step = pipe.named_steps["preprocessor"]
        is_fitted_clone = hasattr(
            preproc_step.named_steps["preprocessor"], "transformers_"
        )
        print(
            f"  - {name}: {pipe.named_steps['model']} | "
            f"cloned preprocessor unfitted={not is_fitted_clone}"
        )

    print("\nStages 1 & 2 validation passed.")


if __name__ == "__main__":
    main()
