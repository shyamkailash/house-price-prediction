"""
Phase 5: Model Improvement and Optimization (Stages 1-4)
----------------------------------------------------------
- Stage 1: Loads the featured dataset, reproduces the exact Phase 3/4
  80:20 train-test split (random_state=42), loads the Phase 3 preprocessor
  configuration and Phase 4 baseline metrics, and verifies data integrity.
- Stage 2: Implements a reusable Pipeline factory that clones the unfitted
  Phase 3 preprocessor for each candidate model and initializes regularized
  linear models (Ridge, Lasso, ElasticNet).
- Stage 3: Adds tree-based ensemble models (RandomForestRegressor and
  ExtraTreesRegressor) to the pipeline factory.
- Stage 4: Runs 5-fold cross-validation (KFold shuffle=True, random_state=42)
  on raw X_train and y_train so preprocessing is fit inside each fold,
  and saves comparison results to reports/phase_5_cv_results.csv.
"""

from pathlib import Path
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold, cross_validate, train_test_split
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
CV_RESULTS_PATH = PROJECT_ROOT / "reports" / "phase_5_cv_results.csv"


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


def get_regularized_linear_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Initialize baseline Ridge, Lasso, and ElasticNet regressors."""
    return {
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "Lasso": Lasso(alpha=1.0, max_iter=10000, random_state=random_state),
        "ElasticNet": ElasticNet(
            alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=random_state
        ),
    }


def get_tree_based_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Initialize baseline Random Forest and Extra Trees regressors."""
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def get_candidate_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Return all five Phase 5 candidate estimators."""
    candidates = {}
    candidates.update(get_regularized_linear_models(random_state=random_state))
    candidates.update(get_tree_based_models(random_state=random_state))
    return candidates


def run_cross_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base_preprocessor: Pipeline,
    candidates: dict[str, BaseEstimator],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    results_path: Path = CV_RESULTS_PATH,
) -> pd.DataFrame:
    """
    Evaluate candidate pipelines using 5-fold CV on raw X_train and y_train
    so preprocessing is fitted independently inside each fold.
    """
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    rows = []
    for name, estimator in candidates.items():
        pipeline = build_model_pipeline(base_preprocessor, estimator)
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        mae_scores = -cv_out["test_mae"]
        rmse_scores = -cv_out["test_rmse"]
        r2_scores = cv_out["test_r2"]

        if len(mae_scores) != n_splits or len(rmse_scores) != n_splits or len(r2_scores) != n_splits:
            raise AssertionError(f"Expected {n_splits} folds for {name}.")
        if (
            not np.isfinite(mae_scores).all()
            or not np.isfinite(rmse_scores).all()
            or not np.isfinite(r2_scores).all()
        ):
            raise ValueError(f"Non-finite CV metric detected for {name}.")

        rows.append(
            {
                "Model": name,
                "Folds": n_splits,
                "MAE_Mean": round(float(np.mean(mae_scores)), 4),
                "MAE_Std": round(float(np.std(mae_scores)), 4),
                "RMSE_Mean": round(float(np.mean(rmse_scores)), 4),
                "RMSE_Std": round(float(np.std(rmse_scores)), 4),
                "R2_Mean": round(float(np.mean(r2_scores)), 6),
                "R2_Std": round(float(np.std(r2_scores)), 6),
            }
        )

    cv_df = pd.DataFrame(rows).sort_values(by="RMSE_Mean", ascending=True).reset_index(drop=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(results_path, index=False)
    return cv_df


def main() -> None:
    """Validate Stages 1-4."""
    print("========== STAGE 1: DATASET & BASELINE PREPARATION ==========")
    data = prepare_optimization_data()
    print(f"X_train shape: {data['X_train'].shape} | y_train shape: {data['y_train'].shape}")
    print(f"X_test shape:  {data['X_test'].shape} | y_test shape:  {data['y_test'].shape}")

    print("\n========== STAGES 2 & 3: CANDIDATE MODELS ==========")
    candidates = get_candidate_models()
    for name, estimator in candidates.items():
        pipe = build_model_pipeline(data["fitted_preprocessor"], estimator)
        print(f"  - {name}: {pipe.named_steps['model']}")

    print("\n========== STAGE 4: 5-FOLD CROSS-VALIDATION (TRAINING SET ONLY) ==========")
    cv_df = run_cross_validation(
        data["X_train"],
        data["y_train"],
        data["fitted_preprocessor"],
        candidates,
    )
    print(cv_df.to_string(index=False))
    print(f"\nCV results saved to: {CV_RESULTS_PATH}")


if __name__ == "__main__":
    main()
