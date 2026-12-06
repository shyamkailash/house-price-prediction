"""
Phase 5: Model Improvement and Optimization (Stages 1-6)
----------------------------------------------------------
- Stage 1: Reproduces exact Phase 3/4 80:20 split and loads preprocessor.
- Stage 2: Initializes regularized linear models (Ridge, Lasso, ElasticNet).
- Stage 3: Initializes tree-based models (RandomForest, ExtraTrees).
- Stage 4: Runs 5-fold CV on raw X_train and saves reports/phase_5_cv_results.csv.
- Stage 5: Tunes top 3 candidates (ExtraTrees, RandomForest, Lasso) via
  RandomizedSearchCV / GridSearchCV on X_train only and saves
  reports/phase_5_tuning_results.csv.
- Stage 6: Selects the best CV model, fits on all 2,344 training samples,
  evaluates once on the 586 untouched test samples, compares against Phase 4,
  and saves reports/phase_5_metrics.csv and reports/phase_5_predictions.csv.
"""

from pathlib import Path
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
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
TUNING_RESULTS_PATH = PROJECT_ROOT / "reports" / "phase_5_tuning_results.csv"
FINAL_METRICS_PATH = PROJECT_ROOT / "reports" / "phase_5_metrics.csv"
FINAL_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "phase_5_predictions.csv"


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


def run_hyperparameter_optimization(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base_preprocessor: Pipeline,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    tuning_path: Path = TUNING_RESULTS_PATH,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """
    Tune the top 3 candidates (ExtraTrees, RandomForest, Lasso) using 5-fold
    CV on X_train only. Lasso uses larger alphas + higher max_iter + tol=1e-3
    to ensure convergence on unscaled USD targets.
    """
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    search_configs = {
        "ExtraTrees": {
            "estimator": ExtraTreesRegressor(random_state=random_state, n_jobs=-1),
            "search_type": "randomized",
            "n_iter": 12,
            "params": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [None, 20, 30, 40],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 0.8, 1.0],
            },
        },
        "RandomForest": {
            "estimator": RandomForestRegressor(random_state=random_state, n_jobs=-1),
            "search_type": "randomized",
            "n_iter": 12,
            "params": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [None, 20, 30, 40],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 0.8, 1.0],
            },
        },
        "Lasso": {
            "estimator": Lasso(max_iter=50000, tol=1e-3, random_state=random_state),
            "search_type": "grid",
            "params": {
                "model__alpha": [10.0, 50.0, 100.0, 200.0, 500.0],
            },
        },
    }

    tuning_rows = []
    best_pipelines: dict[str, Pipeline] = {}

    for name, cfg in search_configs.items():
        pipe = build_model_pipeline(base_preprocessor, cfg["estimator"])

        if cfg["search_type"] == "grid":
            search = GridSearchCV(
                estimator=pipe,
                param_grid=cfg["params"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                refit=True,
                n_jobs=1,
            )
        else:
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=cfg["params"],
                n_iter=cfg["n_iter"],
                cv=cv,
                scoring="neg_root_mean_squared_error",
                refit=True,
                random_state=random_state,
                n_jobs=1,
            )

        search.fit(X_train, y_train)
        best_idx = search.best_index_
        best_rmse = -float(search.best_score_)
        rmse_std = float(search.cv_results_["std_test_score"][best_idx])

        tuning_rows.append(
            {
                "Model": name,
                "Search_Method": search.__class__.__name__,
                "Best_CV_RMSE": round(best_rmse, 4),
                "Best_CV_RMSE_Std": round(rmse_std, 4),
                "Best_Params": json.dumps(search.best_params_),
            }
        )
        best_pipelines[name] = search.best_estimator_

    tuning_df = (
        pd.DataFrame(tuning_rows)
        .sort_values(by="Best_CV_RMSE", ascending=True)
        .reset_index(drop=True)
    )
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(tuning_path, index=False)

    return tuning_df, best_pipelines


def evaluate_final_model(
    best_name: str,
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_df: pd.DataFrame,
    metrics_path: Path = FINAL_METRICS_PATH,
    predictions_path: Path = FINAL_PREDICTIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate the CV-selected, refitted pipeline once on the untouched holdout
    test set, compare against Phase 4 baseline, and save metrics and predictions.
    """
    y_pred = best_pipeline.predict(X_test)

    if len(y_pred) != len(y_test) or not np.isfinite(y_pred).all():
        raise AssertionError("Invalid predictions on holdout test set.")

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    baseline_map = dict(zip(baseline_df["Metric"], baseline_df["Value"]))
    base_mae = float(baseline_map["MAE"])
    base_rmse = float(baseline_map["RMSE"])
    base_r2 = float(baseline_map["R2"])

    mae_improvement_pct = (base_mae - mae) / base_mae * 100.0
    rmse_improvement_pct = (base_rmse - rmse) / base_rmse * 100.0
    r2_diff = r2 - base_r2

    metrics_df = pd.DataFrame(
        [
            {
                "Model": best_name,
                "Metric": "MAE",
                "Value": round(mae, 4),
                "Phase4_Baseline": round(base_mae, 4),
                "Improvement_Pct": round(mae_improvement_pct, 2),
            },
            {
                "Model": best_name,
                "Metric": "MSE",
                "Value": round(mse, 4),
                "Phase4_Baseline": round(float(baseline_map["MSE"]), 4),
                "Improvement_Pct": round(
                    (float(baseline_map["MSE"]) - mse) / float(baseline_map["MSE"]) * 100.0,
                    2,
                ),
            },
            {
                "Model": best_name,
                "Metric": "RMSE",
                "Value": round(rmse, 4),
                "Phase4_Baseline": round(base_rmse, 4),
                "Improvement_Pct": round(rmse_improvement_pct, 2),
            },
            {
                "Model": best_name,
                "Metric": "R2",
                "Value": round(r2, 6),
                "Phase4_Baseline": round(base_r2, 6),
                "Improvement_Pct": round(r2_diff, 6),
            },
        ]
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)

    pred_error = y_test - y_pred
    predictions_df = pd.DataFrame(
        {
            "Actual SalePrice": y_test,
            "Predicted SalePrice": y_pred,
            "Prediction Error": pred_error,
            "Absolute Error": pred_error.abs(),
        },
        index=y_test.index,
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(predictions_path, index_label="Dataset_Index")

    return metrics_df, predictions_df


def main() -> None:
    """Execute Stages 1, 5, and 6 (using Stage 4 CV findings)."""
    data = prepare_optimization_data()
    baseline_df = load_phase4_baseline()

    print("========== STAGE 5: HYPERPARAMETER OPTIMIZATION (5-FOLD CV) ==========")
    tuning_df, best_pipelines = run_hyperparameter_optimization(
        data["X_train"],
        data["y_train"],
        data["fitted_preprocessor"],
    )
    print(tuning_df.to_string(index=False))
    print(f"Tuning results saved to: {TUNING_RESULTS_PATH}")

    best_name = str(tuning_df.loc[0, "Model"])
    best_pipeline = best_pipelines[best_name]

    print(f"\n========== STAGE 6: HOLDOUT EVALUATION ({best_name}) ==========")
    metrics_df, predictions_df = evaluate_final_model(
        best_name,
        best_pipeline,
        data["X_test"],
        data["y_test"],
        baseline_df,
    )
    print(metrics_df.to_string(index=False))
    print(f"\nFinal metrics saved to: {FINAL_METRICS_PATH}")
    print(f"Final predictions saved to: {FINAL_PREDICTIONS_PATH} (rows={len(predictions_df)})")


if __name__ == "__main__":
    main()
