"""
House Price Prediction System - Phase 5
Stages 1-8: model comparison, optimization, final evaluation and documentation.

Run from the project root:
    python src/optimize_model.py

The script preserves Phase 3 and Phase 4 artifacts. It uses the same
80:20 split (random_state=42), keeps preprocessing inside CV pipelines,
and evaluates the selected model once on the untouched holdout set.
"""

from __future__ import annotations

from pathlib import Path
import gc
import json
import os
import warnings

# Limit BLAS threads before importing numerical libraries.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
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
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures" / "phase_5"
MODELS_DIR = PROJECT_ROOT / "models"

PHASE4_METRICS_PATH = REPORTS_DIR / "phase_4_metrics.csv"
CV_RESULTS_PATH = REPORTS_DIR / "phase_5_cv_results.csv"
TUNING_RESULTS_PATH = REPORTS_DIR / "phase_5_tuning_results.csv"
FINAL_METRICS_PATH = REPORTS_DIR / "phase_5_metrics.csv"
FINAL_PREDICTIONS_PATH = REPORTS_DIR / "phase_5_predictions.csv"
FINAL_MODEL_PATH = MODELS_DIR / "best_house_price_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "best_house_price_model_metadata.json"
PHASE5_REPORT_PATH = REPORTS_DIR / "phase_5_report.md"


def load_phase4_baseline(metrics_path: Path = PHASE4_METRICS_PATH) -> pd.DataFrame:
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Phase 4 metrics file not found: {metrics_path}")
    return pd.read_csv(metrics_path)


def prepare_optimization_data(
    data_path: Path = FEATURED_DATA_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Recreate the exact Phase 3/4 split and load the saved preprocessor."""
    df = load_featured_dataset(data_path)
    X, y = separate_features_and_target(df)

    forbidden = {"SalePrice", "Order", "PID"}.intersection(X.columns)
    if forbidden:
        raise AssertionError(f"Target/identifier leakage in X: {sorted(forbidden)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if len(X_train) != 2344 or len(X_test) != 586:
        raise AssertionError(
            f"Unexpected split: train={len(X_train)}, test={len(X_test)}"
        )

    if not preprocessor_path.is_file():
        raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")

    fitted_preprocessor = joblib.load(preprocessor_path)
    transformed_check = fitted_preprocessor.transform(X_train)
    if transformed_check.shape != (2344, 321):
        raise AssertionError(
            f"Expected preprocessor output (2344, 321), got {transformed_check.shape}"
        )

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Raw features: {X_train.shape[1]} | Encoded features: {transformed_check.shape[1]}")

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
    """Use a fresh preprocessor clone for each CV fold/search candidate."""
    return Pipeline([
        ("preprocessor", clone(base_preprocessor)),
        ("model", estimator),
    ])


def get_regularized_linear_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    return {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0, max_iter=10000, random_state=random_state),
        "ElasticNet": ElasticNet(
            alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=random_state
        ),
    }


def get_tree_based_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
    }


def get_candidate_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    candidates = get_regularized_linear_models(random_state)
    candidates.update(get_tree_based_models(random_state))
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
    """Five-fold CV on training data only; preprocessing is fitted per fold."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    rows = []

    for name, estimator in candidates.items():
        print(f"\nCross-validating {name}...")
        pipeline = build_model_pipeline(base_preprocessor, estimator)
        cv_out = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=1,
        )
        mae = -cv_out["test_mae"]
        rmse = -cv_out["test_rmse"]
        r2 = cv_out["test_r2"]
        rows.append({
            "Model": name,
            "Folds": n_splits,
            "MAE_Mean": float(np.mean(mae)),
            "MAE_Std": float(np.std(mae)),
            "RMSE_Mean": float(np.mean(rmse)),
            "RMSE_Std": float(np.std(rmse)),
            "R2_Mean": float(np.mean(r2)),
            "R2_Std": float(np.std(r2)),
        })

    result = pd.DataFrame(rows).sort_values("RMSE_Mean").reset_index(drop=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(results_path, index=False)
    print("\nCross-validation results:")
    print(result.to_string(index=False))
    return result


def run_hyperparameter_optimization(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    base_preprocessor: Pipeline,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    tuning_path: Path = TUNING_RESULTS_PATH,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """
    Resource-conscious tuning: 6 candidates per tree model and 5 Lasso
    candidates. Five-fold CV is retained. Search runs serially to limit
    memory pressure; each forest estimator can use available CPU cores.
    """

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    search_configs = {
        "ExtraTrees": {
            "estimator": ExtraTreesRegressor(random_state=random_state, n_jobs=-1),
            "kind": "random",
            "n_iter": 6,
            "params": {
                "model__n_estimators": [100, 150, 200],
                "model__max_depth": [None, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 0.8, 1.0],
            },
        },
        "RandomForest": {
            "estimator": RandomForestRegressor(random_state=random_state, n_jobs=-1),
            "kind": "random",
            "n_iter": 6,
            "params": {
                "model__n_estimators": [100, 150, 200],
                "model__max_depth": [None, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 0.8, 1.0],
            },
        },
        "Lasso": {
            "estimator": Lasso(
                max_iter=50000, tol=1e-3, random_state=random_state
            ),
            "kind": "grid",
            "params": {
                "model__alpha": [10.0, 50.0, 100.0, 200.0, 500.0],
            },
        },
    }

    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    best_pipelines: dict[str, Pipeline] = {}

    for name, config in search_configs.items():
        print(f"\n{'=' * 60}\nTUNING {name}\n{'=' * 60}", flush=True)
        pipeline = build_model_pipeline(base_preprocessor, config["estimator"])

        common = dict(
            estimator=pipeline,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            refit=True,
            n_jobs=1,
            verbose=2,
            error_score="raise",
        )

        if config["kind"] == "grid":
            search = GridSearchCV(param_grid=config["params"], **common)
        else:
            search = RandomizedSearchCV(
                param_distributions=config["params"],
                n_iter=config["n_iter"],
                random_state=random_state,
                **common,
            )

        search.fit(X_train, y_train)
        best_index = search.best_index_
        best_rmse = -float(search.best_score_)
        rmse_std = float(search.cv_results_["std_test_score"][best_index])

        rows.append({
            "Model": name,
            "Search_Method": type(search).__name__,
            "Best_CV_RMSE": best_rmse,
            "Best_CV_RMSE_Std": rmse_std,
            "Best_Params": json.dumps(search.best_params_),
        })
        best_pipelines[name] = search.best_estimator_

        # Persist progress after each model has completed.
        pd.DataFrame(rows).sort_values("Best_CV_RMSE").to_csv(
            tuning_path, index=False
        )
        print(f"\n{name} complete. Best CV RMSE: ${best_rmse:,.2f}", flush=True)
        print(f"Best parameters: {search.best_params_}", flush=True)
        gc.collect()

    tuning_df = pd.DataFrame(rows).sort_values("Best_CV_RMSE").reset_index(drop=True)
    tuning_df.to_csv(tuning_path, index=False)
    print("\nHyperparameter tuning results:")
    print(tuning_df.to_string(index=False))
    return tuning_df, best_pipelines


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, float], np.ndarray]:
    predictions = np.asarray(model.predict(X_test)).reshape(-1)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "MSE": float(mean_squared_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }
    return metrics, predictions


def find_baseline_metric(baseline: pd.DataFrame, metric: str) -> float | None:
    """Read Phase 4 metric from common metric/value CSV layouts."""
    normalized = {str(c).strip().lower(): c for c in baseline.columns}
    metric_col = normalized.get("metric")
    value_candidates = ["value", "score", "phase_4", "linear_regression"]
    value_col = next((normalized[c] for c in value_candidates if c in normalized), None)

    if metric_col and value_col:
        matches = baseline.loc[
            baseline[metric_col].astype(str).str.strip().str.upper() == metric.upper(),
            value_col,
        ]
        if not matches.empty:
            return float(matches.iloc[0])

    # Also support a single-row CSV with metric names as columns.
    if metric.lower() in normalized and len(baseline):
        return float(baseline.iloc[0][normalized[metric.lower()]])

    # Support a two-column Metric / Value file with differently named value.
    if metric_col:
        candidates = [c for c in baseline.columns if c != metric_col]
        if candidates:
            matches = baseline.loc[
                baseline[metric_col].astype(str).str.strip().str.upper() == metric.upper(),
                candidates[0],
            ]
            if not matches.empty:
                return float(matches.iloc[0])
    return None


def save_diagnostic_plots(
    y_true: pd.Series,
    predictions: np.ndarray,
    cv_df: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_values = np.asarray(y_true)
    residuals = y_values - predictions
    saved: list[Path] = []

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_values, predictions, alpha=0.55, s=18)
    low = min(float(y_values.min()), float(predictions.min()))
    high = max(float(y_values.max()), float(predictions.max()))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set(title="Phase 5: Actual vs Predicted", xlabel="Actual SalePrice", ylabel="Predicted SalePrice")
    fig.tight_layout()
    path = output_dir / "actual_vs_predicted.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=35, edgecolor="black")
    ax.axvline(0, linestyle="--")
    ax.set(title="Phase 5: Residual Distribution", xlabel="Actual - Predicted", ylabel="Frequency")
    fig.tight_layout()
    path = output_dir / "residual_distribution.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(predictions, residuals, alpha=0.55, s=18)
    ax.axhline(0, linestyle="--")
    ax.set(title="Phase 5: Residuals vs Predicted", xlabel="Predicted SalePrice", ylabel="Residual")
    fig.tight_layout()
    path = output_dir / "residuals_vs_predicted.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = cv_df.sort_values("RMSE_Mean")
    ax.bar(ordered["Model"], ordered["RMSE_Mean"], yerr=ordered["RMSE_Std"], capsize=4)
    ax.set(title="Five-Fold CV Model Comparison", xlabel="Model", ylabel="Mean CV RMSE")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = output_dir / "cv_model_comparison.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    saved.append(path)

    return saved


def save_model_and_metadata(
    best_pipeline: Pipeline,
    selected_name: str,
    best_params: dict,
    metrics: dict[str, float],
    train_rows: int,
    feature_count: int,
) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, FINAL_MODEL_PATH)

    metadata = {
        "model_name": selected_name,
        "best_parameters": best_params,
        "training_rows": train_rows,
        "raw_feature_count": feature_count,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cross_validation": "5-fold KFold, shuffle=True",
        "metrics": metrics,
        "model_file": str(FINAL_MODEL_PATH.relative_to(PROJECT_ROOT)),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    # Reload the complete pipeline and verify predictions on raw X_test in main.
    return metadata


def write_phase5_report(
    cv_df: pd.DataFrame,
    tuning_df: pd.DataFrame,
    selected_name: str,
    best_params: dict,
    metrics: dict[str, float],
    baseline_metrics: dict[str, float | None],
    reload_match: bool,
    plots: list[Path],
) -> None:
    def money(value):
        return "N/A" if value is None else f"${value:,.2f}"

    comparison_rows = []
    for metric in ("MAE", "RMSE", "R2"):
        old = baseline_metrics.get(metric)
        new = metrics[metric]
        if old is None:
            comparison_rows.append(f"| {metric} | N/A | {new:,.4f} | N/A |")
        else:
            delta = new - old
            comparison_rows.append(f"| {metric} | {old:,.4f} | {new:,.4f} | {delta:+,.4f} |")

    report = f"""# Phase 5 – Model Improvement and Optimization

## 1. Overview
Phase 5 compared regularized linear and tree-based regression models, performed
hyperparameter optimization using training data only, and evaluated the selected
pipeline on the untouched holdout test set.

## 2. Dataset and split
- Dataset: Ames Housing featured dataset
- Target: `SalePrice`
- Training rows: 2,344
- Holdout test rows: 586
- Split: 80:20, `random_state={RANDOM_STATE}`
- Raw predictor count: 85
- Encoded feature count: 321

## 3. Methodology and leakage prevention
The preprocessing pipeline was cloned and placed inside each model pipeline.
Cross-validation and hyperparameter search used only `X_train` and `y_train`.
Consequently, imputation, scaling, and categorical encoding were fitted within
each CV training fold. The holdout test set was not used for model selection.

## 4. Five-fold cross-validation
```\n{cv_df.to_string(index=False)}\n```

## 5. Hyperparameter optimization
Tuning used five-fold CV. ExtraTrees and RandomForest used six randomized
configurations each; Lasso used a five-value alpha grid. The search was run
serially to reduce memory pressure.

```\n{tuning_df.to_string(index=False)}\n```

## 6. Selected model
- Selected model: **{selected_name}**
- Selection criterion: lowest best five-fold CV RMSE among tuned candidates
- Best parameters: `{json.dumps(best_params, sort_keys=True)}`

## 7. Holdout test evaluation
| Metric | Phase 5 |
|---|---:|
| MAE | {money(metrics['MAE'])} |
| MSE | {metrics['MSE']:,.4f} |
| RMSE | {money(metrics['RMSE'])} |
| R² | {metrics['R2']:.6f} |

## 8. Phase 4 baseline comparison
| Metric | Phase 4 | Phase 5 | Difference (Phase 5 - Phase 4) |
|---|---:|---:|---:|
{chr(10).join(comparison_rows)}

## 9. Diagnostic visualizations
{chr(10).join('- `' + str(p.relative_to(PROJECT_ROOT)) + '`' for p in plots)}

## 10. Model persistence validation
- Complete preprocessing + estimator pipeline saved to `models/best_house_price_model.joblib`.
- Metadata saved to `models/best_house_price_model_metadata.json`.
- Reloaded pipeline prediction match: **{reload_match}**.

## 11. Limitations
- Performance is measured on one holdout split and may vary across samples.
- Ames Housing is a historical dataset and does not represent current market prices.
- Model predictions are estimates, not professional property valuations.
- Tree ensembles may be less interpretable than linear models.
- No external or temporal validation was performed.

## 12. Conclusion
Phase 5 selected the model with the lowest tuned five-fold CV RMSE and evaluated
it once on the untouched test set. Reported metrics and plots are generated
from this execution.
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE5_REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    print("\n========== PHASE 5: MODEL IMPROVEMENT AND OPTIMIZATION ==========", flush=True)

    # Stage 1
    print("\n========== STAGE 1: DATASET & BASELINE PREPARATION ==========", flush=True)
    data = prepare_optimization_data()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    base_preprocessor = data["fitted_preprocessor"]
    phase4_baseline = load_phase4_baseline()
    print("Phase 4 baseline loaded.", flush=True)

    # Stage 2 and 3
    print("\n========== STAGE 2-3: INITIALIZE CANDIDATE MODELS ==========", flush=True)
    candidates = get_candidate_models()
    print("Initialized:", ", ".join(candidates.keys()), flush=True)

    # Stage 4
    print("\n========== STAGE 4: FIVE-FOLD CROSS-VALIDATION ==========", flush=True)
    cv_df = run_cross_validation(
        X_train, y_train, base_preprocessor, candidates
    )

    # Stage 5
    print("\n========== STAGE 5: HYPERPARAMETER OPTIMIZATION (5-FOLD CV) ==========", flush=True)
    tuning_df, best_pipelines = run_hyperparameter_optimization(
        X_train, y_train, base_preprocessor
    )

    # Stage 6: search.best_estimator_ is already refitted on all X_train.
    print("\n========== STAGE 6: FINAL MODEL SELECTION & TEST EVALUATION ==========", flush=True)
    selected_name = str(tuning_df.iloc[0]["Model"])
    best_pipeline = best_pipelines[selected_name]
    best_params = best_pipeline.named_steps["model"].get_params()
    metrics, predictions = evaluate_model(best_pipeline, X_test, y_test)

    print(f"Selected model: {selected_name}")
    for key, value in metrics.items():
        print(f"{key}: {value:,.6f}")

    prediction_df = pd.DataFrame({
        "Actual_SalePrice": np.asarray(y_test),
        "Predicted_SalePrice": predictions,
        "Residual": np.asarray(y_test) - predictions,
    }, index=y_test.index)
    prediction_df.to_csv(FINAL_PREDICTIONS_PATH, index_label="Row_Index")

    baseline_values = {
        metric: find_baseline_metric(phase4_baseline, metric)
        for metric in ("MAE", "MSE", "RMSE", "R2")
    }
    metrics_df = pd.DataFrame([
        {"Phase": "Phase 4 Linear Regression", **baseline_values},
        {"Phase": f"Phase 5 {selected_name}", **metrics},
    ])
    metrics_df.to_csv(FINAL_METRICS_PATH, index=False)

    # Stage 7: save complete pipeline, reload, verify, and plot.
    print("\n========== STAGE 7: SAVE MODEL & DIAGNOSTICS ==========", flush=True)
    metadata = save_model_and_metadata(
        best_pipeline,
        selected_name,
        best_params,
        metrics,
        len(X_train),
        X_train.shape[1],
    )
    reloaded_pipeline = joblib.load(FINAL_MODEL_PATH)
    reloaded_predictions = np.asarray(reloaded_pipeline.predict(X_test)).reshape(-1)
    reload_match = bool(np.allclose(predictions, reloaded_predictions, rtol=1e-10, atol=1e-8))
    if not reload_match:
        raise AssertionError("Reloaded model predictions do not match original predictions.")
    print(f"Reload validation passed: {reload_match}", flush=True)

    plots = save_diagnostic_plots(y_test, predictions, cv_df)
    print("Saved diagnostic plots:")
    for plot in plots:
        print(f" - {plot.relative_to(PROJECT_ROOT)}")

    # Stage 8
    print("\n========== STAGE 8: DOCUMENTATION & FINAL VALIDATION ==========", flush=True)
    write_phase5_report(
        cv_df=cv_df,
        tuning_df=tuning_df,
        selected_name=selected_name,
        best_params=best_pipeline.named_steps["model"].get_params(),
        metrics=metrics,
        baseline_metrics=baseline_values,
        reload_match=reload_match,
        plots=plots,
    )

    required_files = [
        CV_RESULTS_PATH, TUNING_RESULTS_PATH, FINAL_METRICS_PATH,
        FINAL_PREDICTIONS_PATH, FINAL_MODEL_PATH, MODEL_METADATA_PATH,
        PHASE5_REPORT_PATH, *plots,
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Phase 5 validation failed; missing: {missing}")

    # Ensure Phase 3 and Phase 4 source artifacts remain present.
    protected_files = [
        PREPROCESSOR_PATH,
        PROJECT_ROOT / "models" / "linear_regression_model.joblib",
        PHASE4_METRICS_PATH,
    ]
    missing_protected = [str(path) for path in protected_files if not path.is_file()]
    if missing_protected:
        raise FileNotFoundError(
            f"Expected Phase 3/4 artifacts missing (not overwritten by this script): {missing_protected}"
        )

    print("\nPhase 5 report:", PHASE5_REPORT_PATH)
    print("Final model:", FINAL_MODEL_PATH)
    print("All Phase 5 output files validated.")
    print("\n========== PHASE 5 COMPLETED SUCCESSFULLY ==========", flush=True)


if __name__ == "__main__":
    main()
