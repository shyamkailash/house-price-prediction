"""
Phase 6 – Stage 2: Model Loading and Validation Module
------------------------------------------------------
Provides safe, cached loading, metadata verification, and pipeline
inspection for the saved Phase 5 house price prediction pipeline
(models/best_house_price_model.joblib).

Restrictions:
- Read-only inference preparation: never trains or refits the pipeline.
- Framework-agnostic (no Streamlit or FastAPI dependencies).
- Dynamic path resolution via pathlib.
"""

from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_house_price_model.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "best_house_price_model_metadata.json"


@lru_cache(maxsize=2)
def _load_model_cached(resolved_path: str) -> Pipeline:
    """Internal cached loader keyed by resolved model path string."""
    model_path = Path(resolved_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Saved model file not found at '{model_path}'. "
            "Ensure Phase 5 has generated models/best_house_price_model.joblib."
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model from '{model_path}': {exc}"
        ) from exc

    if not isinstance(model, Pipeline):
        raise TypeError(
            f"Expected a Scikit-learn Pipeline, but loaded {type(model).__name__}."
        )

    return model


def load_model(model_path: Path | str | None = None) -> Pipeline:
    """
    Load the saved Phase 5 model pipeline using joblib with caching.

    Raises FileNotFoundError if missing, or RuntimeError/TypeError if invalid.
    """
    target_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    return _load_model_cached(str(target_path.resolve()))


def load_model_metadata(metadata_path: Path | str | None = None) -> dict[str, Any]:
    """
    Load and validate the JSON metadata file for the saved model.
    """
    target_path = (
        Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA_PATH
    )
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Model metadata file not found at '{target_path}'."
        )

    try:
        with target_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model metadata file '{target_path}' contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ValueError(
            f"Expected JSON object in '{target_path}', got {type(metadata).__name__}."
        )

    required_keys = {"model_name", "raw_feature_count", "training_rows", "metrics"}
    missing_keys = required_keys - set(metadata.keys())
    if missing_keys:
        raise ValueError(
            f"Metadata file '{target_path}' is missing required keys: {sorted(missing_keys)}"
        )

    return metadata


def _get_column_transformer(model: Pipeline) -> ColumnTransformer:
    """Extract the inner ColumnTransformer from the saved preprocessing pipeline."""
    if "preprocessor" not in model.named_steps:
        raise ValueError("Pipeline does not contain a 'preprocessor' step.")

    preproc_step = model.named_steps["preprocessor"]
    if isinstance(preproc_step, ColumnTransformer):
        return preproc_step

    if isinstance(preproc_step, Pipeline) and "preprocessor" in preproc_step.named_steps:
        inner = preproc_step.named_steps["preprocessor"]
        if isinstance(inner, ColumnTransformer):
            return inner

    raise ValueError(
        "Could not locate inner ColumnTransformer inside 'preprocessor' step."
    )


def get_expected_features(model: Pipeline | None = None) -> list[str]:
    """
    Extract the exact ordered list of expected raw input feature names
    from the fitted ColumnTransformer.
    """
    pipeline = model if model is not None else load_model()
    ct = _get_column_transformer(pipeline)
    check_is_fitted(ct, attributes=["feature_names_in_", "transformers_"])
    return [str(col) for col in ct.feature_names_in_]


def get_transformer_columns(model: Pipeline | None = None) -> dict[str, list[str]]:
    """
    Return the column lists assigned to each ColumnTransformer branch
    (e.g. 'num', 'cat_none', 'cat_mode').
    """
    pipeline = model if model is not None else load_model()
    ct = _get_column_transformer(pipeline)
    check_is_fitted(ct, attributes=["transformers_"])

    groups: dict[str, list[str]] = {}
    for name, _transformer, cols in ct.transformers_:
        if name == "remainder" and _transformer == "drop":
            continue
        groups[str(name)] = [str(col) for col in cols]
    return groups


def get_categorical_categories(
    model: Pipeline | None = None,
) -> dict[str, list[str]]:
    """
    Extract known categories from each OneHotEncoder inside the fitted
    ColumnTransformer, keyed by categorical feature name.
    """
    pipeline = model if model is not None else load_model()
    ct = _get_column_transformer(pipeline)
    check_is_fitted(ct, attributes=["transformers_"])

    categories_by_feature: dict[str, list[str]] = {}
    for _name, transformer, cols in ct.transformers_:
        if not isinstance(transformer, Pipeline):
            continue
        if "encoder" not in transformer.named_steps:
            continue
        encoder = transformer.named_steps["encoder"]
        if not hasattr(encoder, "categories_"):
            continue

        for col_name, cats in zip(cols, encoder.categories_):
            categories_by_feature[str(col_name)] = [str(c) for c in cats]

    return categories_by_feature


def get_model_info(
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Return a structured inspection summary of the loaded pipeline and metadata.
    """
    pipeline = model if model is not None else load_model()
    meta = metadata if metadata is not None else load_model_metadata()

    ct = _get_column_transformer(pipeline)
    col_groups = get_transformer_columns(pipeline)
    expected_features = get_expected_features(pipeline)
    estimator = pipeline.named_steps.get("model")

    numerical_cols = col_groups.get("num", [])
    categorical_cols = col_groups.get("cat_none", []) + col_groups.get("cat_mode", [])

    return {
        "pipeline_steps": list(pipeline.named_steps.keys()),
        "estimator_type": type(estimator).__name__ if estimator is not None else "Unknown",
        "metadata_model_name": meta.get("model_name"),
        "expected_feature_count": int(ct.n_features_in_),
        "expected_features": expected_features,
        "numerical_feature_count": len(numerical_cols),
        "categorical_feature_count": len(categorical_cols),
        "transformer_column_counts": {k: len(v) for k, v in col_groups.items()},
        "training_rows": meta.get("training_rows"),
        "metrics": meta.get("metrics", {}),
    }


def validate_model(
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Validate that the loaded pipeline and metadata are internally consistent
    and ready for read-only inference.
    """
    pipeline = model if model is not None else load_model()
    meta = metadata if metadata is not None else load_model_metadata()

    if "model" not in pipeline.named_steps:
        raise ValueError("Pipeline does not contain a 'model' step.")

    estimator = pipeline.named_steps["model"]
    check_is_fitted(estimator)

    if not isinstance(estimator, ExtraTreesRegressor):
        raise TypeError(
            f"Expected final estimator ExtraTreesRegressor, got {type(estimator).__name__}."
        )

    info = get_model_info(pipeline, meta)

    if info["expected_feature_count"] != 85:
        raise AssertionError(
            f"Expected 85 input features, got {info['expected_feature_count']}."
        )
    if len(info["expected_features"]) != 85:
        raise AssertionError(
            f"Expected 85 feature names, got {len(info['expected_features'])}."
        )
    if info["numerical_feature_count"] != 42:
        raise AssertionError(
            f"Expected 42 numerical features, got {info['numerical_feature_count']}."
        )
    if info["categorical_feature_count"] != 43:
        raise AssertionError(
            f"Expected 43 categorical features, got {info['categorical_feature_count']}."
        )

    meta_feature_count = meta.get("raw_feature_count")
    if meta_feature_count != info["expected_feature_count"]:
        raise AssertionError(
            f"Metadata raw_feature_count ({meta_feature_count}) does not match "
            f"pipeline n_features_in_ ({info['expected_feature_count']})."
        )

    meta_name = str(meta.get("model_name", "")).lower()
    if meta_name not in type(estimator).__name__.lower():
        raise AssertionError(
            f"Metadata model_name '{meta.get('model_name')}' is inconsistent "
            f"with estimator '{type(estimator).__name__}'."
        )

    categories = get_categorical_categories(pipeline)
    if len(categories) != 43:
        raise AssertionError(
            f"Expected categories for 43 categorical features, got {len(categories)}."
        )

    return {
        "valid": True,
        "estimator_type": info["estimator_type"],
        "pipeline_steps": info["pipeline_steps"],
        "expected_feature_count": info["expected_feature_count"],
        "numerical_feature_count": info["numerical_feature_count"],
        "categorical_feature_count": info["categorical_feature_count"],
        "transformer_column_counts": info["transformer_column_counts"],
        "categorical_features_with_categories": len(categories),
    }


def run_stage2_validation() -> None:
    """Run programmatic verification tests for Stage 2."""
    print("========== PHASE 6 STAGE 2: MODEL LOADING & VALIDATION ==========")

    model = load_model()
    metadata = load_model_metadata()
    validation = validate_model(model, metadata)
    info = get_model_info(model, metadata)
    categories = get_categorical_categories(model)

    print(f"Model loaded from:    {DEFAULT_MODEL_PATH}")
    print(f"Metadata loaded from: {DEFAULT_METADATA_PATH}")
    print(f"Pipeline steps:       {validation['pipeline_steps']}")
    print(f"Final estimator:      {validation['estimator_type']}")
    print(f"Expected input count: {validation['expected_feature_count']}")
    print(
        f"Feature breakdown:    {validation['numerical_feature_count']} numerical + "
        f"{validation['categorical_feature_count']} categorical "
        f"({validation['transformer_column_counts']})"
    )
    print(f"First 5 expected features: {info['expected_features'][:5]}")
    print(f"Last 5 expected features:  {info['expected_features'][-5:]}")
    print(
        f"Extracted categories for {len(categories)} categorical features "
        f"(e.g. Neighborhood={len(categories.get('Neighborhood', []))} categories)"
    )

    # Verify caching returns identical object instance
    model_second_call = load_model()
    assert model is model_second_call, "Expected cached model instance on repeated call."
    print("Model caching check:  PASSED (identical object returned)")

    # Verify missing model file raises clear FileNotFoundError
    missing_path = PROJECT_ROOT / "models" / "does_not_exist.joblib"
    try:
        load_model(missing_path)
        raise AssertionError("Expected FileNotFoundError for missing model path.")
    except FileNotFoundError as exc:
        print(f"Missing-file error check: PASSED ({exc})")

    print("\nAll Stage 2 validation checks PASSED.")


if __name__ == "__main__":
    run_stage2_validation()
