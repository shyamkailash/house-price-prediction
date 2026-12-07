"""
Phase 6 – Stage 3: FastAPI Backend Application
----------------------------------------------
Exposes the saved Phase 5 ExtraTrees house-price prediction pipeline
through REST API endpoints.

Endpoints:
- GET  /                : API welcome and status
- GET  /api/health      : Application and model health check
- GET  /api/model-info  : Model metadata, feature counts, and Phase 5 metrics
- POST /api/predict     : Predict house SalePrice from validated raw inputs
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd

# Ensure src/ is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prediction import (  # noqa: E402
    get_categorical_categories,
    get_expected_features,
    get_model_info,
    get_transformer_columns,
    load_model,
    load_model_metadata,
    validate_model,
)
from backend.schemas import (  # noqa: E402
    EngineeredFeaturesSummary,
    HealthResponse,
    HousePredictionRequest,
    HousePredictionResponse,
    ModelInfoResponse,
)

ENGINEERED_FEATURE_NAMES = {
    "Total SF",
    "Total Bathrooms",
    "Total Porch SF",
    "House Age",
    "Years Since Remodel",
    "Has Garage",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load and validate the saved model pipeline once at startup."""
    model = load_model()
    metadata = load_model_metadata()
    validate_model(model, metadata)
    yield


app = FastAPI(
    title="House Price Prediction API",
    description=(
        "REST API serving the Phase 5 ExtraTreesRegressor pipeline trained "
        "on the Ames Housing dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _compute_engineered_features(payload: HousePredictionRequest) -> dict[str, float | int]:
    """Compute the 6 Phase 3 engineered features once from validated raw inputs."""
    total_sf = float(payload.gr_liv_area + payload.total_bsmt_sf)
    total_bathrooms = float(
        payload.full_bath
        + 0.5 * payload.half_bath
        + payload.bsmt_full_bath
        + 0.5 * payload.bsmt_half_bath
    )
    total_porch_sf = float(
        payload.open_porch_sf
        + payload.enclosed_porch
        + payload.three_ssn_porch
        + payload.screen_porch
    )
    house_age = max(0, int(payload.yr_sold - payload.year_built))
    years_since_remodel = max(0, int(payload.yr_sold - payload.year_remod_add))
    has_garage = 1 if payload.garage_area > 0 else 0

    return {
        "Total SF": total_sf,
        "Total Bathrooms": total_bathrooms,
        "Total Porch SF": total_porch_sf,
        "House Age": house_age,
        "Years Since Remodel": years_since_remodel,
        "Has Garage": has_garage,
    }


def _build_model_input_dataframe(payload: HousePredictionRequest) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """
    Construct a 1-row DataFrame matching the exact 85 columns and column order
    expected by the saved pipeline.
    """
    model = load_model()
    expected_features = get_expected_features(model)
    col_groups = get_transformer_columns(model)
    categories = get_categorical_categories(model)

    numerical_cols = set(col_groups.get("num", []))
    categorical_cols = set(col_groups.get("cat_none", [])) | set(col_groups.get("cat_mode", []))

    # Validate Neighborhood against known training categories
    valid_neighborhoods = categories.get("Neighborhood", [])
    if valid_neighborhoods and payload.neighborhood not in valid_neighborhoods:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Invalid Neighborhood '{payload.neighborhood}'. "
                f"Must be one of: {valid_neighborhoods}"
            ),
        )

    # Validate extra_features keys and values
    for key, val in payload.extra_features.items():
        if key in ENGINEERED_FEATURE_NAMES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Engineered feature '{key}' is computed automatically and "
                    "cannot be overridden in extra_features."
                ),
            )
        if key not in expected_features:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unknown feature '{key}' in extra_features.",
            )
        if val is None:
            continue
        if key in categorical_cols:
            if not isinstance(val, str):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Categorical feature '{key}' must be a string.",
                )
            allowed = categories.get(key, [])
            if allowed and val not in allowed:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Invalid value '{val}' for '{key}'. Allowed values: {allowed}",
                )
        elif key in numerical_cols:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Numerical feature '{key}' must be a number.",
                )
            if not np.isfinite(val):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"Numerical feature '{key}' must be finite.",
                )

    engineered = _compute_engineered_features(payload)

    # Start with np.nan for all 85 expected columns so pipeline imputers handle omitted optionals
    row_data: dict[str, Any] = {col: np.nan for col in expected_features}

    # Populate required raw fields
    raw_mapping = {
        "Neighborhood": payload.neighborhood,
        "Gr Liv Area": payload.gr_liv_area,
        "Total Bsmt SF": payload.total_bsmt_sf,
        "Full Bath": payload.full_bath,
        "Half Bath": payload.half_bath,
        "Bsmt Full Bath": payload.bsmt_full_bath,
        "Bsmt Half Bath": payload.bsmt_half_bath,
        "Overall Qual": payload.overall_qual,
        "Overall Cond": payload.overall_cond,
        "Year Built": payload.year_built,
        "Year Remod/Add": payload.year_remod_add,
        "Yr Sold": payload.yr_sold,
        "Garage Area": payload.garage_area,
        "Garage Cars": payload.garage_cars,
        "Lot Area": payload.lot_area,
        "Open Porch SF": payload.open_porch_sf,
        "Enclosed Porch": payload.enclosed_porch,
        "3Ssn Porch": payload.three_ssn_porch,
        "Screen Porch": payload.screen_porch,
    }
    row_data.update(raw_mapping)

    # Populate optional raw fields provided by caller
    for key, val in payload.extra_features.items():
        if val is not None:
            row_data[key] = val

    # Populate engineered features last (computed once)
    row_data.update(engineered)

    input_df = pd.DataFrame([row_data], columns=expected_features)
    return input_df, engineered


@app.get("/", tags=["Status"])
def root() -> dict[str, str]:
    """API welcome and status endpoint."""
    return {
        "message": "House Price Prediction API is running.",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Status"])
def health_check() -> HealthResponse:
    """Verify application health and model readiness."""
    try:
        model = load_model()
        metadata = load_model_metadata()
        validation = validate_model(model, metadata)
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            estimator_type=validation["estimator_type"],
            expected_feature_count=validation["expected_feature_count"],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model health check failed: {exc}",
        ) from exc


@app.get("/api/model-info", response_model=ModelInfoResponse, tags=["Model"])
def model_info() -> ModelInfoResponse:
    """Return model type, feature breakdown, and Phase 5 evaluation metrics."""
    try:
        model = load_model()
        metadata = load_model_metadata()
        info = get_model_info(model, metadata)
        return ModelInfoResponse(
            model_name=str(info["metadata_model_name"]),
            estimator_type=str(info["estimator_type"]),
            expected_feature_count=int(info["expected_feature_count"]),
            numerical_feature_count=int(info["numerical_feature_count"]),
            categorical_feature_count=int(info["categorical_feature_count"]),
            training_rows=int(info["training_rows"]),
            metrics=info["metrics"],
            pipeline_steps=info["pipeline_steps"],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Failed to retrieve model info: {exc}",
        ) from exc


@app.post("/api/predict", response_model=HousePredictionResponse, tags=["Prediction"])
def predict_house_price(payload: HousePredictionRequest) -> HousePredictionResponse:
    """Predict house SalePrice from validated raw house attributes."""
    try:
        model = load_model()
        metadata = load_model_metadata()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model unavailable for prediction: {exc}",
        ) from exc

    input_df, engineered = _build_model_input_dataframe(payload)

    try:
        prediction = model.predict(input_df)
        predicted_price = float(prediction[0])
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction execution failed: {exc}",
        ) from exc

    if not np.isfinite(predicted_price) or predicted_price < 0:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model returned an invalid price estimate: {predicted_price}",
        )

    return HousePredictionResponse(
        predicted_price=round(predicted_price, 2),
        currency="USD",
        model_name=str(metadata.get("model_name", "ExtraTrees")),
        expected_feature_count=input_df.shape[1],
        engineered_features=EngineeredFeaturesSummary(
            total_sf=float(engineered["Total SF"]),
            total_bathrooms=float(engineered["Total Bathrooms"]),
            total_porch_sf=float(engineered["Total Porch SF"]),
            house_age=int(engineered["House Age"]),
            years_since_remodel=int(engineered["Years Since Remodel"]),
            has_garage=int(engineered["Has Garage"]),
        ),
    )
