"""
Phase 6 – Stage 3: Pydantic Request and Response Schemas
------------------------------------------------------
Defines strict input validation schemas for the FastAPI house price
prediction endpoints.

Design Choice (Engineered Features):
- The API accepts raw house characteristics (no pre-computed engineered
  features) and computes the 6 Phase 3 engineered features once on the
  backend.
- Required core fields have no silent defaults; missing them returns 422.
- Optional raw Ames features may be passed via `extra_features` (with
  exact Ames column names); omitted optional fields are passed as NaN so
  the saved pipeline's training-fitted SimpleImputer handles them.
"""

from typing import Any
from pydantic import BaseModel, ConfigDict, Field, model_validator


class HousePredictionRequest(BaseModel):
    """Validated raw house attributes for price prediction."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    # Location
    neighborhood: str = Field(..., alias="Neighborhood", min_length=1, description="Ames neighborhood code")

    # Living & basement areas
    gr_liv_area: float = Field(..., alias="Gr Liv Area", gt=0, le=20000, description="Above-grade living area (sq ft)")
    total_bsmt_sf: float = Field(..., alias="Total Bsmt SF", ge=0, le=20000, description="Total basement area (sq ft)")

    # Bathrooms
    full_bath: int = Field(..., alias="Full Bath", ge=0, le=10, description="Full bathrooms above grade")
    half_bath: int = Field(..., alias="Half Bath", ge=0, le=10, description="Half bathrooms above grade")
    bsmt_full_bath: int = Field(..., alias="Bsmt Full Bath", ge=0, le=10, description="Basement full bathrooms")
    bsmt_half_bath: int = Field(..., alias="Bsmt Half Bath", ge=0, le=10, description="Basement half bathrooms")

    # Quality & condition
    overall_qual: int = Field(..., alias="Overall Qual", ge=1, le=10, description="Overall material and finish quality (1-10)")
    overall_cond: int = Field(..., alias="Overall Cond", ge=1, le=10, description="Overall condition rating (1-10)")

    # Construction & sale years
    year_built: int = Field(..., alias="Year Built", ge=1850, le=2010, description="Original construction year")
    year_remod_add: int = Field(..., alias="Year Remod/Add", ge=1850, le=2010, description="Remodel/addition year")
    yr_sold: int = Field(..., alias="Yr Sold", ge=2006, le=2010, description="Year sold (supported dataset range: 2006-2010)")

    # Garage
    garage_area: float = Field(..., alias="Garage Area", ge=0, le=5000, description="Garage area (sq ft)")
    garage_cars: int = Field(..., alias="Garage Cars", ge=0, le=10, description="Garage car capacity")

    # Lot & porches
    lot_area: float = Field(..., alias="Lot Area", gt=0, le=500000, description="Lot size (sq ft)")
    open_porch_sf: float = Field(..., alias="Open Porch SF", ge=0, le=5000, description="Open porch area (sq ft)")
    enclosed_porch: float = Field(..., alias="Enclosed Porch", ge=0, le=5000, description="Enclosed porch area (sq ft)")
    three_ssn_porch: float = Field(..., alias="3Ssn Porch", ge=0, le=5000, description="Three-season porch area (sq ft)")
    screen_porch: float = Field(..., alias="Screen Porch", ge=0, le=5000, description="Screen porch area (sq ft)")

    # Optional additional raw Ames features (keyed by exact Ames column name)
    extra_features: dict[str, float | int | str | None] = Field(
        default_factory=dict,
        description="Optional additional raw Ames columns (e.g., 'Kitchen Qual', 'Central Air', '1st Flr SF')",
    )

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "HousePredictionRequest":
        """Reject logically inconsistent year and garage combinations."""
        if self.year_built > self.year_remod_add:
            raise ValueError("Year Built must be less than or equal to Year Remod/Add.")
        if self.year_remod_add > self.yr_sold:
            raise ValueError("Year Remod/Add must be less than or equal to Yr Sold.")
        if self.year_built > self.yr_sold:
            raise ValueError("Year Built must be less than or equal to Yr Sold.")

        if (self.garage_area == 0 and self.garage_cars > 0) or (
            self.garage_area > 0 and self.garage_cars == 0
        ):
            raise ValueError(
                "Garage Area and Garage Cars must both be 0 or both be greater than 0."
            )

        garage_type = self.extra_features.get("Garage Type")
        if garage_type == "None" and (self.garage_area > 0 or self.garage_cars > 0):
            raise ValueError(
                "Garage Type cannot be 'None' when Garage Area or Garage Cars is greater than 0."
            )

        bedrooms = self.extra_features.get("Bedroom AbvGr")
        if bedrooms is not None and not isinstance(bedrooms, bool) and isinstance(bedrooms, (int, float)):
            if bedrooms < 0:
                raise ValueError("Bedroom AbvGr cannot be negative.")

        return self


class EngineeredFeaturesSummary(BaseModel):
    """Calculated Phase 3 engineered features returned for transparency."""

    total_sf: float
    total_bathrooms: float
    total_porch_sf: float
    house_age: int
    years_since_remodel: int
    has_garage: int


class HousePredictionResponse(BaseModel):
    """Prediction response payload."""

    predicted_price: float
    currency: str = "USD"
    model_name: str
    expected_feature_count: int
    engineered_features: EngineeredFeaturesSummary


class HealthResponse(BaseModel):
    """Application health check payload."""

    status: str
    model_loaded: bool
    estimator_type: str | None = None
    expected_feature_count: int | None = None


class ModelInfoResponse(BaseModel):
    """Model metadata and schema inspection payload."""

    model_name: str
    estimator_type: str
    expected_feature_count: int
    numerical_feature_count: int
    categorical_feature_count: int
    training_rows: int
    metrics: dict[str, Any]
    pipeline_steps: list[str]
