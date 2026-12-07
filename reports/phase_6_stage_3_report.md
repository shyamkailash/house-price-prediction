# Phase 6 – Stage 3 Report: FastAPI Backend Development

## 1. Objective

Develop a FastAPI backend (`backend/main.py`, `backend/schemas.py`, `backend/requirements.txt`) that exposes the saved Phase 5 `ExtraTreesRegressor` pipeline (`models/best_house_price_model.joblib`) via REST API endpoints, using `src/prediction.py` for cached model loading and dynamic feature inspection.

---

## 2. Implemented Files

- **`backend/main.py`:**
  - Initializes the FastAPI application (`House Price Prediction API`) with a `lifespan` handler that loads and validates the saved model once at startup via `src/prediction.py`.
  - Configures CORS middleware for local frontend origins (`localhost:3000`, `localhost:5173`).
  - Implements:
    - `GET /` – API welcome and status
    - `GET /api/health` – Application and model readiness check
    - `GET /api/model-info` – Model metadata, feature breakdown (`85` = `42` numerical + `43` categorical), and Phase 5 metrics
    - `POST /api/predict` – Validates JSON inputs, computes the 6 Phase 3 engineered features once, builds a single-row `pd.DataFrame` in the exact 85-column order from `get_expected_features()`, runs `model.predict(input_df)`, and returns the predicted USD price
- **`backend/schemas.py`:**
  - Pydantic v2 schemas (`HousePredictionRequest`, `HousePredictionResponse`, `EngineeredFeaturesSummary`, `HealthResponse`, `ModelInfoResponse`).
  - Rejects missing required fields, out-of-range numerical values, extra unknown top-level keys (`extra="forbid"`), and invalid categorical values (`422`).
- **`backend/requirements.txt`:**
  - Lists backend dependencies (`fastapi`, `uvicorn`, `pydantic`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `httpx`).
- **`backend/test_api.py`:**
  - `TestClient` suite covering `GET /`, `GET /api/health`, `GET /api/model-info`, valid `POST /api/predict`, missing required fields, invalid numerical values, invalid `Neighborhood` / `extra_features` categories, and malformed JSON.

---

## 3. Engineered Features Design Decision

- **Chosen approach:** The API accepts **raw house characteristics** (required core fields + optional `extra_features`) and computes the 6 Phase 3 engineered features **once** on the backend (`Total SF`, `Total Bathrooms`, `Total Porch SF`, `House Age`, `Years Since Remodel`, `Has Garage`).
- Omitted optional raw fields are set to `np.nan` so the saved pipeline's training-fitted `SimpleImputer` handles them without invented defaults or test-set leakage.
- Attempting to pass engineered feature names inside `extra_features` is rejected with HTTP `422` to prevent double calculation or inconsistency.

---

## 4. Request & Response Example

**Request (`POST /api/predict`):**
```json
{
  "Neighborhood": "CollgCr",
  "Gr Liv Area": 1710,
  "Total Bsmt SF": 856,
  "Full Bath": 2,
  "Half Bath": 1,
  "Bsmt Full Bath": 1,
  "Bsmt Half Bath": 0,
  "Overall Qual": 7,
  "Overall Cond": 5,
  "Year Built": 2003,
  "Year Remod/Add": 2003,
  "Yr Sold": 2008,
  "Garage Area": 548,
  "Garage Cars": 2,
  "Lot Area": 8450,
  "Open Porch SF": 61,
  "Enclosed Porch": 0,
  "3Ssn Porch": 0,
  "Screen Porch": 0,
  "extra_features": {
    "Kitchen Qual": "Gd",
    "Central Air": "Y"
  }
}
```

---

## 5. Manual Execution & Testing Commands

Run the `TestClient` validation suite manually:

```powershell
.\venv\Scripts\python.exe backend/test_api.py
```

Start the FastAPI server locally:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

---

## 6. Test Status & Unresolved Issues

- **Test status:** All 9 tests in `backend/test_api.py` **PASSED**:
  - `GET /` -> `200 OK`
  - `GET /api/health` -> `200 OK` (`model_loaded: True`, `ExtraTreesRegressor`, `85` features)
  - `GET /api/model-info` -> `200 OK` (`MAE`, `MSE`, `RMSE`, `R2`)
  - `POST /api/predict` (valid payload) -> `200 OK` (`predicted_price: 184484.39`, `total_sf: 2566.0`, `total_bathrooms: 3.5`, `house_age: 5`, `has_garage: 1`)
  - `POST /api/predict` (missing required field, invalid numerical values, invalid `Neighborhood`, invalid `extra_features` category, malformed JSON) -> `422 Unprocessable Content`
- **Unresolved issues:** None blocking Stage 4. (`StarletteDeprecationWarning` notes `httpx2` is preferred over `httpx` for `starlette.testclient` in future updates.)
