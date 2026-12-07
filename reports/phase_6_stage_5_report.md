# Phase 6 – Stage 5 Report: Integration Testing and Final Validation

## 1. Integration Architecture

The full-stack House Price Prediction System connects:
1. **React + Vite Frontend (`frontend/`):** Collects raw property characteristics, enforces client-side single-field and cross-field validation (`PropertyForm.jsx`), and communicates with FastAPI via Axios (`src/services/api.js`).
2. **FastAPI Backend (`backend/main.py`, `backend/schemas.py`):** Enforces matching Pydantic v2 validation (`HousePredictionRequest`), computes the 6 Phase 3 engineered features once (`_compute_engineered_features`), aligns all 85 columns in exact training order (`_build_model_input_dataframe`), and runs read-only inference.
3. **Model Module (`src/prediction.py`) & Saved Pipeline (`models/best_house_price_model.joblib`):** Loads and caches the Phase 5 `ExtraTreesRegressor` pipeline (`2,344` training rows, `85` input features) without modification or retraining.

---

## 2. Cross-Field Validation Rules Implemented

Enforced consistently on **both** the frontend (`frontend/src/components/PropertyForm.jsx`) and backend (`backend/schemas.py`):

1. **Chronological Year Ordering:** `Year Built <= Year Remod/Add <= Yr Sold` (rejects invalid remodel/sale dates instead of silently clamping).
2. **Supported Dataset Sale Year Range:** `2006 <= Yr Sold <= 2010` (matching the Ames Housing dataset range).
3. **Non-Negative Measurements & Counts:** `Gr Liv Area > 0`, `Lot Area > 0`, `Total Bsmt SF >= 0`, `Garage Area >= 0`, `Garage Cars >= 0`, `Bedroom AbvGr >= 0`, and all bathroom/porch counts `>= 0`.
4. **Quality & Condition Bounds:** `Overall Qual` and `Overall Cond` constrained to `1–10`.
5. **Garage Logical Consistency:**
   - `Garage Area` and `Garage Cars` must both be `0` or both be `> 0`.
   - `Garage Type = "None"` is rejected if `Garage Area > 0` or `Garage Cars > 0`.

---

## 3. Feature Engineering & Model Input Verification

- **Six Engineered Features:**
  1. `Total SF = Gr Liv Area + Total Bsmt SF`
  2. `Total Bathrooms = Full Bath + 0.5 * Half Bath + Bsmt Full Bath + 0.5 * Bsmt Half Bath`
  3. `Total Porch SF = Open Porch SF + Enclosed Porch + 3Ssn Porch + Screen Porch`
  4. `House Age = Yr Sold - Year Built` (no silent clamping on invalid user dates)
  5. `Years Since Remodel = Yr Sold - Year Remod/Add` (no silent clamping on invalid user dates)
  6. `Has Garage = 1 if Garage Area > 0 else 0`
- **85-Feature Alignment:** `backend/main.py` builds a 1-row `DataFrame` in the exact column order of `get_expected_features()`, leaves omitted optional raw features as `np.nan` for the trained pipeline's `SimpleImputer`, and rejects attempts to override engineered features via `extra_features`.
- **Phase 1–5 Integrity:** Original raw/processed datasets, `models/best_house_price_model.joblib`, `models/preprocessor.joblib`, and `models/linear_regression_model.joblib` remain unmodified.

---

## 4. Test Cases & Status

| Test / Check | Status | Notes |
|---|---|---|
| Frontend production build (`cd frontend; npm run build`) | **PASSED** | `vite v6.4.6` built `dist/` in `4.36s` (`1,643` modules) |
| Backend integration suite (`backend/test_api.py`) | **PASSED** | Verified manually: `All Stage 5 integration tests PASSED.` (85-column alignment, valid/repeated predictions, cross-field year & garage rules, negative/missing/invalid inputs) |
| Live Browser UI & Responsive Layout (`375px` / desktop) | **READY (Manual Run)** | Run FastAPI + Vite locally to inspect in browser |

### Manual Execution Commands

Run the Stage 5 integration test suite:
```powershell
.\venv\Scripts\python.exe backend/test_api.py
```

Run both servers for interactive UI testing:
```powershell
# Terminal 1 – FastAPI Backend
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload

# Terminal 2 – Vite React Frontend
cd frontend; npm run dev
```

---

## 5. Known Limitations

1. **Dataset Temporal Scope:** `Yr Sold` is restricted to `2006–2010` to match the Ames Housing training data; predictions for modern sale years are intentionally rejected.
2. **Illustrative Currency Conversion:** Primary predictions are in USD; the optional INR equivalent uses a static illustrative rate (`₹83/USD`).
3. **Browser Console / Responsive Check:** Automated Chrome browser testing was not executed in this session; manual visual verification in Chrome is recommended while running both servers.
