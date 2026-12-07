# Phase 6 – Stage 4 Report: React Frontend Development & Review

## 1. Frontend Architecture

Built a responsive **React + Vite** single-page application in `frontend/` that connects to the FastAPI backend (`backend/main.py`) via a centralized Axios service (`frontend/src/services/api.js`):

```text
frontend/
├── index.html
├── package.json
├── vite.config.js
└── src/
    ├── main.jsx
    ├── index.css
    ├── App.jsx
    ├── constants/
    │   └── propertyOptions.js
    ├── services/
    │   └── api.js
    ├── components/
    │   ├── Navbar.jsx
    │   ├── PropertyForm.jsx
    │   └── PredictionResult.jsx
    └── pages/
        ├── LandingPage.jsx
        └── PredictorPage.jsx
```

---

## 2. Review Corrections Applied

1. **Regression Terminology (`LandingPage.jsx`):**
   - Replaced `"Explained Variance (R²)"` with `"R² Score"`.
   - Replaced `"Cross-Validated Accuracy"` with `"5-Fold Cross-Validation"`.
   - Confirmed no classification accuracy terminology is used.
2. **Dataset Description (`LandingPage.jsx`):**
   - Updated hero copy and stat card to clearly distinguish the full Ames Housing dataset (**2,930 total records**) from the training split (**2,344 training records, 80% split**) and **85 input features**.
3. **Currency Presentation (`PredictionResult.jsx`):**
   - Changed primary valuation display to **raw model output in USD** (`Estimated Sale Price (USD)`).
   - Retained INR conversion strictly as a clearly labeled **approximate conversion** (`Approximate INR equivalent (illustrative 1 USD = ₹83): ... — not an Indian market valuation`).
4. **Input Validation & Safety (`PropertyForm.jsx`, `api.js`):**
   - Updated `validateInputs()` so cleared/empty required numeric fields (`""`, `null`, `undefined`) are explicitly rejected instead of being coerced to `0`.
   - Added error-message rendering under all required fields (`Garage Cars`, `Open Porch SF`, `Enclosed Porch`, `3Ssn Porch`, `Screen Porch`).
   - Added optional chaining `import.meta.env?.VITE_API_BASE_URL` in `api.js`.

---

## 3. Feature Mapping Verification

Verified programmatically against `backend/main.py` (`_build_model_input_dataframe`) and `src/prediction.py` (`get_expected_features`):
- **Column count & order:** `Exact 85 columns match: True`, `df shape: (1, 85)`.
- **Six engineered features:** Computed once on the backend (`Total SF: 2566.0`, `Total Bathrooms: 3.5`, `Total Porch SF: 61.0`, `House Age: 5`, `Years Since Remodel: 5`, `Has Garage: 1` for the sample payload), matching `src/feature_engineering.py`.
- **Missing optional features:** Omitted optional fields remain `np.nan` (`Omitted optional cols are NaN (e.g. Alley): True`) for handling by the trained pipeline's `SimpleImputer`.
- **No silent defaults on required fields:** Missing required fields are rejected by both `PropertyForm.jsx` and Pydantic (`422`).

---

## 4. API Integration & Test Results

| Check | Result | Observed Output |
|---|---|---|
| Production build (`npm run build`) | **PASSED** | `vite v6.4.6` built `dist/` in `3.96s` (`1,643` modules) |
| Vite dev server (`GET http://127.0.0.1:5173/`) | **PASSED** | `200 OK`, HTML contains `House Price Prediction System` |
| Backend health (`GET /api/health`) | **PASSED** | `200 OK` (`ExtraTreesRegressor`, `85` features) |
| Valid prediction (`POST /api/predict`) | **PASSED** | `200 OK`, `predicted_price: 184113.74` (`USD`), `total_sf: 2566.0` |
| Repeated prediction (`Gr Liv Area=2200`, `Overall Qual=8`) | **PASSED** | `200 OK`, `predicted_price: 209345.8` (`USD`), `total_sf: 3056.0` |
| Missing required input (`POST /api/predict`) | **PASSED** | `422 Unprocessable Content` |
| Invalid input (`Gr Liv Area=-100`) | **PASSED** | `422 Unprocessable Content` |
| Backend unavailable handler (`extractApiErrorMessage({})`) | **PASSED** | `"Unable to reach the prediction backend. Ensure the FastAPI server is running on http://127.0.0.1:8000."` |
| Automated Chrome UI / Console / Responsive Check | **NOT RUN** | Could not connect to Chrome (`DevToolsActivePort` missing / remote debugging not enabled) |

---

## 5. Known Limitations & Next Steps

1. **Manual Browser Verification Needed:** Because Chrome remote debugging (`DevToolsActivePort`) was unavailable in this session, interactive visual inspection in Chrome (desktop + mobile `375px` responsive layout and browser DevTools console) should be verified manually by opening `http://127.0.0.1:5173/` while both servers are running.
2. **Git Ignore:** Add `frontend/node_modules/` and `frontend/dist/` to `.gitignore` before committing.
3. **Illustrative INR Rate:** The `₹83/USD` conversion is a static illustrative rate; the model itself predicts in USD.
