# Phase 6 – Stage 4 Report: React Frontend Development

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

## 2. Components & Pages Created

- **`Navbar.jsx`:** Sticky navigation bar with project title, page switching (`Home`, `Estimate Price`), and live backend health status pill (`API Online` / `API Offline`).
- **`LandingPage.jsx`:** Real-estate valuation hero, model summary cards populated from `GET /api/model-info` (`ExtraTreesRegressor`, R², Holdout RMSE, 85 features), capability highlights, experimental disclaimer, and CTA button.
- **`PropertyForm.jsx`:** Organized into 4 logical `<fieldset>` sections (*Location & Lot*, *Living Area & Bathrooms*, *Quality, Condition & Age*, *Garage & Porch Details*), required-field indicators (`*`), `Central Air` checkbox, dropdowns populated exclusively with exact categories extracted from `models/best_house_price_model.joblib`, and client-side validation prior to submission.
- **`PredictionResult.jsx`:** Displays the estimated property value prominently in Indian Rupees (`₹`, `en-IN` formatting at `₹83/USD`) alongside the exact raw USD model output, the 6 computed engineered features returned by the API, submitted property summary, and loading/error states.
- **`PredictorPage.jsx`:** Responsive two-column layout (collapsing to single-column below `900px`) coordinating `PropertyForm` and `PredictionResult`.

---

## 3. API Integration Details

- **Centralized Axios Client (`src/services/api.js`):**
  - `checkHealth()` → `GET /api/health`
  - `getModelInfo()` → `GET /api/model-info`
  - `predictHousePrice(payload)` → `POST /api/predict`
- **Error Handling (`extractApiErrorMessage`):** Distinguishes backend-unavailable network errors (`!error.response`) from FastAPI `422` validation errors and displays clear messages in the UI.
- **Vite Proxy (`vite.config.js`):** Configured `/api` proxy to `http://127.0.0.1:8000` for local development.

---

## 4. Test Results

- **Production Build Test (`npm run build`):** **PASSED**
  - Vite v6.4.6 transformed 1,643 modules in `3.31s` (`dist/index.html`, `dist/assets/index-Bka4HhNm.css`, `dist/assets/index-Pv8lH4ci.js`).
- **Live Dev Server & Interactive E2E Testing:** Ready to run locally with both servers:
  ```powershell
  # Terminal 1 – FastAPI Backend
  .\venv\Scripts\python.exe -m uvicorn backend.main:app --reload

  # Terminal 2 – Vite React Frontend
  cd frontend; npm run dev
  ```

---

## 5. Known Limitations

1. **Currency Conversion:** The underlying Ames Housing model predicts `SalePrice` in USD; the `₹` display applies a fixed illustrative conversion factor (`₹83/USD`) while showing the exact raw USD prediction below it.
2. **Git Ignore Note:** `frontend/node_modules/` and `frontend/dist/` should be added to `.gitignore` before committing.
3. **Browser E2E Verification:** `vite build` was verified; live browser interaction against the running FastAPI + Vite servers has not yet been executed in this session.
