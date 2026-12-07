# Phase 6 Architecture & Design – House Price Prediction Application

## 1. Application Overview

The Phase 6 application provides an interactive **Streamlit** web interface for estimating residential house prices (`SalePrice` in USD) based on the Ames Housing dataset. Users enter property characteristics (location, square footage, quality ratings, construction/remodel years, bathrooms, garage, and porch details), and the application computes the required engineered features and runs inference through the saved Phase 5 optimized **ExtraTreesRegressor** pipeline (`models/best_house_price_model.joblib`).

> **Scope & Disclaimer:** This application is an experimental machine learning demonstration trained on historical Ames, Iowa housing sales (2006–2010). It is **not** a production real-estate appraisal tool and has not undergone commercial or financial validation.

---

## 2. Application Architecture

The application follows a clean two-layer separation between **UI presentation** and **ML inference/data preparation**:

```text
house-price-prediction/
├── app.py                                      # Streamlit UI layer (inputs, layout, display)
├── src/
│   └── prediction.py                           # Inference layer (model loading, validation, feature prep)
├── models/
│   ├── best_house_price_model.joblib           # Read-only Phase 5 Pipeline (preprocessor + ExtraTrees)
│   └── best_house_price_model_metadata.json    # Read-only model & evaluation metadata
└── reports/
    └── phase_6_architecture.md                 # This architecture specification
```

### Component Responsibilities
1. **`app.py` (Streamlit Entry Point):**
   - Renders page layout, sidebar model summary, grouped input widgets, and optional advanced inputs.
   - Calls `src/prediction.py` functions to validate inputs, compute engineered features, and obtain the predicted price.
   - Displays formatted USD output, computed feature summary, and user-friendly error/warning messages.
   - Contains **no** model training, fitting, or raw file-parsing logic.
2. **`src/prediction.py` (Prediction & Feature Preparation Module):**
   - Loads `models/best_house_price_model.joblib` and `models/best_house_price_model_metadata.json` (read-only).
   - Extracts expected column names (`ct.feature_names_in_`) and valid training categories (`OneHotEncoder.categories_`) directly from the saved pipeline.
   - Validates user inputs, computes the 6 engineered features, constructs a single-row `pd.DataFrame` with the exact 85 columns in training order, and executes `pipeline.predict(input_df)`.

---

## 3. Prediction Workflow

```text
User Inputs (Streamlit UI)
        │
        ▼
[1] Input Validation (types, ranges, allowed categories)
        │
        ▼
[2] Feature Engineering (compute 6 derived features)
        │
        ▼
[3] Schema Alignment (build 1-row DataFrame with exact 85 columns;
    unprovided optional fields set to np.nan for pipeline imputation)
        │
        ▼
[4] Saved Pipeline Inference: model.predict(input_df)
    ├── preprocessor: ColumnTransformer (num + cat_none + cat_mode)
    └── model: ExtraTreesRegressor (fitted in Phase 5)
        │
        ▼
[5] Output Validation & Display (finite USD estimate + feature summary)
```

---

## 4. Model Integration Strategy

Inspection of `models/best_house_price_model.joblib` and `models/best_house_price_model_metadata.json` confirmed:

- **Pipeline structure:** `Pipeline(steps=[('preprocessor', Pipeline(...)), ('model', ExtraTreesRegressor(...))])`
- **Inner `ColumnTransformer`:** `n_features_in_ = 85`, matching `data/processed/ames_housing_featured.csv` (excluding `Order`, `PID`, `SalePrice`) in exact column order.
- **Selected Estimator (`ExtraTreesRegressor`):**
  - `n_estimators = 100`, `max_depth = 20`, `max_features = 0.8`, `min_samples_leaf = 4`, `min_samples_split = 2`, `random_state = 42`.
- **Recorded Holdout Metrics (from `best_house_price_model_metadata.json`):**
  - `MAE`: `$15,613.13`
  - `MSE`: `741,019,753.59`
  - `RMSE`: `$27,221.68`
  - `R²`: `0.907575`

**Integration Rules:**
- Load `models/best_house_price_model.joblib` directly via `joblib.load()` (cached in Streamlit with `@st.cache_resource`).
- Do **not** load `models/preprocessor.joblib` separately, because the complete `best_house_price_model.joblib` pipeline already includes its fitted preprocessor.
- Never call `.fit()` or `.fit_transform()` at runtime.

---

## 5. Input Feature Requirements

The saved pipeline requires **85 raw predictor columns** (and **must not** receive `Order`, `PID`, or `SalePrice`):

### A. Numerical Columns (42 total = 36 raw + 6 engineered)
- **36 Raw Numerical Columns:**
  `MS SubClass`, `Lot Frontage`, `Lot Area`, `Overall Qual`, `Overall Cond`, `Year Built`, `Year Remod/Add`, `Mas Vnr Area`, `BsmtFin SF 1`, `BsmtFin SF 2`, `Bsmt Unf SF`, `Total Bsmt SF`, `1st Flr SF`, `2nd Flr SF`, `Low Qual Fin SF`, `Gr Liv Area`, `Bsmt Full Bath`, `Bsmt Half Bath`, `Full Bath`, `Half Bath`, `Bedroom AbvGr`, `Kitchen AbvGr`, `TotRms AbvGrd`, `Fireplaces`, `Garage Yr Blt`, `Garage Cars`, `Garage Area`, `Wood Deck SF`, `Open Porch SF`, `Enclosed Porch`, `3Ssn Porch`, `Screen Porch`, `Pool Area`, `Misc Val`, `Mo Sold`, `Yr Sold`.
- **6 Engineered Numerical Columns** (computed automatically):
  `Total SF`, `Total Bathrooms`, `Total Porch SF`, `House Age`, `Years Since Remodel`, `Has Garage`.

### B. Categorical Columns (43 total = 15 `cat_none` + 28 `cat_mode`)
- **15 Absence-as-`"None"` Columns (`cat_none`, imputed with `"None"`):**
  `Alley`, `Mas Vnr Type`, `Bsmt Qual`, `Bsmt Cond`, `Bsmt Exposure`, `BsmtFin Type 1`, `BsmtFin Type 2`, `Fireplace Qu`, `Garage Type`, `Garage Finish`, `Garage Qual`, `Garage Cond`, `Pool QC`, `Fence`, `Misc Feature`.
- **28 Standard Categorical Columns (`cat_mode`, imputed with training mode):**
  `MS Zoning`, `Street`, `Lot Shape`, `Land Contour`, `Utilities`, `Lot Config`, `Land Slope`, `Neighborhood`, `Condition 1`, `Condition 2`, `Bldg Type`, `House Style`, `Roof Style`, `Roof Matl`, `Exterior 1st`, `Exterior 2nd`, `Exter Qual`, `Exter Cond`, `Foundation`, `Heating`, `Heating QC`, `Central Air`, `Electrical`, `Kitchen Qual`, `Functional`, `Paved Drive`, `Sale Type`, `Sale Condition`.

### Default Value Strategy (No Invented Defaults & No Test-Set Leakage)
To keep the UI practical while avoiding arbitrary invented defaults or test-set leakage:
1. **Primary UI Inputs:** High-impact features (`Neighborhood`, `Gr Liv Area`, `Total Bsmt SF`, `1st Flr SF`, `2nd Flr SF`, `Overall Qual`, `Overall Cond`, `Year Built`, `Year Remod/Add`, `Yr Sold`, `Full Bath`, `Half Bath`, `Bedroom AbvGr`, `TotRms AbvGrd`, `Garage Cars`, `Garage Area`, `Garage Type`, `Lot Area`, `Kitchen Qual`, `Exter Qual`, `Central Air`, `Fireplaces`, porch areas) are explicitly collected from the user.
2. **Optional / Unspecified Features:** Any of the remaining 85 columns not explicitly entered by the user are passed as `np.nan`. Because `best_house_price_model.joblib` contains the Phase 3 `SimpleImputer` fitted strictly on the 2,344 training records, the pipeline automatically fills:
   - Missing numericals with their **training median**,
   - Missing `cat_none` features with **`"None"`**,
   - Missing `cat_mode` features with their **training mode**.
3. **Garage Consistency Rule:** If `Garage Area == 0` (or `Garage Type == "None"`), `Garage Cars` is set to `0` and `Garage Finish`/`Garage Qual`/`Garage Cond` default to `"None"` (`np.nan` in `cat_none`).

---

## 6. Feature Engineering Requirements

`src/prediction.py` must replicate the exact Phase 3 formulas from `src/feature_engineering.py`:

| Engineered Feature | Formula |
|---|---|
| `Total SF` | `Gr Liv Area + Total Bsmt SF` |
| `Total Bathrooms` | `Full Bath + 0.5 * Half Bath + Bsmt Full Bath + 0.5 * Bsmt Half Bath` |
| `Total Porch SF` | `Open Porch SF + Enclosed Porch + 3Ssn Porch + Screen Porch` |
| `House Age` | `max(0, Yr Sold - Year Built)` |
| `Years Since Remodel` | `max(0, Yr Sold - Year Remod/Add)` |
| `Has Garage` | `1 if Garage Area > 0 else 0` |

---

## 7. Input Validation Strategy

1. **Range & Domain Checks:**
   - `Gr Liv Area > 0`, `Lot Area > 0`, `1st Flr SF >= 0`, `2nd Flr SF >= 0`, `Total Bsmt SF >= 0`.
   - `Overall Qual` and `Overall Cond` constrained to integers `1–10`.
   - `Year Built` and `Year Remod/Add` in reasonable bounds (`1870–2030`); `Mo Sold` in `1–12`; `Yr Sold >= 2006`.
   - Non-negative counts for `Bedroom AbvGr`, `Full Bath`, `Half Bath`, `Bsmt Full Bath`, `Bsmt Half Bath`, `Fireplaces`, `Garage Cars`.
   - If `Yr Sold < Year Built` or `Yr Sold < Year Remod/Add`, warn the user and clip computed age at `0` (matching Phase 3).
2. **Category Validation:**
   - Dropdown options in Streamlit are populated directly from `OneHotEncoder.categories_` inside the saved pipeline, preventing typos or unseen-category surprises.
3. **Pre-Inference Schema Assertion:**
   - Verify `list(input_df.columns) == list(expected_feature_names)` (85 columns, exact order) before calling `pipeline.predict(input_df)`.

---

## 8. Error Handling Strategy

- **Missing Artifacts:** If `best_house_price_model.joblib` or `best_house_price_model_metadata.json` is missing, raise a descriptive `FileNotFoundError` and display `st.error(...)` in `app.py`.
- **Validation Failures:** Raise `ValueError` with field-level details; `app.py` catches it and shows `st.warning` / `st.error` without a Python traceback.
- **Inference Output Guard:** Verify the returned prediction is a finite, non-negative number (`np.isfinite(pred) and pred >= 0`) before formatting.

---

## 9. Proposed Streamlit Interface Layout

1. **Top Header & Disclaimer:** Application title, brief instructions, and experimental-scope notice.
2. **Sidebar:**
   - Model Information Card (from `best_house_price_model_metadata.json`: `ExtraTrees`, `R² = 0.9076`, `RMSE = $27,222`, `MAE = $15,613`, `2,344` training rows).
   - Illustrative Quick-Fill Presets (e.g., *Typical Single-Family*, *Starter Home*, *Large Modern Home* — synthetic examples, not test-set rows).
3. **Main Input Form (`st.form`):**
   - **Section 1 – Location & Lot:** `Neighborhood`, `MS Zoning`, `Lot Area`, `Lot Config`, `House Style`, `Bldg Type`.
   - **Section 2 – Living Area & Rooms:** `Gr Liv Area`, `1st Flr SF`, `2nd Flr SF`, `Total Bsmt SF`, `Bedroom AbvGr`, `TotRms AbvGrd`, `Full Bath`, `Half Bath`, `Bsmt Full Bath`, `Bsmt Half Bath`.
   - **Section 3 – Quality, Age & Amenities:** `Overall Qual`, `Overall Cond`, `Year Built`, `Year Remod/Add`, `Yr Sold`, `Kitchen Qual`, `Exter Qual`, `Central Air`, `Fireplaces`, `Garage Type`, `Garage Cars`, `Garage Area`, `Open Porch SF`, `Enclosed Porch`.
   - **Section 4 – Advanced / Optional Details (`st.expander`):** Remaining optional fields (defaulting to pipeline training imputation if left unset).
4. **Prediction Output Panel:**
   - Primary metric card: **Estimated SalePrice** formatted in USD (e.g., `$215,400`).
   - Transparent summary table of the 6 computed engineered features (`Total SF`, `Total Bathrooms`, `Total Porch SF`, `House Age`, `Years Since Remodel`, `Has Garage`).

---

## 10. Security and Reliability Considerations

- **Read-only model loading:** No write operations to `models/` or `data/` during app execution.
- **No dynamic code execution:** No `eval()`, `exec()`, or untrusted file uploads.
- **Deterministic inference:** `ExtraTreesRegressor` predictions are deterministic for identical inputs.
- **Dependency isolation:** Uses `pathlib` relative paths and runs within `venv/`.

---

## 11. Phase 6 Implementation Stages

1. **Stage 1 – Application Architecture & Design** *(Current)*: Inspect saved pipeline/metadata and produce `reports/phase_6_architecture.md`.
2. **Stage 2 – Prediction & Feature Preparation Module (`src/prediction.py`)**: Implement model loading, category extraction, validation, feature engineering, and inference; validate with programmatic tests.
3. **Stage 3 – Streamlit Application (`app.py`)**: Implement the interactive UI wired to `src/prediction.py` and verify startup/rendering.
4. **Stage 4 – Final Integration Testing & Phase 6 Documentation**: Run end-to-end tests, verify all Phase 1–5 artifacts remain untouched, and document usage in `README.md` / Phase 6 report.
