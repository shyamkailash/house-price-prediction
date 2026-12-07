# Phase 6 – Stage 2 Report: Model Loading and Validation

## 1. Objective

Implement a read-only, framework-agnostic model loading, metadata verification, and pipeline inspection module in `src/prediction.py` for the saved Phase 5 pipeline (`models/best_house_price_model.joblib`), without introducing Streamlit/FastAPI endpoints, user input forms, or retraining logic.

---

## 2. Implementation Details (`src/prediction.py`)

- **Dynamic Path Management:** Uses `pathlib.Path` relative to `PROJECT_ROOT = Path(__file__).resolve().parent.parent` for `models/best_house_price_model.joblib` and `models/best_house_price_model_metadata.json` (no hardcoded absolute Windows paths).
- **Cached Model Loading (`load_model`):** Uses `@lru_cache(maxsize=2)` keyed by resolved path so repeated calls return the same loaded `Pipeline` object without reloading from disk. Raises explicit `FileNotFoundError`, `RuntimeError`, or `TypeError` on missing, corrupted, or invalid artifacts.
- **Metadata Verification (`load_model_metadata`):** Parses `models/best_house_price_model_metadata.json`, validates required keys (`model_name`, `raw_feature_count`, `training_rows`, `metrics`), and raises `FileNotFoundError` / `ValueError` on missing or malformed JSON.
- **Dynamic Pipeline Inspection & Validation:**
  - `get_expected_features()` extracts all 85 expected column names dynamically from `ColumnTransformer.feature_names_in_`.
  - `get_transformer_columns()` extracts column lists per transformer (`num`, `cat_none`, `cat_mode`).
  - `get_categorical_categories()` extracts known categories from each `OneHotEncoder.categories_` for all 43 categorical features.
  - `get_model_info()` and `validate_model()` verify step names, fitted `ExtraTreesRegressor`, exact feature counts (`85` total = `42` numerical + `43` categorical), and consistency with `best_house_price_model_metadata.json`.
- **Safety & Isolation:** Zero Streamlit or FastAPI dependencies; no `.fit()` calls; Phase 4 Linear Regression model is not loaded; Phase 1–5 files remain untouched.

---

## 3. Validation Results

Command executed:

```powershell
.\venv\Scripts\python.exe src/prediction.py
```

Observed results:
- **Model loaded:** `models/best_house_price_model.joblib` (`Pipeline` with steps `['preprocessor', 'model']`)
- **Final estimator:** `ExtraTreesRegressor` (fitted)
- **Expected input features:** `85` (`42` numerical + `43` categorical: `15` `cat_none`, `28` `cat_mode`)
- **Categorical categories extracted:** `43` features (e.g., `Neighborhood` has `28` categories)
- **Metadata consistency:** `PASSED` (`model_name='ExtraTrees'`, `raw_feature_count=85`, `training_rows=2344`)
- **Caching check:** `PASSED` (repeated `load_model()` returns identical object)
- **Missing-file error check:** `PASSED` (`FileNotFoundError` raised with clear diagnostic message)

---

## 4. Errors Encountered & Unresolved Issues

- **Errors encountered:** None during `src/prediction.py` execution. (`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` are set via `os.environ.setdefault` at module import to prevent Windows OpenBLAS thread-pool allocation issues.)
- **Unresolved issues:** None blocking Stage 3. Note that `reports/phase_6_architecture.md` (created in Stage 1) referenced a Streamlit UI, whereas the backend direction is now FastAPI + React; Stage 3/4 will implement FastAPI endpoints and React UI on top of this framework-agnostic `src/prediction.py` module.
