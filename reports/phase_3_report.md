# Phase 3 Report – Feature Engineering and Data Preparation

## 1. Phase 3 Objectives

Phase 3 prepared the cleaned Ames Housing dataset (`data/processed/ames_housing_cleaned.csv`, 2,930 rows × 82 columns) for Linear Regression modeling in Phase 4 without training any model yet. Specifically, Phase 3 accomplished:

1. Investigation of unusually large houses, low price-per-square-foot records, and atypical quality/year/sale-condition combinations.
2. Creation of six domain-specific engineered features while preserving all original columns.
3. Separation of predictor variables (`X`) and target variable (`y = SalePrice`) with identifier exclusion.
4. Leakage-free missing-value imputation inside a Scikit-learn preprocessing pipeline.
5. Automatic numerical/categorical feature detection and One-Hot Encoding.
6. Numerical median imputation and standard scaling combined with categorical preprocessing in a reusable `ColumnTransformer` + `Pipeline`.
7. Train-test splitting (80% / 20%) prior to fitting preprocessing, followed by programmatic validation.

---

## 2. Unusual Record Investigation

Script: `src/investigate_large_houses.py`  
Output: `reports/large_house_investigation.csv`

Across the 2,930 records, **60 unique records** were flagged across three criteria (without automatic deletion):

- **Houses with `Gr Liv Area > 4,000` sq. ft. (5 records):**
  - `Order 1499` (Edwards, 5,642 sq. ft., Overall Qual 10, Year Built 2008, Yr Sold 2008, `Partial` / `New`, `SalePrice = $160,000`, `$28.36/sq. ft.`)
  - `Order 2181` (Edwards, 5,095 sq. ft., Overall Qual 10, Year Built 2008, Yr Sold 2007, `Partial` / `New`, `SalePrice = $183,850`, `$36.08/sq. ft.`)
  - `Order 2182` (Edwards, 4,676 sq. ft., Overall Qual 10, Year Built 2007, Yr Sold 2007, `Partial` / `New`, `SalePrice = $184,750`, `$39.51/sq. ft.`)
  - `Order 1761` (NoRidge, 4,476 sq. ft., Overall Qual 10, Year Built 1996, Yr Sold 2007, `Abnorml`, `SalePrice = $745,000`, `$166.44/sq. ft.`)
  - `Order 1768` (NoRidge, 4,316 sq. ft., Overall Qual 10, Year Built 1994, Yr Sold 2007, `Normal`, `SalePrice = $755,000`, `$174.93/sq. ft.`)
- **Unusually low `SalePrice` relative to living area (21 records):** Includes both the three Edwards partial-sale homes and older/distressed (`Abnorml` or low `Overall Qual`) homes in `OldTown` and `IDOTRR` (down to `$15.37/sq. ft.`).
- **Unusual quality, construction year, and sale condition combinations (41 records):**
  - 1 record (`Order 2181`) has `Yr Sold` (2007) < `Year Built` (2008), a genuine pre-completion `Partial` sale.
  - 3 records (`Order 1703`, `2181`, `2182`) have `Yr Sold` < `Year Remod/Add`, all `Partial` sales.

**Conclusion:** All flagged records represent genuine observations (partial/new-construction transactions, distressed/abnormal sales, or luxury homes) rather than data entry errors. None were deleted automatically.

---

## 3. Features Created and Their Calculations

Script: `src/feature_engineering.py`  
Output: `data/processed/ames_housing_featured.csv` (2,930 rows × 88 columns)

| New Feature | Calculation | Summary (Min / Median / Max) |
|---|---|---|
| `Total SF` | `Gr Liv Area + Total Bsmt SF` | 334.0 / 2,452.0 / 11,752.0 |
| `Total Bathrooms` | `Full Bath + 0.5 * Half Bath + Bsmt Full Bath + 0.5 * Bsmt Half Bath` | 1.0 / 2.0 / 7.0 |
| `Total Porch SF` | `Open Porch SF + Enclosed Porch + 3Ssn Porch + Screen Porch` | 0.0 / 50.0 / 1,207.0 |
| `House Age` | `(Yr Sold - Year Built).clip(lower=0)` | 0.0 / 34.0 / 136.0 |
| `Years Since Remodel` | `(Yr Sold - Year Remod/Add).clip(lower=0)` | 0.0 / 15.0 / 60.0 |
| `Has Garage` | `1 if Garage Area > 0 else 0` | 0 / 1 / 1 (mean 0.946) |

- All 82 original columns were preserved.
- Pre-completion `Partial` sales with `Yr Sold < Year Built` (1 record) and `Yr Sold < Year Remod/Add` (3 records) were investigated and clipped at `0` to prevent invalid negative ages.
- Zero missing values exist in any of the 6 engineered features.

---

## 4. Features Excluded and Justification

- **Target variable (`SalePrice`):** Separated into `y` and excluded from `X` to prevent target leakage.
- **Identifier columns (`Order`, `PID`):** Excluded from `X` because they are arbitrary row/parcel identifiers with no generalizable predictive relationship to house price.
- **Resulting `X` dimensions:** 2,930 rows × 85 predictor features (42 numerical, 43 categorical), with 0 duplicate columns.

---

## 5. Missing-Value Handling Strategy

When `ames_housing_featured.csv` is loaded via `pandas.read_csv()`, 16 columns in `X` contain missing values:
- **15 absence-of-feature categorical columns** (`Pool QC`, `Misc Feature`, `Alley`, `Fence`, `Mas Vnr Type`, `Fireplace Qu`, `Garage Type`, `Garage Finish`, `Garage Qual`, `Garage Cond`, `Bsmt Qual`, `Bsmt Cond`, `Bsmt Exposure`, `BsmtFin Type 1`, `BsmtFin Type 2`): Missing values represent the absence of that feature (e.g., no garage, no basement, no pool). Imputed with `SimpleImputer(strategy="constant", fill_value="None")`.
- **1 numerical column (`Garage Yr Blt`, 159 missing):**
  - 157 records have no recorded `Garage Type` (no garage).
  - 2 records have `Garage Type = Detchd` (one with `Garage Cars = 1, Garage Area = 360`; one with `Garage Cars = 0, Garage Area = 0`).
  - Rather than filling with `0` (which would severely distort year scale in Linear Regression), `Garage Yr Blt` is imputed with the training median inside the pipeline, while `Has Garage` and `Garage Type = "None"` preserve the absence-of-garage signal.
- **Remaining 28 categorical columns:** Imputed with `SimpleImputer(strategy="most_frequent")` inside the pipeline to handle any missing values safely.

All imputers are fit **only on `X_train`** after the train-test split.

---

## 6. Numerical Preprocessing

- **Columns:** 42 numerical features (automatically selected via `select_dtypes(include=["number"])`).
- **Pipeline:**
  1. `SimpleImputer(strategy="median")`
  2. `StandardScaler()`
- **Target (`SalePrice`):** Left unscaled.

---

## 7. Categorical Preprocessing

- **Columns:** 43 categorical features (automatically selected via `select_dtypes(include=["object", "string", "category"])`), divided into:
  - 15 absence-as-`None` categorical features (`SimpleImputer(strategy="constant", fill_value="None")`)
  - 28 standard categorical features (`SimpleImputer(strategy="most_frequent")`)
- No arbitrary ordinal integer labels were assigned to nominal categorical features.

---

## 8. Encoding and Scaling Methods

- **Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=True)` (verified compatible with `scikit-learn 1.9.1`).
  - `handle_unknown="ignore"` safely handles unseen categories in validation/test data.
  - `sparse_output=True` avoids unnecessary RAM consumption.
- **Scaling:** `StandardScaler()` applied to all 42 numerical features.
- **Composition:** Combined via `ColumnTransformer(..., remainder="drop", verbose_feature_names_out=True)` inside a Scikit-learn `Pipeline`, saved to `models/preprocessor.joblib` for reuse in Phase 4.

---

## 9. Train-Test Split Details

- **Function:** `sklearn.model_selection.train_test_split`
- **Configuration:** `test_size=0.20`, `random_state=42`
- **Order of operations:** Split performed **before** fitting any imputer, scaler, or encoder. The preprocessing pipeline was fit exclusively on `X_train` via `fit_transform(X_train)` and applied to `X_test` via `transform(X_test)`.

---

## 10. Final Training and Testing Dimensions

- **Training predictors (`X_train_processed`):** `(2344, 321)` (`scipy.sparse.csr_matrix`, 80.0% of records)
- **Testing predictors (`X_test_processed`):** `(586, 321)` (`scipy.sparse.csr_matrix`, 20.0% of records)
- **Training target (`y_train`):** `(2344,)` (unscaled)
- **Testing target (`y_test`):** `(586,)` (unscaled)
- **Total encoded features:** 321

---

## 11. Validation Results

Programmatic validation in `src/prepare_data.py` confirmed:
- Featured dataset exists and loads cleanly (`2930 × 88`).
- `Order`, `PID`, and `SalePrice` are excluded from `X` and absent from all 321 transformed feature names.
- `X_train_processed` and `X_test_processed` have identical feature dimensions (`321`).
- Row counts match between `X_train_processed` / `y_train` (`2344`) and `X_test_processed` / `y_test` (`586`).
- Remaining missing values after preprocessing: `0` in train, `0` in test.
- No data leakage: preprocessing transformers were fit strictly on `X_train`.

---

## 12. Important Technical Decisions

1. **Retained flagged unusual records:** Rather than deleting the 3 large Edwards `Partial` sales or other outliers in Phase 3, they were documented in `reports/large_house_investigation.csv` so modeling experiments in Phase 4 can evaluate their impact explicitly.
2. **Clipped negative raw ages at 0:** Prevented invalid `-1` values in `House Age` and `Years Since Remodel` caused by pre-completion `Partial` sales (`Yr Sold < Year Built` / `Year Remod/Add`).
3. **Handled CSV `"None"` parsing explicitly:** Because `pd.read_csv()` parses `"None"` as `NaN` by default, the preprocessing pipeline explicitly imputes the 15 absence-of-feature categorical columns back to `"None"` inside `ColumnTransformer`, making the pipeline self-contained and reproducible.
4. **Sparse matrix output:** Used `sparse_output=True` on `OneHotEncoder` to keep memory usage low across 321 encoded columns.

---

## 13. Conclusion

Phase 3 is complete. The dataset has been investigated, enriched with six validated features, split cleanly without data leakage, and transformed through a reusable Scikit-learn preprocessing pipeline (`models/preprocessor.joblib`). The project is ready for Phase 4 (Linear Regression model training and evaluation).
