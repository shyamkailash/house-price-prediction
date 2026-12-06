"""
Stages 3 & 4: Feature/Target Separation and Missing-Value Strategy
------------------------------------------------------------------
Prepares the feature-engineered Ames Housing dataset for modeling:
- Stage 3: Separates predictors (X) and target (y = SalePrice), excluding
  identifier columns (Order, PID) and validating feature counts.
- Stage 4: Investigates remaining missing values and defines unfitted
  Scikit-learn SimpleImputer strategies for numerical and categorical features
  (preventing data leakage before train-test split).
"""

from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ames_housing_featured.csv"

TARGET_COLUMN = "SalePrice"
IDENTIFIER_COLUMNS = ["Order", "PID"]

# Categorical features where a missing value means the house lacks that feature
CATEGORICAL_NONE_FEATURES = [
    "Pool QC",
    "Misc Feature",
    "Alley",
    "Fence",
    "Mas Vnr Type",
    "Fireplace Qu",
    "Garage Qual",
    "Garage Cond",
    "Garage Finish",
    "Garage Type",
    "Bsmt Exposure",
    "BsmtFin Type 1",
    "BsmtFin Type 2",
    "Bsmt Cond",
    "Bsmt Qual",
]


def load_featured_dataset(data_path: Path = FEATURED_DATA_PATH) -> pd.DataFrame:
    """Load the feature-engineered dataset from disk."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Featured dataset not found: {data_path}")
    df = pd.read_csv(data_path)
    return df


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    id_cols: list[str] = IDENTIFIER_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor matrix X and target series y, excluding identifiers."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    if df.columns.duplicated().any():
        dup_cols = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns detected: {dup_cols}")

    columns_to_drop = [col for col in id_cols if col in df.columns] + [target_col]
    X = df.drop(columns=columns_to_drop).copy()
    y = df[target_col].copy()

    # Safety assertions
    if target_col in X.columns:
        raise AssertionError(f"Target '{target_col}' must not be present in X.")
    for col in id_cols:
        if col in X.columns:
            raise AssertionError(f"Identifier '{col}' must not be present in X.")
    if y.isnull().any():
        raise ValueError("Target variable contains missing values.")

    return X, y


def identify_column_groups(X: pd.DataFrame) -> dict[str, list[str]]:
    """Automatically classify numerical and categorical columns in X."""
    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    categorical_none_cols = [
        col for col in categorical_cols if col in CATEGORICAL_NONE_FEATURES
    ]
    categorical_mode_cols = [
        col for col in categorical_cols if col not in CATEGORICAL_NONE_FEATURES
    ]

    return {
        "numerical": numerical_cols,
        "categorical": categorical_cols,
        "categorical_none": categorical_none_cols,
        "categorical_mode": categorical_mode_cols,
    }


def investigate_missing_values(X: pd.DataFrame) -> pd.Series:
    """Inspect and summarize remaining missing values in X."""
    missing_series = X.isnull().sum()
    missing_series = missing_series[missing_series > 0].sort_values(ascending=False)

    print("\n========== MISSING VALUE INVESTIGATION (X) ==========")
    if missing_series.empty:
        print("No missing values detected in X.")
    else:
        print(f"Columns with missing values: {len(missing_series)}")
        print(missing_series.to_string())

    if "Garage Yr Blt" in X.columns:
        missing_garage_yr = X["Garage Yr Blt"].isnull()
        print(f"\nGarage Yr Blt missing count: {int(missing_garage_yr.sum())}")
        if "Garage Type" in X.columns:
            # Note: pd.read_csv parses 'None' as NaN unless keep_default_na=False
            has_recorded_type = X.loc[missing_garage_yr, "Garage Type"].notnull()
            print(
                f"  - Without recorded Garage Type (no garage): "
                f"{int((~has_recorded_type).sum())}"
            )
            print(
                f"  - With recorded Garage Type: "
                f"{int(has_recorded_type.sum())}"
            )

    return missing_series


def create_missing_value_imputers() -> dict[str, SimpleImputer]:
    """Create unfitted SimpleImputer instances for each feature group."""
    return {
        "numerical": SimpleImputer(strategy="median"),
        "categorical_none": SimpleImputer(strategy="constant", fill_value="None"),
        "categorical_mode": SimpleImputer(strategy="most_frequent"),
    }


def main() -> None:
    """Validate Stage 3 (X/y separation) and Stage 4 (missing-value strategy)."""
    df = load_featured_dataset()
    print(f"Loaded featured dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    X, y = separate_features_and_target(df)
    col_groups = identify_column_groups(X)

    print("\n========== STAGE 3: FEATURE & TARGET SEPARATION ==========")
    print(f"Excluded identifiers: {IDENTIFIER_COLUMNS}")
    print(f"Target variable: {TARGET_COLUMN} (shape: {y.shape})")
    print(f"Predictor matrix X shape: {X.shape}")
    print(f"Numerical features: {len(col_groups['numerical'])}")
    print(f"Categorical features: {len(col_groups['categorical'])}")
    print(f"  - Absence-as-None categorical: {len(col_groups['categorical_none'])}")
    print(f"  - Mode-imputed categorical: {len(col_groups['categorical_mode'])}")

    investigate_missing_values(X)
    imputers = create_missing_value_imputers()
    print("\nConfigured unfitted imputers (to be fit only on X_train):")
    for name, imputer in imputers.items():
        print(f"  - {name}: {imputer}")

    print("\nStage 3 & 4 validation passed.")


if __name__ == "__main__":
    main()
