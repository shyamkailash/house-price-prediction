"""
Stages 3-7: Data Preparation, Preprocessing Pipeline, and Train-Test Split
--------------------------------------------------------------------------
Prepares the feature-engineered Ames Housing dataset for Phase 4 (Linear Regression):
- Stage 3: Separates predictors (X) and target (y = SalePrice), excluding
  identifier columns (Order, PID).
- Stage 4: Investigates remaining missing values and defines appropriate
  imputation strategies for numerical and categorical features.
- Stage 5: Configures Scikit-learn OneHotEncoder with handle_unknown="ignore"
  and sparse_output=True (compatible with scikit-learn 1.9.1).
- Stage 6: Combines numerical (median imputation + StandardScaler) and
  categorical (imputation + OneHotEncoder) transformers into a reusable
  ColumnTransformer and Pipeline.
- Stage 7: Splits data (80% train / 20% test, random_state=42) BEFORE fitting
  preprocessing, fits only on X_train, transforms X_train and X_test, runs
  programmatic validation, and saves the fitted preprocessor to models/.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ames_housing_featured.csv"
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.joblib"

TARGET_COLUMN = "SalePrice"
IDENTIFIER_COLUMNS = ["Order", "PID"]
TEST_SIZE = 0.20
RANDOM_STATE = 42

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
    return pd.read_csv(data_path)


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


def build_preprocessing_pipeline(X: pd.DataFrame) -> Pipeline:
    """
    Build an unfitted, reusable Scikit-learn preprocessing pipeline for X.

    - Numerical features: median imputation -> StandardScaler
    - Absence-as-None categorical features: constant 'None' imputation -> OneHotEncoder
    - Remaining categorical features: most_frequent imputation -> OneHotEncoder
    """
    col_groups = identify_column_groups(X)

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_none_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    categorical_mode_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, col_groups["numerical"]),
            ("cat_none", categorical_none_pipeline, col_groups["categorical_none"]),
            ("cat_mode", categorical_mode_pipeline, col_groups["categorical_mode"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])


def _count_missing_values(matrix) -> int:
    """Count NaN values in either a sparse matrix or a dense numpy array."""
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


def validate_prepared_data(
    X_train_processed,
    X_test_processed,
    y_train: pd.Series,
    y_test: pd.Series,
    pipeline: Pipeline,
) -> None:
    """Run programmatic checks on the preprocessed train/test outputs."""
    if X_train_processed.shape[1] != X_test_processed.shape[1]:
        raise AssertionError(
            f"Feature dimension mismatch: train={X_train_processed.shape[1]}, "
            f"test={X_test_processed.shape[1]}"
        )

    if X_train_processed.shape[0] != len(y_train):
        raise AssertionError("X_train and y_train row counts do not match.")
    if X_test_processed.shape[0] != len(y_test):
        raise AssertionError("X_test and y_test row counts do not match.")

    train_missing = _count_missing_values(X_train_processed)
    test_missing = _count_missing_values(X_test_processed)
    if train_missing > 0 or test_missing > 0:
        raise AssertionError(
            f"Missing values remain after preprocessing: "
            f"train={train_missing}, test={test_missing}"
        )

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if len(feature_names) != X_train_processed.shape[1]:
        raise AssertionError("Feature name count does not match transformed columns.")

    for forbidden in [TARGET_COLUMN, *IDENTIFIER_COLUMNS]:
        if any(forbidden in name for name in feature_names):
            raise AssertionError(
                f"Forbidden column '{forbidden}' found in transformed feature names."
            )


def prepare_train_test_data(
    data_path: Path = FEATURED_DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_preprocessor: bool = True,
) -> dict:
    """
    Load featured data, split into train/test, fit preprocessor on X_train only,
    transform X_train and X_test, and validate outputs.
    """
    df = load_featured_dataset(data_path)
    X, y = separate_features_and_target(df)

    # Split BEFORE fitting any preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_preprocessing_pipeline(X_train)

    # Fit ONLY on training predictors, then transform both train and test
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)

    validate_prepared_data(
        X_train_processed, X_test_processed, y_train, y_test, pipeline
    )

    if save_preprocessor:
        PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, PREPROCESSOR_PATH)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "pipeline": pipeline,
        "col_groups": identify_column_groups(X),
    }


def main() -> None:
    """Execute full Stages 3-7 data preparation and print validation summary."""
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

    result = prepare_train_test_data(save_preprocessor=True)
    X_train_proc = result["X_train_processed"]
    X_test_proc = result["X_test_processed"]
    y_train = result["y_train"]
    y_test = result["y_test"]
    pipeline = result["pipeline"]

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()

    print("\n========== STAGE 7: TRAIN-TEST SPLIT & VALIDATION ==========")
    print(f"Train-test split: test_size={TEST_SIZE}, random_state={RANDOM_STATE}")
    print(f"Training records: {X_train_proc.shape[0]} ({X_train_proc.shape[0] / len(df) * 100:.1f}%)")
    print(f"Testing records:  {X_test_proc.shape[0]} ({X_test_proc.shape[0] / len(df) * 100:.1f}%)")
    print(f"X_train_processed shape: {X_train_proc.shape} (type: {type(X_train_proc).__name__})")
    print(f"X_test_processed shape:  {X_test_proc.shape} (type: {type(X_test_proc).__name__})")
    print(f"y_train shape: {y_train.shape} (unscaled)")
    print(f"y_test shape:  {y_test.shape} (unscaled)")
    print(f"Total encoded feature count: {len(feature_names)}")
    print(f"Remaining missing values (train / test): {_count_missing_values(X_train_proc)} / {_count_missing_values(X_test_proc)}")
    print(f"Saved reusable preprocessor to: {PREPROCESSOR_PATH}")
    print("\nAll Stage 7 validations passed without data leakage.")


if __name__ == "__main__":
    main()
