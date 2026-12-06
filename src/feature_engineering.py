"""
Stage 2: Feature Creation (Feature Engineering)
---------------------------------------------
Creates domain-specific features from the cleaned Ames Housing dataset:
1. Total SF            = Gr Liv Area + Total Bsmt SF
2. Total Bathrooms     = Full Bath + 0.5 * Half Bath + Bsmt Full Bath + 0.5 * Bsmt Half Bath
3. Total Porch SF      = Open Porch SF + Enclosed Porch + 3Ssn Porch + Screen Porch
4. House Age           = Yr Sold - Year Built (clipped at 0 after investigating pre-completion sales)
5. Years Since Remodel = Yr Sold - Year Remod/Add (clipped at 0 after investigating pre-completion sales)
6. Has Garage          = 1 if Garage Area > 0, else 0

Preserves all original columns and saves the output to:
    data/processed/ames_housing_featured.csv
"""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ames_housing_cleaned.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ames_housing_featured.csv"

REQUIRED_SOURCE_COLUMNS = [
    "Gr Liv Area",
    "Total Bsmt SF",
    "Full Bath",
    "Half Bath",
    "Bsmt Full Bath",
    "Bsmt Half Bath",
    "Open Porch SF",
    "Enclosed Porch",
    "3Ssn Porch",
    "Screen Porch",
    "Yr Sold",
    "Year Built",
    "Year Remod/Add",
    "Garage Area",
]

ENGINEERED_FEATURES = [
    "Total SF",
    "Total Bathrooms",
    "Total Porch SF",
    "House Age",
    "Years Since Remodel",
    "Has Garage",
]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a copy of the cleaned dataset."""
    missing_cols = [col for col in REQUIRED_SOURCE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required source columns: {missing_cols}")

    featured_df = df.copy()

    # 1. Total Square Footage (above ground + basement)
    featured_df["Total SF"] = (
        featured_df["Gr Liv Area"].fillna(0) + featured_df["Total Bsmt SF"].fillna(0)
    )

    # 2. Total Bathrooms (full baths count as 1.0, half baths as 0.5)
    featured_df["Total Bathrooms"] = (
        featured_df["Full Bath"].fillna(0)
        + 0.5 * featured_df["Half Bath"].fillna(0)
        + featured_df["Bsmt Full Bath"].fillna(0)
        + 0.5 * featured_df["Bsmt Half Bath"].fillna(0)
    )

    # 3. Total Porch Square Footage
    featured_df["Total Porch SF"] = (
        featured_df["Open Porch SF"].fillna(0)
        + featured_df["Enclosed Porch"].fillna(0)
        + featured_df["3Ssn Porch"].fillna(0)
        + featured_df["Screen Porch"].fillna(0)
    )

    # 4. House Age at time of sale (investigate negative values from pre-completion sales)
    raw_house_age = featured_df["Yr Sold"] - featured_df["Year Built"]
    neg_house_age_count = int((raw_house_age < 0).sum())
    if neg_house_age_count > 0:
        print(
            f"Note: {neg_house_age_count} record(s) have Yr Sold < Year Built "
            "(pre-completion Partial sale). Clipping House Age at 0."
        )
    featured_df["House Age"] = raw_house_age.clip(lower=0)

    # 5. Years Since Remodel at time of sale
    raw_remodel_age = featured_df["Yr Sold"] - featured_df["Year Remod/Add"]
    neg_remodel_count = int((raw_remodel_age < 0).sum())
    if neg_remodel_count > 0:
        print(
            f"Note: {neg_remodel_count} record(s) have Yr Sold < Year Remod/Add "
            "(pre-completion Partial sale). Clipping Years Since Remodel at 0."
        )
    featured_df["Years Since Remodel"] = raw_remodel_age.clip(lower=0)

    # 6. Binary Garage Indicator
    featured_df["Has Garage"] = (featured_df["Garage Area"].fillna(0) > 0).astype(int)

    return featured_df


def validate_engineered_features(df: pd.DataFrame) -> None:
    """Validate that engineered features have no missing or invalid values."""
    print("\n========== ENGINEERED FEATURES VALIDATION ==========")
    missing_counts = df[ENGINEERED_FEATURES].isnull().sum()
    print("Missing values in engineered features:")
    print(missing_counts.to_string())

    if missing_counts.sum() > 0:
        raise ValueError("Engineered features contain unexpected missing values.")

    if (df["House Age"] < 0).any() or (df["Years Since Remodel"] < 0).any():
        raise ValueError("Age features contain negative values.")

    if not set(df["Has Garage"].unique()).issubset({0, 1}):
        raise ValueError("Has Garage contains values other than 0 and 1.")

    print("\nSummary statistics for engineered features:")
    print(df[ENGINEERED_FEATURES].describe().T[["count", "mean", "min", "50%", "max"]].to_string())


def main() -> None:
    """Run feature engineering pipeline and save featured dataset."""
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {INPUT_PATH}")

    print(f"Loading cleaned dataset from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    print(f"Original cleaned shape: {df.shape}")

    featured_df = create_features(df)
    validate_engineered_features(featured_df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nFeatured dataset saved to: {OUTPUT_PATH}")
    print(f"Final featured shape: {featured_df.shape}")


if __name__ == "__main__":
    main()
