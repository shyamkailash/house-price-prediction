
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ames_housing_cleaned.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading cleaned Ames Housing dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 3. SELECT IMPORTANT NUMERICAL FEATURES
# ==========================================

features = [
    "SalePrice",
    "Gr Liv Area",
    "Lot Area",
    "Total Bsmt SF",
    "Garage Area",
    "Overall Qual",
    "Year Built"
]

print("\n========== OUTLIER ANALYSIS ==========")


# ==========================================
# 4. IQR OUTLIER DETECTION
# ==========================================

for column in features:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_bound)
        | (df[column] > upper_bound)
    ]

    print(f"\nFeature: {column}")
    print(f"Q1: {Q1:.2f}")
    print(f"Q3: {Q3:.2f}")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Outlier Count: {len(outliers)}")
    print(f"Outlier Percentage: {len(outliers) / len(df) * 100:.2f}%")


# ==========================================
# 5. DISPLAY EXTREME HOUSE RECORDS
# ==========================================

print("\n========== EXTREME HOUSE RECORDS ==========")

extreme_houses = df.nlargest(
    10,
    "SalePrice"
)

display_columns = [
    "Neighborhood",
    "Overall Qual",
    "Gr Liv Area",
    "Year Built",
    "Garage Cars",
    "SalePrice"
]

print(
    extreme_houses[display_columns].to_string(index=False)
)


# ==========================================
# 6. COMPLETION
# ==========================================

print("\n========== OUTLIER ANALYSIS COMPLETED ==========")
