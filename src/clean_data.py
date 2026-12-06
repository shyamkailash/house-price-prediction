
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "AmesHousing.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "ames_housing_cleaned.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading Ames Housing dataset...")

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)


# ==========================================
# 3. RECORD MISSING VALUES BEFORE CLEANING
# ==========================================

missing_before = df.isnull().sum().sum()

print("\nTotal missing values before cleaning:", missing_before)


# ==========================================
# 4. HANDLE CATEGORICAL MISSING VALUES
# ==========================================

# Missing values in these columns indicate
# that the house does not have that feature.

categorical_none_columns = [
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
    "Bsmt Qual"
]

for column in categorical_none_columns:
    if column in df.columns:
        df[column] = df[column].fillna("None")


# ==========================================
# 5. HANDLE NUMERICAL MISSING VALUES
# ==========================================

# Missing numerical values in these columns
# represent the absence of that feature.

zero_columns = [
    "Mas Vnr Area",
    "Bsmt Full Bath",
    "Bsmt Half Bath",
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "Garage Cars",
    "Garage Area"
]

for column in zero_columns:
    if column in df.columns:
        df[column] = df[column].fillna(0)


# ==========================================
# 6. HANDLE LOT FRONTAGE
# ==========================================

# Lot frontage is estimated using the median
# frontage within each neighborhood.

if "Lot Frontage" in df.columns and "Neighborhood" in df.columns:

    df["Lot Frontage"] = (
        df.groupby("Neighborhood")["Lot Frontage"]
        .transform(lambda values: values.fillna(values.median()))
    )

    # Fallback if any values remain missing
    df["Lot Frontage"] = df["Lot Frontage"].fillna(
        df["Lot Frontage"].median()
    )


# ==========================================
# 7. HANDLE ELECTRICAL MISSING VALUE
# ==========================================

if "Electrical" in df.columns:

    electrical_mode = df["Electrical"].mode()

    if not electrical_mode.empty:
        df["Electrical"] = df["Electrical"].fillna(
            electrical_mode[0]
        )


# ==========================================
# 8. FINAL MISSING VALUE CHECK
# ==========================================

missing_after = df.isnull().sum().sum()

print("\n========== CLEANING SUMMARY ==========")

print("Missing values before cleaning:", missing_before)
print("Missing values after cleaning:", missing_after)

print("\nRemaining missing values:")

print(
    df.isnull()
    .sum()
    .loc[lambda values: values > 0]
    .sort_values(ascending=False)
)


# ==========================================
# 9. SAVE CLEANED DATASET
# ==========================================

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Output location:", OUTPUT_PATH)

print("\nOriginal shape:", pd.read_csv(DATA_PATH).shape)
print("Cleaned shape:", df.shape)

print("\n========== DATA CLEANING COMPLETED ==========")
