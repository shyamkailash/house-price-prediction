
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "AmesHousing.csv"

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading Ames Housing dataset...")

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

# ==========================================
# 3. DATASET OVERVIEW
# ==========================================

print("\n========== DATASET OVERVIEW ==========")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nColumn data types:")
print(df.dtypes.value_counts())

# ==========================================
# 4. MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUE ANALYSIS ==========")

missing_count = df.isnull().sum()

missing_percentage = (
    df.isnull().mean() * 100
).round(2)

missing_summary = pd.DataFrame({
    "Missing Count": missing_count,
    "Missing Percentage": missing_percentage
})

missing_summary = missing_summary[
    missing_summary["Missing Count"] > 0
].sort_values(
    by="Missing Percentage",
    ascending=False
)

print(missing_summary.to_string())

# ==========================================
# 5. NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

print("\n========== FEATURE ANALYSIS ==========")

numerical_columns = df.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = df.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nNumerical columns:", len(numerical_columns))
print(numerical_columns)

print("\nCategorical columns:", len(categorical_columns))
print(categorical_columns)

# ==========================================
# 6. TARGET VARIABLE ANALYSIS
# ==========================================

print("\n========== SALE PRICE ANALYSIS ==========")

print(df["SalePrice"].describe())

print("\nMinimum Sale Price:", df["SalePrice"].min())
print("Maximum Sale Price:", df["SalePrice"].max())
print("Average Sale Price:", round(df["SalePrice"].mean(), 2))
print("Median Sale Price:", df["SalePrice"].median())

# ==========================================
# 7. IDENTIFY POSSIBLE IDENTIFIER COLUMNS
# ==========================================

print("\n========== POSSIBLE IDENTIFIER COLUMNS ==========")

possible_ids = ["Order", "PID"]

for column in possible_ids:
    if column in df.columns:
        print(
            f"{column}: "
            f"{df[column].nunique()} unique values"
        )

# ==========================================
# 8. SAVE MISSING VALUE REPORT
# ==========================================

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "missing_values_report.csv"
)

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

missing_summary.to_csv(REPORT_PATH)

print("\nMissing value report saved to:")
print(REPORT_PATH)

print("\n========== ANALYSIS COMPLETED ==========")
