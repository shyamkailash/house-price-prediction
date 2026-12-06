

import pandas as pd
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "AmesHousing.csv"

# Check dataset availability
print("Project directory:", PROJECT_ROOT)
print("Dataset location:", DATA_PATH)

if not DATA_PATH.exists():
    print("\nERROR: Dataset not found!")
    print("\nAvailable files in data/raw:")

    raw_folder = PROJECT_ROOT / "data" / "raw"

    if raw_folder.exists():
        for file in raw_folder.iterdir():
            print("-", file.name)
    else:
        print("The raw folder does not exist.")

    raise FileNotFoundError(
        f"\nPlease place AmesHousing.csv inside: {raw_folder}"
    )

# 3. Load dataset
df = pd.read_csv(DATA_PATH)


# 4. Basic dataset information
print("\n========== DATASET INFORMATION ==========")


print("\nDataset Shape:")
print(df.shape)


print("\nFirst 5 Records:")
print(df.head())


print("\nColumn Names:")
print(df.columns.tolist())


print("\nData Types:")
print(df.dtypes)


print("\nMissing Values:")
print(
    df.isnull()
    .sum()
    .sort_values(ascending=False)
    .head(15)
)


print("\nDuplicate Records:")
print(df.duplicated().sum())


# 5. Check prediction target
if "SalePrice" in df.columns:
    print("\nTarget Variable: SalePrice")
    print("Target data available:", True)
else:
    print("\nERROR: SalePrice column not found!")


print("\n========== INSPECTION COMPLETED ==========")
