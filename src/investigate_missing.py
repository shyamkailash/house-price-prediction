
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ames_housing_cleaned.csv"
)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("========== GARAGE YEAR INVESTIGATION ==========")

# Identify houses with missing garage year
missing_garage_year = df[df["Garage Yr Blt"].isnull()]

print("\nMissing Garage Yr Blt records:")
print(len(missing_garage_year))

# Examine related garage columns
garage_columns = [
    "Garage Type",
    "Garage Finish",
    "Garage Cars",
    "Garage Area",
    "Garage Qual",
    "Garage Cond",
    "Garage Yr Blt"
]

print("\nGarage information for missing records:")

print(missing_garage_year[garage_columns].head(20))

# Check whether missing garage year means no garage
print("\nGarage Type distribution:")

print(missing_garage_year["Garage Type"].value_counts(dropna=False))

print("\nGarage Cars distribution:")

print(missing_garage_year["Garage Cars"].value_counts(dropna=False))

print("\nGarage Area distribution:")

print(missing_garage_year["Garage Area"].value_counts(dropna=False))

print("\n========== INVESTIGATION COMPLETED ==========")


print("\n========== EXCEPTIONAL GARAGE RECORDS ==========")

# Find records with a garage type but missing garage year
exceptional_records = df[
    df["Garage Yr Blt"].isnull()
    & df["Garage Type"].notnull()
]

# Display all relevant details
columns_to_display = [
    "Order",
    "PID",
    "Neighborhood",
    "Year Built",
    "Garage Type",
    "Garage Finish",
    "Garage Cars",
    "Garage Area",
    "Garage Qual",
    "Garage Cond",
    "Garage Yr Blt",
    "SalePrice"
]

print(
    exceptional_records[columns_to_display].to_string(index=False)
)

print("\n========== EXCEPTION ANALYSIS COMPLETED ==========")
