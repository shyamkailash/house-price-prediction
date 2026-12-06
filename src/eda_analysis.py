
import pandas as pd
import matplotlib

# Use a non-interactive backend to reduce GUI overhead
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import gc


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

OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading cleaned Ames Housing dataset...")

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 3. VISUALIZATION SETTINGS
# ==========================================

sns.set_theme(style="whitegrid")

# Keep figures lightweight
IMAGE_DPI = 120


# ==========================================
# 4. HELPER FUNCTION TO SAVE FIGURES
# ==========================================

def save_plot(filename):

    output_path = OUTPUT_DIR / filename

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=IMAGE_DPI,
        bbox_inches="tight"
    )

    print(f"Saved: {output_path}")

    # Release memory after saving
    plt.close("all")
    gc.collect()


# ==========================================
# 5. SALE PRICE DISTRIBUTION
# ==========================================

print("\nGenerating SalePrice distribution...")

plt.figure(figsize=(8, 4))

sns.histplot(
    data=df,
    x="SalePrice",
    kde=True,
    bins=35
)

plt.title("Distribution of House Sale Prices")
plt.xlabel("Sale Price ($)")
plt.ylabel("Number of Houses")

save_plot("saleprice_distribution.png")


# ==========================================
# 6. LIVING AREA VS SALE PRICE
# ==========================================

print("\nGenerating Living Area visualization...")

plt.figure(figsize=(8, 4))

sns.scatterplot(
    data=df,
    x="Gr Liv Area",
    y="SalePrice",
    alpha=0.5,
    s=18
)

plt.title("Living Area vs House Sale Price")
plt.xlabel("Above Ground Living Area (sq. ft.)")
plt.ylabel("Sale Price ($)")

save_plot("living_area_vs_saleprice.png")


# ==========================================
# 7. CORRELATION HEATMAP
# ==========================================

print("\nGenerating correlation heatmap...")

numerical_df = df.select_dtypes(include="number")

correlation = numerical_df.corr()

top_correlations = (
    correlation["SalePrice"]
    .abs()
    .sort_values(ascending=False)
    .head(12)
    .index
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    numerical_df[top_correlations].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.3,
    annot_kws={"size": 8}
)

plt.title("Correlation Heatmap - Top Numerical Features")

save_plot("correlation_heatmap.png")


# ==========================================
# 8. NEIGHBORHOOD VS SALE PRICE
# ==========================================

print("\nGenerating Neighborhood visualization...")

top_neighborhoods = (
    df.groupby("Neighborhood")["SalePrice"]
    .median()
    .sort_values(ascending=False)
    .index
)

plt.figure(figsize=(11, 5))

sns.boxplot(
    data=df,
    x="Neighborhood",
    y="SalePrice",
    order=top_neighborhoods,
    fliersize=1
)

plt.title("House Prices Across Neighborhoods")
plt.xlabel("Neighborhood")
plt.ylabel("Sale Price ($)")

plt.xticks(rotation=45, fontsize=8)

save_plot("neighborhood_vs_saleprice.png")


# ==========================================
# 9. TOP CORRELATIONS
# ==========================================

print("\n========== TOP SALE PRICE CORRELATIONS ==========")

print(
    correlation["SalePrice"]
    .sort_values(ascending=False)
    .head(12)
)


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n========== EDA COMPLETED ==========")

print("\nAll visualizations saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in OUTPUT_DIR.glob("*.png"):
    print("-", file.name)
