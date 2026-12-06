"""
Stage 1: Investigate Unusual House Records
------------------------------------------
Inspects houses in the cleaned Ames Housing dataset that have:
1. Gr Liv Area > 4,000 sq. ft.
2. Unusually low SalePrice compared with their living area.
3. Unusual combinations of house quality, construction year, and sale condition
   (including pre-completion sales where Yr Sold < Year Built or Year Remod/Add).

Does NOT delete any records. Outputs findings to:
    reports/large_house_investigation.csv
"""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ames_housing_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "large_house_investigation.csv"


def classify_record(row: pd.Series) -> tuple[str, str]:
    """Return (flag_reasons, assessment) for an unusual house record."""
    reasons = []
    if row["Gr Liv Area"] > 4000:
        reasons.append("Gr Liv Area > 4000")
    if row["Price Per SqFt"] < 40:
        reasons.append("Very low Price/SqFt (< $40)")
    elif row["Gr Liv Area"] > 2500 and row["Price Per SqFt"] < 65:
        reasons.append("Large area with low Price/SqFt (< $65)")
    if row["Overall Qual"] >= 8 and row["SalePrice"] < 200000:
        reasons.append("High quality (Overall Qual >= 8) with SalePrice < $200k")
    if row["Yr Sold"] < row["Year Built"]:
        reasons.append("Yr Sold < Year Built (negative raw age)")
    if row["Yr Sold"] < row["Year Remod/Add"]:
        reasons.append("Yr Sold < Year Remod/Add (negative raw remodel age)")

    if row["Sale Condition"] == "Partial" and row["Gr Liv Area"] > 4000:
        assessment = (
            "Genuine partial/new-construction sale (unusually low price reflects "
            "incomplete/partial transaction, not a typo; retain for investigation)"
        )
    elif row["Sale Condition"] == "Partial":
        assessment = (
            "Genuine partial/pre-completion sale (sold before construction/remodel "
            "completion year; retain and handle age carefully)"
        )
    elif row["Sale Condition"] == "Abnorml" and row["Price Per SqFt"] < 40:
        assessment = (
            "Genuine abnormal/distressed sale (low price consistent with Abnorml "
            "sale condition and lower quality/age)"
        )
    elif row["Gr Liv Area"] > 4000 and row["SalePrice"] >= 700000:
        assessment = (
            "Genuine luxury home (high quality and high SalePrice consistent with "
            "large living area in NoRidge)"
        )
    else:
        assessment = (
            "Genuine observation with atypical price/quality/condition combination; "
            "retain without automatic deletion"
        )

    return "; ".join(reasons), assessment


def investigate_large_houses() -> pd.DataFrame:
    """Load cleaned dataset, inspect unusual records, and save investigation CSV."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH).copy()
    print(f"Loaded cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    df["Price Per SqFt"] = (df["SalePrice"] / df["Gr Liv Area"]).round(2)

    # Identify unusual records across the three criteria
    mask_large_area = df["Gr Liv Area"] > 4000
    mask_low_price_area = (df["Price Per SqFt"] < 40) | (
        (df["Gr Liv Area"] > 2500) & (df["Price Per SqFt"] < 65)
    )
    mask_unusual_combo = (
        ((df["Overall Qual"] >= 8) & (df["SalePrice"] < 200000))
        | (df["Yr Sold"] < df["Year Built"])
        | (df["Yr Sold"] < df["Year Remod/Add"])
    )

    unusual_df = df[mask_large_area | mask_low_price_area | mask_unusual_combo].copy()

    # Annotate each flagged record
    annotations = unusual_df.apply(classify_record, axis=1)
    unusual_df["Investigation Flag"] = [item[0] for item in annotations]
    unusual_df["Assessment"] = [item[1] for item in annotations]

    report_columns = [
        "Order",
        "PID",
        "Neighborhood",
        "Gr Liv Area",
        "Total Bsmt SF",
        "Overall Qual",
        "Overall Cond",
        "Year Built",
        "Year Remod/Add",
        "Yr Sold",
        "Sale Type",
        "Sale Condition",
        "SalePrice",
        "Price Per SqFt",
        "Investigation Flag",
        "Assessment",
    ]
    report_df = unusual_df[report_columns].sort_values(
        by=["Gr Liv Area", "SalePrice"], ascending=[False, True]
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(REPORT_PATH, index=False)

    print("\n========== UNUSUAL HOUSE RECORDS SUMMARY ==========")
    print(f"Houses with Gr Liv Area > 4,000 sq. ft.: {int(mask_large_area.sum())}")
    print(f"Houses with unusually low Price/SqFt: {int(mask_low_price_area.sum())}")
    print(f"Houses with unusual quality/year/condition combo: {int(mask_unusual_combo.sum())}")
    print(f"Total unique flagged records: {len(report_df)}")

    display_cols = [
        "Order",
        "Neighborhood",
        "Gr Liv Area",
        "Overall Qual",
        "Year Built",
        "Yr Sold",
        "Sale Condition",
        "SalePrice",
        "Price Per SqFt",
    ]
    print("\nFlagged records:")
    print(report_df[display_cols].to_string(index=False))
    print(f"\nInvestigation report saved to: {REPORT_PATH}")
    print("Note: No records were deleted from the dataset.")

    return report_df


if __name__ == "__main__":
    investigate_large_houses()
