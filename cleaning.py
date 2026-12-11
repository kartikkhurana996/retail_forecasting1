"""Step 1 - load, repair, validate and enrich the raw sales file.

KNOWN DATA ISSUE: Excel auto-converted every date whose day-of-month is <= 12
into a real datetime with DAY AND MONTH SWAPPED (06-02-2024 -> 2024-06-02).
The remaining dates are text in dd-mm-yyyy. `fix_date` undoes the swap.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, OUT = ROOT / "data/raw", ROOT / "data/processed", ROOT / "outputs"
ISO_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def fix_date(v) -> pd.Timestamp:
    """dd-mm-yyyy text stays as is; Excel-converted (swapped) datetimes get swapped back."""
    if isinstance(v, str):
        if ISO_LIKE.match(v):                       # csv export of a converted cell
            t = pd.Timestamp(v)
            return pd.Timestamp(t.year, t.day, t.month)
        return pd.to_datetime(v.strip(), format="%d-%m-%Y")
    t = pd.Timestamp(v)
    return pd.Timestamp(t.year, t.day, t.month)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    if path is None:
        files = sorted(RAW.glob("*.xlsx")) + sorted(RAW.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"Put the sales file in {RAW}")
        path = files[0]
    path = Path(path)
    return pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    report = {"rows_in": len(df)}
    report["date_cells_swapped_by_excel"] = int(df["Date"].map(lambda v: not isinstance(v, str)).sum())
    df["Date"] = df["Date"].map(fix_date)

    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].astype(str).str.strip()

    report["duplicates_dropped"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    report["nulls"] = int(df.isna().sum().sum())

    # integrity checks (all expected to be 1.0)
    report["check_total_eq_price_x_units"] = float(np.isclose(df.Total_Sales, df.Unit_Price * df.Units_Sold, rtol=1e-3).mean())
    report["check_revenue_eq_net_of_discount"] = float(np.isclose(df.Revenue, df.Total_Sales * (1 - df.Discount_Percentage / 100), rtol=1e-3).mean())
    report["check_store_maps_to_one_city"] = bool((df.groupby("Store_ID").Store_Location.nunique() == 1).all())
    report["check_store_maps_to_one_region"] = bool((df.groupby("Store_ID").Region.nunique() == 1).all())
    # NOTE: Product_ID is NOT a stable product key - the same ID appears under every category.
    report["product_ids"] = int(df.Product_ID.nunique())
    report["product_id_is_stable_key"] = bool((df.groupby("Product_ID").Product_Category.nunique() == 1).all())

    full = pd.date_range(df.Date.min(), df.Date.max())
    report["date_min"], report["date_max"] = str(df.Date.min().date()), str(df.Date.max().date())
    report["missing_days"] = int(len(full.difference(df.Date.unique())))

    # features
    df["Year"], df["Month"] = df.Date.dt.year, df.Date.dt.month
    df["YearMonth"] = df.Date.dt.to_period("M").astype(str)
    df["DayOfWeek"] = df.Date.dt.day_name()
    df["IsWeekend"] = (df.Date.dt.dayofweek >= 5).astype(int)
    df["Week"] = df.Date - pd.to_timedelta(df.Date.dt.dayofweek, unit="D")   # Monday of the week
    df["Discount_Amount"] = df.Total_Sales - df.Revenue
    df["Price_Band"] = pd.qcut(df.Unit_Price, 4, labels=["Low", "Mid-low", "Mid-high", "High"]).astype(str)
    report["rows_out"] = len(df)
    return df.sort_values("Date").reset_index(drop=True), report


def main(path=None):
    PROC.mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)
    df, rep = clean(load_raw(path))
    df.to_parquet(PROC / "clean.parquet", index=False)
    (OUT / "validation_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    return df


if __name__ == "__main__":
    main()
