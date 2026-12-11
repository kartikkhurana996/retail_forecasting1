"""Step 2 - significance tests: which factors actually move revenue per sale line?

With 73k rows even trivial differences become 'significant', so every test also
reports an EFFECT SIZE (epsilon-squared) and the spread between group means.
"""
import pandas as pd
from scipy import stats

from cleaning import OUT, PROC

FACTORS = ["Store_ID", "Region", "Product_Category", "Product_Subcategory", "Brand", "Promotion_Applied",
           "Customer_Type", "Payment_Mode", "Holiday_Flag", "Discount_Percentage", "Price_Band",
           "DayOfWeek", "Month", "Year"]


def effect_label(e: float) -> str:
    return "negligible" if e < 0.01 else "small" if e < 0.08 else "medium" if e < 0.26 else "large"


def run(df: pd.DataFrame) -> pd.DataFrame:
    rows, n, mu = [], len(df), df.Revenue.mean()
    for col in FACTORS:
        groups = [g.Revenue.values for _, g in df.groupby(col)]
        h, p = stats.kruskal(*groups)
        eps = h / (n - 1)
        means = df.groupby(col).Revenue.mean()
        rows.append({"factor": col, "levels": len(groups), "p_value": p, "effect_size": eps,
                     "effect": effect_label(eps), "mean_spread_pct": (means.max() - means.min()) / mu * 100})
    res = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    num = []
    for c in ["Unit_Price", "Units_Sold", "Discount_Percentage", "Stock_On_Hand", "Store_Rating"]:
        r, p = stats.spearmanr(df[c], df.Revenue)
        num.append({"factor": f"{c} (Spearman)", "levels": None, "p_value": p, "effect_size": abs(r),
                    "effect": "corr=%.2f" % r, "mean_spread_pct": None})
    return pd.concat([res, pd.DataFrame(num)], ignore_index=True)


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    res = run(df)
    res.to_csv(OUT / "stat_tests.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
