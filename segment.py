"""Step 4 - segment store x category units (40 rows) with K-Means.

Only 8 stores exist, so clustering stores alone is meaningless; store x category
gives 40 observations. A permutation-style NULL TEST compares the observed
silhouette with random Gaussian data of the same shape, so the app can say
honestly whether the segments are real structure or noise.
"""
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from cleaning import OUT, PROC

FEATURES = ["Revenue", "YoY_Growth", "Avg_Line_Revenue", "Avg_Units", "Avg_Discount", "Promo_Share",
            "Returning_Share", "Weekly_CV", "Avg_Rating"]
ACTIONS = {
    "Growth leaders": "Protect stock availability and test range extensions here first.",
    "Steady core": "Maintain; use as the benchmark for promotions and staffing.",
    "Watchlist": "Review pricing, assortment and local demand before adding inventory.",
}


def unit_features(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    rev_y = df.pivot_table(index=by, columns="Year", values="Revenue", aggfunc="sum")
    wk = df.groupby(by + ["Week"]).Revenue.sum().groupby(by).agg(lambda x: x.std() / x.mean())
    return pd.DataFrame({
        "Revenue": g.Revenue.sum(), "YoY_Growth": rev_y[2024] / rev_y[2023] - 1,
        "Avg_Line_Revenue": g.Revenue.mean(), "Avg_Units": g.Units_Sold.mean(),
        "Avg_Discount": g.Discount_Percentage.mean(), "Promo_Share": g.Promotion_Applied.apply(lambda x: (x == "Yes").mean()),
        "Returning_Share": g.Customer_Type.apply(lambda x: (x == "Returning").mean()),
        "Weekly_CV": wk, "Avg_Rating": g.Store_Rating.mean()}).reset_index()


def best_k(Z, ks=range(2, 7)):
    sc = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=0).fit_predict(Z)) for k in ks}
    k = max(sc, key=sc.get)
    return k, sc


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    U = unit_features(df, ["Store_ID", "Product_Category"])
    Z = StandardScaler().fit_transform(U[FEATURES])
    k, sil = best_k(Z)

    rng = np.random.default_rng(0)
    null = [max(silhouette_score(R, KMeans(kk, n_init=5, random_state=0).fit_predict(R)) for kk in range(2, 7))
            for R in (rng.standard_normal(Z.shape) for _ in range(100))]
    p95 = float(np.percentile(null, 95))

    U["cluster"] = KMeans(k, n_init=20, random_state=0).fit_predict(Z)
    pcs = PCA(2, random_state=0).fit_transform(Z)
    U["PC1"], U["PC2"] = pcs[:, 0], pcs[:, 1]

    # name clusters by growth + revenue rank
    zdf = pd.DataFrame(Z, columns=FEATURES).assign(cluster=U.cluster)
    score = (zdf.groupby("cluster").YoY_Growth.mean() + zdf.groupby("cluster").Revenue.mean()).sort_values(ascending=False)
    labels = {}
    for i, c in enumerate(score.index):
        labels[c] = "Growth leaders" if i == 0 else "Watchlist" if i == len(score) - 1 else "Steady core"
    U["segment"] = U.cluster.map(labels)
    U["action"] = U.segment.map(ACTIONS)
    U.to_csv(OUT / "segments_unit.csv", index=False)

    # store-level profile (8 rows) with ranks
    S = unit_features(df, ["Store_ID"]).merge(df[["Store_ID", "Store_Location", "Region"]].drop_duplicates(), on="Store_ID")
    S["Revenue_Rank"], S["Growth_Rank"] = S.Revenue.rank(ascending=False).astype(int), S.YoY_Growth.rank(ascending=False).astype(int)
    S.to_csv(OUT / "store_profile.csv", index=False)

    meta = {"k": int(k), "silhouette_by_k": {str(a): float(b) for a, b in sil.items()}, "best_silhouette": float(sil[k]),
            "null_silhouette_p95": p95, "above_noise": bool(sil[k] > p95),
            "meaningful_structure": bool(sil[k] > p95 and sil[k] >= 0.25),  # <0.25 = no substantial structure (Kaufman & Rousseeuw) "n_units": len(U),
            "cluster_sizes": U.segment.value_counts().to_dict()}
    (OUT / "segment_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
