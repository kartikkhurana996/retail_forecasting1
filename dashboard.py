"""Retail Analytics & Forecasting dashboard.  Run:  streamlit run app/dashboard.py"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MECHANICAL = {"Price_Band", "Unit_Price (Spearman)", "Units_Sold (Spearman)"}  # revenue = price x units by construction

st.set_page_config(page_title="Retail Analytics & Forecasting", layout="wide")


@st.cache_data
def load():
    return dict(
        df=pd.read_parquet(ROOT / "data/processed/clean.parquet"),
        fc=pd.read_csv(OUT / "forecasts.csv", parse_dates=["week"]),
        tests=pd.read_csv(OUT / "stat_tests.csv"),
        metrics=pd.read_csv(OUT / "forecast_metrics.csv"),
        seg=pd.read_csv(OUT / "segments_unit.csv"),
        stores=pd.read_csv(OUT / "store_profile.csv"),
        fmeta=json.loads((OUT / "forecast_meta.json").read_text()),
        smeta=json.loads((OUT / "segment_meta.json").read_text()),
        report=json.loads((OUT / "validation_report.json").read_text()),
    )


def money(x):
    a = abs(x)
    return f"₹{x/1e9:,.2f}bn" if a >= 1e9 else f"₹{x/1e6:,.1f}M" if a >= 1e6 else f"₹{x/1e3:,.1f}K"


D = load()
df, fc = D["df"], D["fc"]

# ------------------------------------------------------------------ sidebar filters
st.sidebar.title("Filters")
dmin, dmax = df.Date.min().date(), df.Date.max().date()
dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if len(dr) != 2:
    st.info("Pick an end date to continue."); st.stop()
all_stores, all_cats = sorted(df.Store_ID.unique()), sorted(df.Product_Category.unique())
stores = st.sidebar.multiselect("Store", all_stores, default=all_stores)
cats = st.sidebar.multiselect("Category", all_cats, default=all_cats)
st.sidebar.caption("Currency assumed to be INR (not stated in the data).")

start, end = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
base = df[df.Store_ID.isin(stores) & df.Product_Category.isin(cats)]
f = base[(base.Date >= start) & (base.Date <= end)]
if f.empty:
    st.warning("No data for the current filters."); st.stop()

# YoY: only the part of the selection that has a full prior-year counterpart in the data
cmp_start = max(start, pd.Timestamp(dmin) + pd.DateOffset(years=1))
if cmp_start <= end:
    cur = base[(base.Date >= cmp_start) & (base.Date <= end)]
    prev = base[(base.Date >= cmp_start - pd.DateOffset(years=1)) & (base.Date <= end - pd.DateOffset(years=1))]
    yoy = cur.Revenue.sum() / prev.Revenue.sum() - 1 if len(prev) and prev.Revenue.sum() else None
    yoy_label = f"{cmp_start.date()} to {end.date()} vs prior year"
else:
    yoy, yoy_label = None, "needs a range beyond Dec 2023"

st.title("Retail Analytics & Sales Forecasting")
t_over, t_deep, t_fc, t_seg, t_stats, t_ai = st.tabs(
    ["Overview", "Sales deep dive", "Forecast", "Store segments", "What drives revenue?", "AI insights"])

# ------------------------------------------------------------------ overview
with t_over:
    by_store, by_cat = f.groupby("Store_ID").Revenue.sum(), f.groupby("Product_Category").Revenue.sum()
    c = st.columns(5)
    c[0].metric("Net revenue", money(f.Revenue.sum()))
    c[1].metric("YoY growth", f"{yoy:+.1%}" if yoy is not None else "n/a", yoy_label, delta_color="off")
    c[2].metric("Top store", f"{by_store.idxmax()}", money(by_store.max()), delta_color="off")
    c[3].metric("Top category", by_cat.idxmax(), money(by_cat.max()), delta_color="off")
    c[4].metric("Avg revenue / sale line", money(f.Revenue.mean()))

    days = f.groupby("Week").Date.nunique()
    wk = f.groupby("Week").Revenue.sum()
    wk = wk[days[days == 7].index.intersection(wk.index)] if (days == 7).any() else wk
    wk = wk.reset_index()
    wk["4-week average"] = wk.Revenue.rolling(4).mean()
    fig = px.line(wk, x="Week", y=["Revenue", "4-week average"], title="Weekly net revenue (complete weeks)")
    fig.update_layout(yaxis_title="₹", legend_title=None, yaxis_rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    l, r = st.columns(2)
    m = f.groupby(["Year", "Month"]).agg(rev=("Revenue", "sum"), days=("Date", "nunique")).reset_index()
    m["Avg daily revenue"] = m.rev / m.days
    m["Year"] = m.Year.astype(str)
    l.plotly_chart(px.bar(m, x="Month", y="Avg daily revenue", color="Year", barmode="group",
                          title="Average daily revenue by month (normalised for month length)"), width="stretch")
    r.plotly_chart(px.bar(by_store.reset_index(), x="Store_ID", y="Revenue", title="Revenue by store"), width="stretch")
    st.plotly_chart(px.bar(by_cat.reset_index(), x="Product_Category", y="Revenue", title="Revenue by category"), width="stretch")
    st.caption("Bars start at zero on purpose: in this dataset the stores, categories and months are all very close to each other.")

# ------------------------------------------------------------------ deep dive
with t_deep:
    heat = f.pivot_table(index="Store_ID", columns="Product_Category", values="Revenue", aggfunc="sum") / 1e6
    st.plotly_chart(px.imshow(heat, text_auto=".0f", aspect="auto", color_continuous_scale="Blues",
                              title="Revenue (₹M): store × category"), width="stretch")
    l, r = st.columns(2)
    daily = f.groupby(["Date", "DayOfWeek"]).Revenue.sum().reset_index().groupby("DayOfWeek").Revenue.mean().reindex(DOW)
    l.plotly_chart(px.bar(daily.reset_index(), x="DayOfWeek", y="Revenue", title="Average daily revenue by weekday"), width="stretch")
    r.plotly_chart(px.bar(f.groupby("Region").Revenue.sum().reset_index(), x="Region", y="Revenue", title="Revenue by region"), width="stretch")
    l, r = st.columns(2)
    disc = f.groupby("Discount_Percentage").agg(rev=("Revenue", "mean"), gross=("Total_Sales", "mean")).reset_index()
    l.plotly_chart(px.bar(disc, x="Discount_Percentage", y="rev", title="Avg net revenue per line by discount %"), width="stretch")
    pb = f.groupby("Price_Band").Revenue.mean().reindex(["Low", "Mid-low", "Mid-high", "High"]).reset_index()
    r.plotly_chart(px.bar(pb, x="Price_Band", y="Revenue", title="Avg net revenue per line by price band"), width="stretch")
    rows = []
    for col in ["Promotion_Applied", "Customer_Type", "Holiday_Flag", "Payment_Mode"]:
        g = f.groupby(col).Revenue.agg(["mean", "count"]).reset_index().rename(columns={col: "level"})
        g["level"] = g["level"].astype(str); g.insert(0, "factor", col); rows.append(g)
    st.subheader("Average revenue per line by customer / promotion factors")
    st.dataframe(pd.concat(rows).rename(columns={"mean": "avg_revenue", "count": "lines"}).round(0), hide_index=True, width="stretch")

# ------------------------------------------------------------------ forecast
with t_fc:
    fm = D["fmeta"]
    opts = {"Total (all stores)": ("Total", "All")}
    opts.update({f"Store {s}": ("Store", s) for s in all_stores})
    opts.update({f"Category {c_}": ("Category", c_) for c_ in all_cats})
    a, b = st.columns([2, 1])
    choice = a.selectbox("Forecast scope", list(opts))
    h = b.slider("Horizon (weeks)", 4, 26, 13)
    kind, name = opts[choice]
    d = fc[(fc.scope_type == kind) & (fc.scope == name)]
    hist, fut = d.dropna(subset=["actual"]), d.dropna(subset=["forecast"]).head(h)

    fig = go.Figure()
    fig.add_scatter(x=hist.week, y=hist.actual, name="Actual", line=dict(width=2))
    fig.add_scatter(x=fut.week, y=fut.hi, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fut.week, y=fut.lo, fill="tonexty", line=dict(width=0), name="80% interval", fillcolor="rgba(255,127,14,0.2)")
    fig.add_scatter(x=fut.week, y=fut.forecast, name=f"Forecast ({fm['best_model']})", line=dict(dash="dash", width=2))
    fig.update_layout(title=f"Weekly revenue forecast - {choice}", yaxis_title="₹", yaxis_rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    last = hist.actual.tail(h).sum()
    k = st.columns(3)
    k[0].metric(f"Forecast, next {h} weeks", money(fut.forecast.sum()))
    k[1].metric(f"Actual, last {h} weeks", money(last))
    k[2].metric("Change", f"{fut.forecast.sum() / last - 1:+.1%}")

    if fm["meaningful_gain"]:
        st.success(f"{fm['best_model']} beats the historical-mean baseline by {fm['improvement_vs_mean_pct']:.1f}% (WAPE).")
    else:
        st.warning(f"**No model meaningfully beats a simple average.** Best model ({fm['best_model']}) improves WAPE by only "
                   f"{fm['improvement_vs_mean_pct']:.1f}% over the historical mean, and seasonal/ML models do worse. "
                   "Revenue is effectively flat with no usable seasonality, so treat the forecast as 'about the recent average', "
                   f"with ±{fm['best_wape']:.0f}% typical weekly error.")
    st.subheader("Model comparison (rolling-origin backtest, 3 folds × 13 weeks)")
    st.dataframe(D["metrics"].round(2), hide_index=True, width="stretch")
    st.caption("WAPE = weighted absolute % error (lower is better). Intervals are ±1.28 × the standard deviation of backtest errors "
               "(≈80% coverage). Only 2 years of history exist, so yearly seasonality cannot be learned reliably.")

# ------------------------------------------------------------------ segments
with t_seg:
    sm, seg = D["smeta"], D["seg"]
    if not sm["meaningful_structure"]:
        st.warning(f"**Weak segmentation.** Best K-Means fit (k={sm['k']}) has silhouette {sm['best_silhouette']:.2f}; below 0.25 means no "
                   f"substantial cluster structure, and random noise scores about {sm['null_silhouette_p95']:.2f}. The groups below show "
                   "relative differences only - don't treat them as distinct store types.")
    st.plotly_chart(px.scatter(seg, x="PC1", y="PC2", color="segment", hover_data=["Store_ID", "Product_Category", "Revenue", "YoY_Growth"],
                               title="Store × category units (PCA projection of 9 behavioural features)"), width="stretch")
    prof = seg.groupby("segment").agg(units=("Store_ID", "count"), revenue=("Revenue", "mean"), yoy_growth=("YoY_Growth", "mean"),
                                      avg_line_revenue=("Avg_Line_Revenue", "mean"), weekly_cv=("Weekly_CV", "mean"),
                                      promo_share=("Promo_Share", "mean")).round(3).reset_index()
    prof["recommended_action"] = prof.segment.map(seg.drop_duplicates("segment").set_index("segment").action)
    st.dataframe(prof, hide_index=True, width="stretch")
    sil = pd.DataFrame({"k": list(map(int, sm["silhouette_by_k"])), "silhouette": list(sm["silhouette_by_k"].values())})
    fig = px.bar(sil, x="k", y="silhouette", title="Silhouette by k"); fig.add_hline(y=0.25, line_dash="dot", annotation_text="0.25 = 'substantial structure'")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Store lookup")
    s = st.selectbox("Store", all_stores)
    row = D["stores"][D["stores"].Store_ID == s].iloc[0]
    k = st.columns(4)
    k[0].metric("City / region", f"{row.Store_Location} / {row.Region}")
    k[1].metric("Revenue rank", f"{row.Revenue_Rank} of 8")
    k[2].metric("Growth rank", f"{row.Growth_Rank} of 8", f"{row.YoY_Growth:+.1%} YoY", delta_color="off")
    k[3].metric("Avg store rating", f"{row.Avg_Rating:.2f}")
    st.dataframe(seg[seg.Store_ID == s][["Product_Category", "segment", "Revenue", "YoY_Growth", "action"]].round(3), hide_index=True, width="stretch")

# ------------------------------------------------------------------ stats
with t_stats:
    T = D["tests"].copy()
    st.markdown("Which factors move **revenue per sale line**? Kruskal-Wallis tests (Spearman for numeric columns); "
                "effect size matters more than p-values here because 73k rows make trivial gaps 'significant'.")
    T["note"] = T.factor.map(lambda x: "mechanical: revenue = price × units" if x in MECHANICAL else "")
    fig = px.bar(T.sort_values("effect_size"), x="effect_size", y="factor", color="effect", orientation="h", title="Effect size by factor")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(T.round(4), hide_index=True, width="stretch")
    rep = D["report"]
    with st.expander("Data quality report"):
        st.json(rep)
        st.caption(f"{rep['date_cells_swapped_by_excel']:,} date cells had day and month swapped by Excel and were repaired. "
                   "Product_ID is not a stable product key (same ID appears in several categories).")

# ------------------------------------------------------------------ AI insights
with t_ai:
    tests = D["tests"]
    real = tests[~tests.factor.isin(MECHANICAL)].sort_values("effect_size", ascending=False).iloc[0]
    tot = fc[(fc.scope_type == "Total")]
    nxt, lastn = tot.dropna(subset=["forecast"]).head(13).forecast.sum(), tot.dropna(subset=["actual"]).tail(13).actual.sum()
    spread_store = (by_store.max() - by_store.min()) / by_store.mean() * 100
    facts = {
        "period": f"{start.date()} to {end.date()}", "filters": {"stores": stores, "categories": cats},
        "net_revenue": round(f.Revenue.sum()), "yoy_growth": None if yoy is None else round(yoy, 4),
        "top_store": by_store.idxmax(), "bottom_store": by_store.idxmin(), "store_spread_pct": round(spread_store, 1),
        "top_category": by_cat.idxmax(), "bottom_category": by_cat.idxmin(),
        "category_spread_pct": round((by_cat.max() - by_cat.min()) / by_cat.mean() * 100, 1),
        "forecast_13w_vs_last_13w_pct": round((nxt / lastn - 1) * 100, 1), "forecast_model": D["fmeta"]["best_model"],
        "forecast_beats_mean_baseline": D["fmeta"]["meaningful_gain"], "typical_weekly_error_pct": round(D["fmeta"]["best_wape"], 1),
        "strongest_non_mechanical_driver": f"{real.factor} (effect size {real.effect_size:.4f}, {real.effect})",
        "segments_meaningful": D["smeta"]["meaningful_structure"]}

    def narrative(x):
        g = "no year-on-year data" if x["yoy_growth"] is None else f"{x['yoy_growth']:+.1%} year over year"
        out = [f"**Performance.** Net revenue for the selection is {money(x['net_revenue'])} ({g}). "
               f"{x['top_store']} leads and {x['bottom_store']} trails, but the gap is only {x['store_spread_pct']}% of the average store; "
               f"categories differ by {x['category_spread_pct']}% ({x['top_category']} highest)."]
        out.append(f"**Drivers.** Outside price and quantity (which define revenue), the strongest factor is {x['strongest_non_mechanical_driver']}. "
                   "Store, category, weekday, month, holiday and promotion effects are statistically negligible.")
        out.append(f"**Outlook.** The {x['forecast_model']} model projects the next 13 weeks at {x['forecast_13w_vs_last_13w_pct']:+.1f}% vs the last 13 weeks, "
                   f"with typical weekly error of about {x['typical_weekly_error_pct']}%. "
                   + ("It beats the simple-average baseline." if x["forecast_beats_mean_baseline"] else "It does not meaningfully beat a simple average, so plan on a flat run-rate."))
        recs = ("**Recommendations.** (1) Growth will not come from reallocating between current stores or categories - they perform alike; "
                "test levers outside the data (new ranges, pricing, local marketing). (2) Revenue is set by price × quantity: focus on "
                "units per transaction and high-price-band mix. (3) Discounts cut net revenue per line without lifting volume; review the discount policy. ")
        recs += ("(4) Treat store segments as weak signals only." if not x["segments_meaningful"] else "(4) Use the segments to target actions.")
        out.append(recs)
        return "\n\n".join(out)

    st.subheader("Auto-generated summary for the current filters")
    st.markdown(narrative(facts))
    st.divider()
    if os.getenv("ANTHROPIC_API_KEY"):
        if st.button("Rewrite as an executive briefing with Claude"):
            try:
                import anthropic
                msg = anthropic.Anthropic().messages.create(
                    model="claude-sonnet-5-5", max_tokens=700,
                    messages=[{"role": "user", "content": "Write a concise executive briefing (under 200 words) for retail management from these "
                               "analytics facts. Do not invent numbers, and be candid about weak or absent effects.\n" + json.dumps(facts)}])
                st.markdown(msg.content[0].text)
            except Exception as e:  # noqa: BLE001
                st.error(f"Claude request failed: {e}")
    else:
        st.caption("Set the ANTHROPIC_API_KEY environment variable to enable an LLM-written executive briefing.")
