# Retail Analytics & AI-Powered Sales Forecasting System

End-to-end pipeline + Streamlit dashboard for `Retail_Sales_Data` (73,000 sale lines, Jan 2023 - Dec 2024, 8 stores, 5 categories).

## Run
```bash
pip install -r requirements.txt
python run_pipeline.py data/raw/Retail_Sales_Data.xlsx   # clean -> stats -> forecast -> segment  (~10 s)
streamlit run app/dashboard.py
```
Optional: `export ANTHROPIC_API_KEY=...` enables the LLM-written executive briefing.

## Layout
| Path | Purpose |
|---|---|
| `src/cleaning.py` | Repairs dates, validates integrity, adds features -> `data/processed/clean.parquet` |
| `src/eda_stats.py` | Kruskal-Wallis / Spearman tests with effect sizes -> `outputs/stat_tests.csv` |
| `src/forecast.py` | 8 models, rolling-origin backtest, forecasts for total/store/category |
| `src/segment.py` | K-Means on store x category units + noise-baseline test |
| `app/dashboard.py` | 6-tab dashboard (Overview, Deep dive, Forecast, Segments, Drivers, AI insights) |

## Key findings
1. **Data defect:** 28,643 dates were day/month-swapped by Excel (any day <= 12). Fixed in `fix_date`; verified by the holiday flag falling only in Oct-Dec afterwards.
2. **Revenue is flat:** 2024 vs 2023 = -0.7%. Stores, categories, regions, weekdays, months, promotions, holidays and customer types all differ by < ~5% with negligible effect sizes.
3. **Only price and quantity matter** (they define revenue). Discount depth has a small negative effect on net revenue per line.
4. **Forecast:** weekly total, 3-fold backtest. Best model (damped Holt) beats the historical mean by just 0.6% WAPE (~4.1%); Prophet, LightGBM and seasonal-naive are worse. Conclusion: plan on a flat run-rate.
5. **Segments:** silhouette 0.15 (noise level ~0.15, "substantial structure" >= 0.25) - segments are indicative only.

## Limitations
- Only 2 years of history; yearly seasonality cannot be learned reliably.
- Currency not stated in the file (INR assumed from store cities).
- `Product_ID` is not a stable product key (same ID under several categories).
- The data looks synthetic/uniform; on real data, re-run the pipeline - models and tests will pick up real signal.
