"""Step 3 - weekly revenue forecasting with rolling-origin backtests.

Why weekly: daily revenue is ~13% noise around a flat mean; weekly aggregation
removes most of it. Complete Mon-Sun weeks only (104 weeks, 2 Jan 2023 - 29 Dec 2024).
Why rolling-origin: with only 2 years of data a single holdout is a lottery.
"""
import json
import logging
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

from cleaning import OUT, PROC

warnings.filterwarnings("ignore")  # statsmodels convergence chatter
for name in ("cmdstanpy", "prophet"):
    logging.getLogger(name).setLevel(logging.ERROR)

HORIZON_CV, ORIGINS, FUTURE_WEEKS = 13, [65, 78, 91], 26
WEEKS = pd.date_range("2023-01-02", "2024-12-23", freq="W-MON")


# ---------------------------------------------------------------- models: f(train: Series, h) -> array
def m_mean(tr, h): return np.repeat(tr.mean(), h)
def m_trail8(tr, h): return np.repeat(tr.iloc[-8:].mean(), h)
def m_snaive(tr, h):
    if len(tr) < 52: return m_mean(tr, h)
    return np.array([tr.values[-52 + (i % 52)] for i in range(h)])
def m_ses(tr, h): return SimpleExpSmoothing(tr.values, initialization_method="estimated").fit().forecast(h)
def m_holt(tr, h):
    return ExponentialSmoothing(tr.values, trend="add", damped_trend=True, initialization_method="estimated").fit().forecast(h)
def m_arima(tr, h): return ARIMA(tr.values, order=(1, 0, 1)).fit().forecast(h)


def m_prophet(tr, h):
    from prophet import Prophet
    for n in ("cmdstanpy", "prophet"):
        lg = logging.getLogger(n); lg.setLevel(logging.CRITICAL); lg.propagate = False; lg.handlers.clear()
    m = Prophet(yearly_seasonality=3, weekly_seasonality=False, daily_seasonality=False)
    m.fit(pd.DataFrame({"ds": tr.index, "y": tr.values}))
    fut = pd.DataFrame({"ds": pd.date_range(tr.index[-1] + pd.Timedelta(weeks=1), periods=h, freq="7D")})
    return m.predict(fut)["yhat"].values


def m_lgbm(tr, h):
    y, idx = tr.values.astype(float), tr.index

    def feats(hist, d):
        return [hist[-1], hist[-2], hist[-4], hist[-8], np.mean(hist[-4:]), np.mean(hist[-8:]), d.isocalendar().week, d.month]

    X = [feats(y[:t], idx[t]) for t in range(8, len(y))]
    mdl = LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=5, subsample=0.8,
                        subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1).fit(np.array(X), y[8:])
    hist, out = list(y), []
    for i in range(h):
        p = mdl.predict(np.array([feats(hist, idx[-1] + pd.Timedelta(weeks=i + 1))]))[0]
        out.append(p); hist.append(p)
    return np.array(out)


MODELS = {"Historical mean": m_mean, "Trailing 8-wk mean": m_trail8, "Seasonal naive (52 wk)": m_snaive,
          "Exp. smoothing (SES)": m_ses, "Holt (damped trend)": m_holt, "ARIMA(1,0,1)": m_arima,
          "Prophet": m_prophet, "LightGBM (lags)": m_lgbm}


# ---------------------------------------------------------------- metrics / backtest
def metrics(a, f):
    a, f = np.asarray(a), np.asarray(f)
    return {"WAPE": np.abs(a - f).sum() / a.sum() * 100, "MAE": np.abs(a - f).mean(),
            "RMSE": np.sqrt(((a - f) ** 2).mean()), "MAPE": (np.abs(a - f) / a).mean() * 100}


def backtest(s: pd.Series, models: dict, with_residuals=False):
    rows, resid = [], {k: [] for k in models}
    for o in ORIGINS:
        tr, te = s.iloc[:o], s.iloc[o:o + HORIZON_CV]
        for name, fn in models.items():
            f = fn(tr, len(te))
            resid[name].extend((te.values - f).tolist())
            rows.append({"model": name, "origin": o, **metrics(te.values, f)})
    res = pd.DataFrame(rows)
    return (res, resid) if with_residuals else res


def weekly_series(df, col=None, val=None) -> pd.Series:
    d = df if col is None else df[df[col] == val]
    return d.groupby("Week").Revenue.sum().reindex(WEEKS, fill_value=0.0)


def final_forecast(s, fn, resid):
    f = fn(s, FUTURE_WEEKS)
    sd = np.std(resid)
    dates = pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=FUTURE_WEEKS, freq="W-MON")
    return pd.DataFrame({"week": dates, "forecast": f, "lo": f - 1.2816 * sd, "hi": f + 1.2816 * sd})


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    total = weekly_series(df)

    print("Backtesting all models on total weekly revenue ...")
    bt = backtest(total, MODELS)
    summary = bt.groupby("model")[["WAPE", "MAE", "RMSE", "MAPE"]].mean()
    summary["last_fold_WAPE (Oct-Dec 24)"] = bt[bt.origin == ORIGINS[-1]].set_index("model").WAPE
    summary = summary.sort_values("WAPE")
    base = summary.loc["Historical mean", "WAPE"]
    summary["vs_mean_baseline_pct"] = (summary.WAPE / base - 1) * 100
    summary.reset_index().to_csv(OUT / "forecast_metrics.csv", index=False)
    print(summary.round(2).to_string())

    best = summary.index[0]
    gain = -summary.loc[best, "vs_mean_baseline_pct"]
    meta = {"best_model": best, "best_wape": float(summary.loc[best, "WAPE"]), "baseline_wape": float(base),
            "improvement_vs_mean_pct": float(gain), "meaningful_gain": bool(best != "Historical mean" and gain >= 5),
            "weeks_of_history": len(total), "cv_origins": ORIGINS, "cv_horizon_weeks": HORIZON_CV}
    (OUT / "forecast_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)

    # forecasts with the selected model for total + every store + every category
    scopes = [("Total", "All", None, None)]
    scopes += [("Store", v, "Store_ID", v) for v in sorted(df.Store_ID.unique())]
    scopes += [("Category", v, "Product_Category", v) for v in sorted(df.Product_Category.unique())]
    fn, out = MODELS[best], []
    for kind, name, col, val in scopes:
        s = weekly_series(df, col, val)
        _, resid = backtest(s, {best: fn}, with_residuals=True)
        fc = final_forecast(s, fn, resid[best])
        hist = pd.DataFrame({"week": s.index, "actual": s.values})
        out.append(pd.concat([hist, fc]).assign(scope_type=kind, scope=name))
    pd.concat(out).to_csv(OUT / "forecasts.csv", index=False)
    print("saved forecasts for", len(scopes), "scopes")


if __name__ == "__main__":
    main()
