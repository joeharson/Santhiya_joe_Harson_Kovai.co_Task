"""Task 2 forecasting pipeline — phase 1: validated daily forecasting scaffold.

Run from repository root:
    uv run --project Task_2/code python Task_2/code/run_task2.py

This script reuses Task 1 inputs and never refills masked outage/DST dates.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "Data/processed"
TASK1 = ROOT / "Task_1"
TASK2 = ROOT / "Task_2"
OUTPUTS = TASK2 / "outputs"
MODELS = TASK2 / "models"
FORECAST_START = pd.Timestamp("2026-12-01")
FORECAST_END = pd.Timestamp("2026-12-07")
STEP_DATE = pd.Timestamp("2026-01-09")
HOLIDAYS = set(USFederalHolidayCalendar().holidays("2023-01-01", "2026-12-31"))


def load_daily() -> tuple[pd.DataFrame, dict]:
    """Aggregate Total only, flagging any non-24-valid-hour date as unavailable.

    Spring DST dates have 23 physical valid readings. They remain unavailable for daily
    modelling in this conservative first implementation; no synthetic 24th hour is added.
    """
    hourly = pd.read_csv(PROC / "hourly_cleaned_with_flags.csv", parse_dates=["Date"])
    valid = (
        hourly.Total.notna()
        & ~hourly.structural_dst_placeholder.astype(bool)
        & ~hourly.suspected_zero_outage.astype(bool)
    )
    x = hourly.assign(date=hourly.Date.dt.normalize(), valid=valid)
    daily = x.loc[x.valid].groupby("date").agg(Total=("Total", "sum"), valid_hours=("Total", "size"))
    all_dates = pd.DataFrame(index=pd.date_range("2023-01-01", "2026-11-30", freq="D"))
    daily = all_dates.join(daily)
    daily.index.name = "date"
    daily["valid_day"] = daily.valid_hours.eq(24)
    daily.loc[~daily.valid_day, "Total"] = np.nan
    daily["weekday"] = daily.index.day_of_week
    daily["month"] = daily.index.month
    daily["post_step"] = (daily.index >= STEP_DATE).astype(int)
    daily["holiday"] = daily.index.isin(HOLIDAYS).astype(int)
    facts = {
        "dates": len(daily),
        "valid_days": int(daily.valid_day.sum()),
        "partial_days": int((~daily.valid_day).sum()),
        "outage_partial_days": {str(k.date()): int(v) for k, v in daily.loc["2026-11-13":"2026-11-18"].valid_hours.fillna(0).astype(int).items()},
        "dst_partial_days": daily.loc[daily.valid_hours.eq(23)].index.strftime("%Y-%m-%d").tolist(),
        "baseline_week_masked_days": daily.loc["2026-11-24":"2026-11-30"].index[~daily.loc["2026-11-24":"2026-11-30"].valid_day].strftime("%Y-%m-%d").tolist(),
        "target_weekdays": {str(d.date()): d.day_name() for d in pd.date_range(FORECAST_START, FORECAST_END)},
    }
    return daily, facts


def seasonal_naive(history: pd.Series, date: pd.Timestamp) -> float:
    """Required baseline: same weekday last week. Returns NaN if its source is masked."""
    return float(history.get(date - pd.Timedelta(days=7), np.nan))


def same_weekday_4w(history: pd.Series, date: pd.Timestamp, holidays: set[pd.Timestamp]) -> float:
    candidates = [date - pd.Timedelta(days=7 * k) for k in range(1, 5)]
    vals = [history.get(d, np.nan) for d in candidates if d not in holidays]
    vals = [v for v in vals if pd.notna(v)]
    return float(np.mean(vals)) if vals else np.nan


def regression_features(history: pd.Series, date: pd.Timestamp, treatment: str) -> dict | None:
    """Features are constructed only from values available at the forecast origin."""
    # A masked lag is left as NaN (never substituted with an outage zero). The
    # histogram booster natively handles this missingness; the 7-day rolling window
    # remains strict because it represents an actual recent-demand aggregate.
    lags = {f"lag_{lag}": history.get(date - pd.Timedelta(days=lag), np.nan) for lag in [7, 14, 28, 364]}
    vals = [history.get(date - pd.Timedelta(days=i), np.nan) for i in range(1, 8)]
    if any(pd.isna(vals)):
        return None
    daynum = (date - pd.Timestamp("2023-01-01")).days
    out = {
        **lags, "roll7": float(np.mean(vals)), "weekday": date.day_of_week,
        "month": date.month, "holiday": int(date in HOLIDAYS),
        "sin1": math.sin(2 * math.pi * daynum / 365.25), "cos1": math.cos(2 * math.pi * daynum / 365.25),
    }
    if treatment == "regime_feature": out["post_step"] = int(date >= STEP_DATE)
    if treatment == "trend": out["trend"] = daynum / 365.25
    return out


def fit_hgb(train: pd.Series, treatment: str):
    """Fit the final HGB estimator and return estimator plus its ordered features."""
    rows, y, row_dates = [], [], []
    for date in train.index:
        f = regression_features(train, date, treatment)
        if f is not None and pd.notna(train.loc[date]):
            rows.append(f); y.append(train.loc[date]); row_dates.append(date)
    if len(rows) < 100:
        return None, [], 0
    features = sorted(rows[0])
    model = HistGradientBoostingRegressor(
        max_iter=30, learning_rate=.08, max_leaf_nodes=10,
        l2_regularization=2, random_state=42,
    )
    weights = None
    if treatment == "recency":
        row_index = pd.DatetimeIndex(row_dates)
        age = (row_index.max() - row_index).days.to_numpy()
        weights = np.exp(-np.log(2) * age / 180)  # 180-day half-life
    model.fit(pd.DataFrame(rows)[features], y, sample_weight=weights)
    return model, features, len(y)


def recursive_hgb(train: pd.Series, future_dates: list[pd.Timestamp], treatment: str) -> list[float]:
    """Fit on a valid prefix, then recursive seven-step forecasts with no future target use."""
    model, features, n_train = fit_hgb(train, treatment)
    if model is None:
        return [np.nan] * len(future_dates)
    hist = train.copy(); out = []
    for date in future_dates:
        f = regression_features(hist, date, treatment)
        if f is None: pred = np.nan
        else: pred = max(0.0, float(model.predict(pd.DataFrame([f])[features])[0]))
        out.append(pred); hist.loc[date] = pred
    return out


def folds(daily: pd.DataFrame, minimum_train_days: int = 400) -> list[pd.Timestamp]:
    """Expanding, 7-day origins. Origins must have seven valid future targets."""
    candidates = pd.date_range(daily.index.min() + pd.Timedelta(days=minimum_train_days), "2026-11-23", freq="7D")
    valid = [o for o in candidates if daily.loc[o:o + pd.Timedelta(days=6), "valid_day"].all()]
    # 30+ folds retain all available Nov–Dec 2024/25 origins and a recent set.
    priority = [o for o in valid if o.year in [2024, 2025] and o.month in [11, 12]]
    recent = valid[-24:]
    return sorted(set(priority + recent))


def score(actual: np.ndarray, pred: np.ndarray, seasonal_pred: np.ndarray) -> dict:
    err = actual - pred
    mae = mean_absolute_error(actual, pred)
    return {
        "MAE": float(mae), "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "sMAPE": float(np.mean(2 * np.abs(err) / (np.abs(actual) + np.abs(pred))) * 100),
        "MASE": float(mae / mean_absolute_error(actual, seasonal_pred)),
    }


def backtest(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    origins = folds(daily)
    holiday_set = HOLIDAYS
    detail = []
    for origin in origins:
        train = daily.loc[:origin - pd.Timedelta(days=1), "Total"].dropna()
        dates = list(pd.date_range(origin, periods=7))
        actual = daily.loc[dates, "Total"].to_numpy()
        models = {
            "seasonal_naive_t7": [seasonal_naive(train, dt) for dt in dates],
            "same_weekday_4w": [same_weekday_4w(train, dt, holiday_set) for dt in dates],
            "hgb_post_step_feature": recursive_hgb(train, dates, "regime_feature"),
            "hgb_post_step_only": recursive_hgb(train.loc[train.index >= STEP_DATE], dates, "none"),
            "hgb_trend": recursive_hgb(train, dates, "trend"),
            "hgb_recency_180d": recursive_hgb(train, dates, "recency"),
        }
        for model, pred in models.items():
            for h, (dt, y, yp) in enumerate(zip(dates, actual, pred), 1):
                detail.append({"origin": origin, "date": dt, "horizon": h, "model": model, "actual": y, "prediction": yp, "winter_fold": int(dt.month in [11, 12, 1, 2]), "holiday_week": int(any(d in holiday_set for d in dates))})
    detail = pd.DataFrame(detail).dropna()
    baseline = detail.loc[detail.model.eq("seasonal_naive_t7"), ["origin", "date", "actual", "prediction"]].rename(columns={"prediction":"seasonal"})
    hgb = detail.loc[detail.model.eq("hgb_trend"), ["origin","date","horizon","actual","prediction","winter_fold","holiday_week"]]
    four = detail.loc[detail.model.eq("same_weekday_4w"), ["origin","date","prediction"]].rename(columns={"prediction":"four_week"})
    ensemble = hgb.merge(four,on=["origin","date"])
    ensemble["prediction"] = .6 * ensemble.prediction + .4 * ensemble.four_week
    ensemble["model"] = "ensemble_60pct_hgb_trend_40pct_4w"
    detail = pd.concat([detail, ensemble[detail.columns]], ignore_index=True)
    out=[]
    for model, g in detail.groupby("model"):
        joined=g.merge(baseline,on=["origin","date","actual"])
        met=score(joined.actual.to_numpy(),joined.prediction.to_numpy(),joined.seasonal.to_numpy())
        wins=(np.abs(joined.actual-joined.prediction)<np.abs(joined.actual-joined.seasonal)).mean()*100
        out.append({"model":model,"n_predictions":len(joined),"win_rate_vs_t7_pct":wins,**met})
    return detail, pd.DataFrame(out).sort_values("MAE")


def final_forecast(daily: pd.DataFrame, selected: str, residuals: pd.DataFrame) -> pd.DataFrame:
    train = daily.loc[:"2026-11-30", "Total"].dropna()
    dates=list(pd.date_range(FORECAST_START, FORECAST_END))
    hol=HOLIDAYS
    sn=[seasonal_naive(train,d) for d in dates]
    sw=[same_weekday_4w(train,d,hol) for d in dates]
    hgb_trend=recursive_hgb(train,dates,"trend")
    hgb_regime=recursive_hgb(train,dates,"regime_feature")
    hgb_recent=recursive_hgb(train,dates,"recency")
    options={
        "seasonal_naive_t7":sn, "same_weekday_4w":sw, "hgb_trend":hgb_trend,
        "hgb_post_step_feature":hgb_regime, "hgb_recency_180d":hgb_recent,
        "ensemble_60pct_hgb_trend_40pct_4w":[.6*a+.4*b for a,b in zip(hgb_trend,sw)],
    }
    pred=np.asarray(options[selected])
    rs=residuals.loc[residuals.model.eq(selected)].copy();rs["error"]=rs.actual-rs.prediction
    bounds=[]
    for horizon, point in enumerate(pred,1):
        e=rs.loc[rs.horizon.eq(horizon),"error"]
        bounds.append([max(0,point+e.quantile(.10)),point+e.quantile(.90),max(0,point+e.quantile(.025)),point+e.quantile(.975)])
    b=np.asarray(bounds)
    return pd.DataFrame({"date":dates,"weekday":[d.day_name() for d in dates],"forecast":pred,"pi80_lower":b[:,0],"pi80_upper":b[:,1],"pi95_lower":b[:,2],"pi95_upper":b[:,3],"selected_model":selected,"seasonal_naive_t7":sn,"same_weekday_4w":sw,"hgb_trend":hgb_trend})


def main() -> None:
    started=time.time(); OUTPUTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    daily, checks=load_daily()
    details, summary=backtest(daily)
    selected=summary.iloc[0].model
    forecast=final_forecast(daily,selected,details)
    final_train = daily.loc[:"2026-11-30", "Total"].dropna()
    estimator, feature_order, n_rows = fit_hgb(final_train, "trend")
    joblib.dump(estimator, MODELS / "hgb_trend_component_daily.joblib")
    manifest = {
        "model_id": "ensemble_60pct_hgb_trend_40pct_4w",
        "target": "daily Total crossings",
        "training_end": "2026-11-30",
        "training_observations": n_rows,
        "feature_order": feature_order,
        "hyperparameters": estimator.get_params(),
        "selection": f"{selected} selected by lowest mean rolling-origin MAE across {details.origin.nunique()} expanding 7-day folds.",
        "ensemble_formula": "0.60 × HGB trend-model forecast + 0.40 × holiday-safe four-week same-weekday mean",
        "serialized_component": "hgb_trend_component_daily.joblib",
        "missing_lag_policy": "Masked outage/DST lags stay NaN; HGB handles missing lags natively. The recent 7-day rolling feature requires seven valid historical days.",
        "notes": "Model uses only Total history plus date-derived calendar/Fourier/regime features; no weather, West or East input."
    }
    (MODELS / "selected_model_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    daily.reset_index().to_csv(PROC / "daily_forecasting_input_task2.csv",index=False)
    details.to_csv(OUTPUTS / "rolling_origin_predictions_daily.csv",index=False)
    summary.to_csv(OUTPUTS / "model_comparison.csv",index=False)
    forecast.to_csv(OUTPUTS / "forecast_daily.csv",index=False)
    (OUTPUTS / "data_checks.json").write_text(json.dumps(checks,indent=2,default=str))
    plt.figure(figsize=(11,5));plt.plot(forecast.date,forecast.forecast,"o-",label=f"Selected: {selected}");plt.plot(forecast.date,forecast.seasonal_naive_t7,"o--",label="Seasonal naive t-7");plt.plot(forecast.date,forecast.same_weekday_4w,"o--",label="4-week same weekday");plt.fill_between(forecast.date,forecast.pi80_lower,forecast.pi80_upper,alpha=.2,label="80% empirical interval");plt.title("7-day forecast: Thanksgiving depresses the t-7 baseline");plt.ylabel("Daily Total crossings");plt.legend();plt.tight_layout();plt.savefig(TASK2/"charts/final_daily_forecast.png",dpi=200);plt.close()
    (OUTPUTS / "run_summary.txt").write_text(f"Runtime seconds: {time.time()-started:.1f}\nFolds: {details.origin.nunique()}\nSelected model: {selected}\nSelection criterion: lowest mean MAE\n")
    print(summary.to_string(index=False)); print("\nFinal target-week forecast\n",forecast.to_string(index=False))


if __name__ == "__main__":
    main()
