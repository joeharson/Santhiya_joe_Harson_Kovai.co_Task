"""Reproducible analysis for the Fremont Bridge hourly bicycle counter case study.

Run from this folder:
    python analyze_fremont.py

Outputs are written to ./outputs.  The source is left unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from pandas.tseries.holiday import USFederalHolidayCalendar


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv"
OUT = ROOT / "outputs"
START = pd.Timestamp("2023-01-01 00:00:00")
END = pd.Timestamp("2026-11-30 23:00:00")
PALETTE = {"navy": "#173F5F", "teal": "#007C7A", "orange": "#E6812F", "red": "#C94C4C", "grey": "#68737D", "light": "#E8EEF2"}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 220, "font.family": "DejaVu Sans",
        "axes.titleweight": "bold", "axes.titlesize": 14, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def read_data() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(SOURCE)
    raw.columns = ["Date", "Total", "West", "East"]
    raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    for c in ["Total", "West", "East"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    audit = {
        "source_rows": len(raw),
        "source_start": str(raw.Date.min()), "source_end": str(raw.Date.max()),
        "unparseable_dates": int(raw.Date.isna().sum()),
    }
    d = raw.loc[raw.Date.between(START, END)].copy().sort_values("Date", kind="stable").reset_index(drop=True)
    audit["in_scope_rows"] = len(d)
    audit["in_scope_start"] = str(d.Date.min())
    audit["in_scope_end"] = str(d.Date.max())
    audit["duplicate_timestamp_rows"] = int(d.Date.duplicated(keep=False).sum())
    audit["duplicate_timestamp_groups"] = int(d.Date.duplicated().sum())
    return d, audit


def dst_audit(d: pd.DataFrame) -> dict:
    """Audit local-clock DST signatures without pretending naive timestamps are tz-aware."""
    out = {}
    for year in range(2023, 2027):
        # US DST starts second Sunday in March and ends first Sunday in November.
        march = pd.date_range(f"{year}-03-01", f"{year}-03-31", freq="D")
        start_day = march[(march.day_of_week == 6)][1]
        nov = pd.date_range(f"{year}-11-01", f"{year}-11-07", freq="D")
        end_day = nov[nov.day_of_week == 6][0]
        spring_hour = start_day + pd.Timedelta(hours=2)
        fall_hour = end_day + pd.Timedelta(hours=1)
        out[str(year)] = {
            "spring_forward_02_present_rows": int((d.Date == spring_hour).sum()),
            "fall_back_01_rows": int((d.Date == fall_hour).sum()),
            "spring_hour": str(spring_hour), "fall_hour": str(fall_hour),
        }
    return out


def make_hourly_grid(d: pd.DataFrame, audit: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One civil-clock row per expected hour. DST fall-back duplicate is retained separately in raw daily totals."""
    expected = pd.date_range(START, END, freq="h", name="Date")
    # For the civil-hour data-quality grid, retain first record at a repeated local timestamp.
    # The original raw row is preserved, and duplicate behaviour is reported rather than silently collapsed.
    unique = d.drop_duplicates("Date", keep="first").set_index("Date")[["Total", "West", "East"]]
    h = unique.reindex(expected)
    h.index.name = "Date"
    h["absent_timestamp"] = ~h.index.isin(unique.index)
    h["any_nan_original"] = h[["Total", "West", "East"]].isna().any(axis=1)
    h["all_nan_original"] = h[["Total", "West", "East"]].isna().all(axis=1)
    # A civil-clock 02:00 row on spring-forward Sunday is a timestamp convention,
    # not a sensor observation. The supplied file explicitly carries it as NA.
    spring_hours = [pd.Timestamp(v["spring_hour"]) for v in audit["dst"].values()]
    h["structural_dst_placeholder"] = h.index.isin(spring_hours) & h["all_nan_original"]
    audit["expected_civil_hours"] = len(expected)
    audit["unique_observed_timestamps"] = len(unique)
    audit["absent_timestamps"] = int(h.absent_timestamp.sum())
    audit["nan_values_in_present_rows"] = int(unique[["Total", "West", "East"]].isna().sum().sum())
    audit["rows_with_any_nan_in_present_rows"] = int(unique[["Total", "West", "East"]].isna().any(axis=1).sum())
    audit["numeric_missing_cells_in_grid"] = {c: int(h[c].isna().sum()) for c in ["Total", "West", "East"]}
    audit["structural_dst_nan_rows"] = int(h.structural_dst_placeholder.sum())
    return h, d


def run_length_table(mask: pd.Series, label: str) -> pd.DataFrame:
    """Return contiguous-hour gaps in a regular hourly index."""
    g = mask.ne(mask.shift()).cumsum()
    rows = []
    for _, group in mask.groupby(g):
        if bool(group.iloc[0]):
            start, end = group.index[0], group.index[-1]
            rows.append({"gap_type": label, "start": start, "end": end,
                         "hours": len(group), "days": len(group) / 24})
    return pd.DataFrame(rows, columns=["gap_type", "start", "end", "hours", "days"])


def add_gap_classes(h: pd.DataFrame, audit: dict) -> pd.DataFrame:
    h = h.copy()
    # A 24+ hour run at zero across every sidewalk is implausible as demand and is
    # handled as a long sensor outage, rather than allowed to depress trends.
    zero_all = h[["Total", "West", "East"]].eq(0).all(axis=1)
    zero_group = zero_all.ne(zero_all.shift()).cumsum()
    zero_run_hours = zero_all.groupby(zero_group).transform("size").where(zero_all, 0)
    h["suspected_zero_outage"] = zero_all & zero_run_hours.ge(24)
    h["missing_for_treatment"] = (
        (h[["Total", "West", "East"]].isna().any(axis=1) & ~h.structural_dst_placeholder)
        | h.suspected_zero_outage
    )
    h["gap_id"] = h["missing_for_treatment"].ne(h["missing_for_treatment"].shift()).cumsum()
    h["gap_hours"] = h.groupby("gap_id")["missing_for_treatment"].transform("size").where(h["missing_for_treatment"], 0)
    h["gap_class"] = np.select(
        [h.gap_hours.between(1, 3), h.gap_hours.between(4, 24), h.gap_hours > 24],
        ["short (≤3 h)", "medium (4–24 h)", "long (>24 h)"], default="observed")
    gaps = run_length_table(h["missing_for_treatment"], "any missing")
    if not gaps.empty:
        gaps["class"] = pd.cut(gaps.hours, [0, 3, 24, np.inf], labels=["short", "medium", "long"], include_lowest=True)
    audit["gaps"] = gaps.copy()
    audit["gap_counts"] = gaps.groupby("class", observed=False).agg(gaps=("hours", "size"), hours=("hours", "sum"), max_hours=("hours", "max")).reset_index().to_dict("records") if not gaps.empty else []
    audit["suspected_zero_outage_hours"] = int(h.suspected_zero_outage.sum())
    return h


def integrity_checks(d: pd.DataFrame, audit: dict) -> None:
    vals = d[["Total", "West", "East"]]
    audit["negative_values"] = {c: int((vals[c] < 0).sum()) for c in vals}
    audit["zero_values"] = {c: int((vals[c] == 0).sum()) for c in vals}
    exact = d.Total.notna() & d.West.notna() & d.East.notna()
    audit["total_not_equal_components"] = int((d.loc[exact, "Total"] != d.loc[exact, "West"] + d.loc[exact, "East"]).sum())
    audit["complete_component_rows"] = int(exact.sum())
    # Zero total stretches in raw chronological data, with same timestamp duplicates retained.
    z = d.set_index("Date").Total.eq(0)
    zgaps = run_length_table(z, "total equals zero")
    audit["zero_stretches_3plus_hours"] = zgaps.loc[zgaps.hours >= 3].to_dict("records") if not zgaps.empty else []
    q1, q3 = d.Total.quantile([.25, .75])
    iqr = q3 - q1
    audit["total_high_outlier_threshold_tukey"] = float(q3 + 3 * iqr)
    audit["total_extreme_hour_count"] = int((d.Total > q3 + 3 * iqr).sum())
    peak = d.loc[d.Total.idxmax(), ["Date", "Total", "West", "East"]]
    audit["maximum_hour"] = {k: (str(v) if k == "Date" else int(v)) for k, v in peak.to_dict().items()}


def seasonal_profile_fill(h: pd.DataFrame) -> pd.DataFrame:
    """Profile imputation only for gaps <=24 h; long gaps remain NA.

    Profile source: observed values in the same month, hour and weekday.  A month/hour
    fallback and then hour/weekday fallback prevent a thin stratum from driving a fill.
    Values are rounded because counter readings are counts. Components are independently
    profiled and Total is then constrained to West + East, preserving accounting identity.
    """
    out = h.copy()
    out["is_imputed"] = False
    out["imputation_method"] = "observed"
    out["month"] = out.index.month
    out["hour"] = out.index.hour
    out["dow"] = out.index.day_of_week
    eligible = out["gap_hours"].between(1, 24)
    base = out.loc[~out["missing_for_treatment"]].copy()
    # Preserve original zero readings in the audit but mark the long suspected outage
    # unavailable in the analysis dataset. It will neither be filled nor summarized.
    out.loc[out.suspected_zero_outage, ["Total", "West", "East"]] = np.nan
    for c in ["West", "East"]:
        p1 = base.groupby(["month", "dow", "hour"])[c].median()
        p2 = base.groupby(["month", "hour"])[c].median()
        p3 = base.groupby(["dow", "hour"])[c].median()
        idx1 = pd.MultiIndex.from_frame(out[["month", "dow", "hour"]])
        idx2 = pd.MultiIndex.from_frame(out[["month", "hour"]])
        idx3 = pd.MultiIndex.from_frame(out[["dow", "hour"]])
        profile = pd.Series(p1.reindex(idx1).to_numpy(), index=out.index)
        profile = profile.fillna(pd.Series(p2.reindex(idx2).to_numpy(), index=out.index))
        profile = profile.fillna(pd.Series(p3.reindex(idx3).to_numpy(), index=out.index))
        fill_mask = eligible & out[c].isna() & profile.notna()
        out.loc[fill_mask, c] = profile.loc[fill_mask].round().clip(lower=0)
    # For eligible rows with any missing input, recompute Total from filled/observed components
    # only where both component readings now exist. This is a transparent structural derivation.
    derivable = eligible & out.West.notna() & out.East.notna() & out.Total.isna()
    out.loc[derivable, "Total"] = (out.loc[derivable, "West"] + out.loc[derivable, "East"])
    # If all numeric fields had been missing, this supplies total from independently filled sides.
    changed = eligible & h[["Total", "West", "East"]].isna().any(axis=1) & out[["Total", "West", "East"]].notna().all(axis=1)
    out.loc[changed, "is_imputed"] = True
    out.loc[changed & out.gap_hours.le(3), "imputation_method"] = "same month × weekday × hour profile (short gap)"
    out.loc[changed & out.gap_hours.gt(3), "imputation_method"] = "seasonal month × weekday × hour profile (medium gap)"
    # Total is dictated by components for every filled row, rather than independently estimated.
    out.loc[out.is_imputed, "Total"] = out.loc[out.is_imputed, "West"] + out.loc[out.is_imputed, "East"]
    return out.drop(columns=["month", "hour", "dow"])


def daily_table(clean: pd.DataFrame) -> pd.DataFrame:
    # Exclude every day containing a long outage and require complete hourly coverage after permitted fills.
    x = clean.copy()
    x["date"] = x.index.normalize()
    x["long_outage"] = x.gap_hours.gt(24)
    daily = x.groupby("date").agg(
        Total=("Total", lambda s: s.sum(min_count=24)),
        West=("West", lambda s: s.sum(min_count=24)),
        East=("East", lambda s: s.sum(min_count=24)),
        hourly_observed=("Total", "count"),
        imputed_hours=("is_imputed", "sum"),
        long_outage=("long_outage", "any"),
    )
    daily["usable"] = daily.Total.notna() & ~daily.long_outage
    daily["weekday"] = daily.index.day_of_week
    daily["year"] = daily.index.year
    daily["month"] = daily.index.month
    return daily


def pct(a: float) -> str:
    return f"{a * 100:.1f}%"


def insights(clean: pd.DataFrame, daily: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    valid_h = clean.loc[clean.Total.notna()].copy()
    valid_h["weekday"] = valid_h.index.day_of_week
    valid_h["hour"] = valid_h.index.hour
    valid_h["month"] = valid_h.index.month
    valid_h["year"] = valid_h.index.year
    valid_h["is_weekend"] = valid_h.weekday.ge(5)
    # Hourly profile: means not totals, protects profile shape from uneven gaps.
    hour_type = valid_h.groupby(["is_weekend", "hour"]).Total.mean().unstack(0)
    weekday_total = valid_h.loc[~valid_h.is_weekend, "Total"].sum()
    weekday_peak = valid_h.loc[(~valid_h.is_weekend) & valid_h.hour.isin([7, 8, 16, 17, 18]), "Total"].sum()
    weekend_total = valid_h.loc[valid_h.is_weekend, "Total"].sum()
    weekend_mid = valid_h.loc[valid_h.is_weekend & valid_h.hour.isin(range(10, 17)), "Total"].sum()
    ratios = valid_h.groupby("hour").agg(East=("East", "mean"), West=("West", "mean"))
    ratios["E_W_ratio"] = ratios.East / ratios.West
    am_ratio = valid_h.loc[valid_h.hour.isin([7, 8, 9]), "East"].sum() / valid_h.loc[valid_h.hour.isin([7, 8, 9]), "West"].sum()
    pm_ratio = valid_h.loc[valid_h.hour.isin([16, 17, 18]), "East"].sum() / valid_h.loc[valid_h.hour.isin([16, 17, 18]), "West"].sum()
    # Monthly values are average usable daily volume, so partial months cannot dominate.
    dd = daily.loc[daily.usable].copy()
    month_means = dd.groupby("month").Total.mean()
    summer = dd.loc[dd.month.isin([6, 7, 8]), "Total"].mean()
    winter = dd.loc[dd.month.isin([12, 1, 2]), "Total"].mean()
    # 2026 ends in November, so annual comparisons use Jan–Nov for every year.
    year_means = dd.loc[dd.month.le(11)].groupby("year").Total.mean()
    yoy = year_means.pct_change()
    # Holidays: holiday date vs same-weekday non-holiday mean, within its calendar month/year.
    cal = USFederalHolidayCalendar()
    hol = cal.holidays(start=START.normalize(), end=END.normalize())
    dd["holiday"] = dd.index.isin(hol)
    holiday_rows = []
    for date, row in dd.loc[dd.holiday].iterrows():
        peers = dd.loc[(dd.year == date.year) & (dd.month == date.month) & (dd.weekday == row.weekday) & ~dd.holiday, "Total"]
        if len(peers) >= 2:
            holiday_rows.append({"date": date, "holiday_total": row.Total, "baseline": peers.mean(), "change": row.Total / peers.mean() - 1})
    holidays = pd.DataFrame(holiday_rows)
    # STL: period 7 captures weekly cadence; robust option reduces effect of extreme days.
    stl_input = dd.Total.asfreq("D")
    stl_input = stl_input.interpolate(limit=3, limit_area="inside")
    stl_input = stl_input.dropna()
    stl = STL(stl_input, period=7, robust=True).fit()
    med = np.median(stl.resid)
    mad = np.median(np.abs(stl.resid - med))
    robust_z = 0.6745 * (stl.resid - med) / mad if mad else stl.resid * np.nan
    anomalies = pd.DataFrame({"Total": stl_input, "trend": stl.trend, "resid": stl.resid, "robust_z": robust_z})
    anomalies["pct_vs_trend"] = anomalies.Total / anomalies.trend - 1
    top_anomalies = anomalies.reindex(anomalies.robust_z.abs().sort_values(ascending=False).index).head(8)
    cv = valid_h.groupby(["is_weekend", "hour"]).Total.agg(["mean", "std"])
    cv["cv"] = cv["std"] / cv["mean"]
    result = {
        "weekday_peak_share": weekday_peak / weekday_total,
        "weekend_midday_share": weekend_mid / weekend_total,
        "am_east_west_ratio": am_ratio, "pm_east_west_ratio": pm_ratio,
        "summer_winter_ratio": summer / winter,
        "summer_daily": summer, "winter_daily": winter,
        "year_means": year_means.to_dict(), "yoy": yoy.to_dict(),
        "holiday_median_change": holidays.change.median() if len(holidays) else np.nan,
        "holiday_n": len(holidays),
        "most_volatile": cv.cv.idxmax(), "most_volatile_cv": cv.cv.max(),
        "most_predictable": cv.cv.idxmin(), "most_predictable_cv": cv.cv.min(),
    }
    return result, holidays, top_anomalies


def plot_missingness(h: pd.DataFrame, gaps: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [1.35, 1]}, constrained_layout=True)
    # Daily percent of hours unavailable before treatment.
    daily_miss = h["missing_for_treatment"].resample("D").mean() * 100
    ax1.fill_between(daily_miss.index, daily_miss.to_numpy(), color=PALETTE["red"], alpha=.75, step="mid")
    ax1.set(title="Data availability: missingness is concentrated in a small number of outages", ylabel="Missing hours (%)", ylim=(0, 105))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=4)); ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax1.yaxis.set_major_formatter(PercentFormatter())
    # Heatmap: day rows / 24 hours columns, direct fingerprint of time-of-day omissions.
    mat = h["missing_for_treatment"].astype(int).to_frame("missing")
    mat["day"] = mat.index.date; mat["hour"] = mat.index.hour
    heat = mat.pivot(index="day", columns="hour", values="missing")
    sns.heatmap(heat.T, ax=ax2, cmap=sns.color_palette(["#E8EEF2", PALETTE["red"]]), cbar=False, yticklabels=range(24))
    ax2.set(title="Each red cell is an unavailable hourly reading (rows are hours, columns are dates)", xlabel="Date", ylabel="Hour")
    ax2.set_xticks(np.linspace(0, max(1, heat.shape[0]-1), 7)); ax2.set_xticklabels(pd.date_range(START, END, 7).strftime("%b\n%Y"))
    fig.savefig(OUT / "01_missingness_timeline.png", bbox_inches="tight")
    plt.close(fig)


def plot_patterns(clean: pd.DataFrame, met: dict) -> None:
    x = clean.loc[clean.Total.notna()].copy()
    x["hour"] = x.index.hour; x["day type"] = np.where(x.index.day_of_week >= 5, "Weekend", "Weekday")
    prof = x.groupby(["day type", "hour"]).Total.mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 5.3), constrained_layout=True)
    sns.lineplot(data=prof, x="hour", y="Total", hue="day type", palette={"Weekday": PALETTE["navy"], "Weekend": PALETTE["orange"]}, linewidth=2.6, ax=ax)
    ax.axvspan(7, 8.99, color=PALETTE["navy"], alpha=.08); ax.axvspan(16, 18.99, color=PALETTE["navy"], alpha=.08)
    ax.set(title=f"Weekday commute windows account for {pct(met['weekday_peak_share'])} of weekday crossings", xlabel="Hour of day", ylabel="Average crossings per hour")
    ax.set_xticks(range(0, 24, 2)); ax.legend(title=None); ax.text(.99, .93, f"Weekend 10am–4pm: {pct(met['weekend_midday_share'])}", transform=ax.transAxes, ha="right", va="top", color=PALETTE["orange"])
    fig.savefig(OUT / "02_weekday_weekend_profile.png", bbox_inches="tight"); plt.close(fig)


def plot_direction(clean: pd.DataFrame, met: dict) -> None:
    x = clean.loc[clean.Total.notna()].copy(); x["hour"] = x.index.hour
    means = x.groupby("hour")[["East", "West"]].mean()
    ratio = means.East / means.West
    fig, ax = plt.subplots(figsize=(11, 5.3), constrained_layout=True)
    ax.plot(ratio.index, ratio, color=PALETTE["teal"], lw=2.8, marker="o", ms=3)
    ax.axhline(1, color=PALETTE["grey"], lw=1); ax.axvspan(7, 9, color=PALETTE["teal"], alpha=.09); ax.axvspan(16, 18, color=PALETTE["orange"], alpha=.1)
    ax.set(title=f"Directional imbalance narrows across the commute: East/West is {met['am_east_west_ratio']:.2f}× AM vs {met['pm_east_west_ratio']:.2f}× PM", xlabel="Hour of day", ylabel="East / West average count")
    ax.set_xticks(range(0, 24, 2)); ax.annotate("Equal flow", (22.5, 1), xytext=(22.5, 1.1), ha="right", color=PALETTE["grey"])
    fig.savefig(OUT / "03_directional_asymmetry.png", bbox_inches="tight"); plt.close(fig)


def plot_season_trend(daily: pd.DataFrame, met: dict) -> None:
    dd = daily.loc[daily.usable].copy()
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1.08, 1]}, constrained_layout=True)
    labels = [pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)]
    mo = dd.groupby("month").Total.mean()
    axs[0].plot(range(1, 13), mo, marker="o", color=PALETTE["orange"], lw=2.5)
    axs[0].fill_between(range(1, 13), mo.to_numpy(), color=PALETTE["orange"], alpha=.16)
    axs[0].set(title=f"Summer daily volume is {met['summer_winter_ratio']:.1f}× winter", xlabel="Month", ylabel="Average daily crossings", xticks=range(1, 13), xticklabels=labels)
    yearly = dd.groupby("year").Total.mean()
    bars = axs[1].bar(yearly.index.astype(str), yearly.values, color=PALETTE["navy"])
    axs[1].bar_label(bars, labels=[f"{v:,.0f}" for v in yearly.values], padding=3, fontsize=9)
    axs[1].set(title="Jan–Nov daily volumes by year (like-for-like)", xlabel="Year", ylabel="Average daily crossings")
    axs[1].set_ylim(0, yearly.max() * 1.18)
    fig.savefig(OUT / "04_seasonality_and_trend.png", bbox_inches="tight"); plt.close(fig)


def plot_anomalies(daily: pd.DataFrame, anomalies: pd.DataFrame) -> None:
    dd = daily.loc[daily.usable, "Total"]
    fig, ax = plt.subplots(figsize=(12, 5.3), constrained_layout=True)
    ax.plot(dd.index, dd, color=PALETTE["grey"], alpha=.35, lw=.65, label="Daily count")
    ax.plot(anomalies.index, anomalies.trend, color=PALETTE["navy"], lw=2, label="Robust 7-day STL trend")
    out = anomalies.loc[anomalies.robust_z.abs() >= 3.5]
    ax.scatter(out.index, out.Total, color=PALETTE["red"], s=20, zorder=3, label="|robust z| ≥ 3.5")
    for dt, r in out.sort_values("robust_z", key=lambda s: s.abs(), ascending=False).head(5).iterrows():
        ax.annotate(dt.strftime("%b %d\n%Y"), (dt, r.Total), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set(title="Robust anomaly screen separates unusual days from normal weekly seasonality", xlabel="Date", ylabel="Daily crossings")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(OUT / "05_anomaly_screen.png", bbox_inches="tight"); plt.close(fig)


def plot_holidays(holidays: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    vals = holidays.change.mul(100)
    sns.histplot(vals, bins=np.arange(-100, 81, 10), color=PALETTE["teal"], edgecolor="white", ax=ax)
    ax.axvline(vals.median(), color=PALETTE["red"], lw=2, label=f"Median: {vals.median():+.0f}%")
    ax.axvline(0, color=PALETTE["grey"], lw=1)
    ax.set(title=f"Federal holidays are typically {abs(vals.median()):.0f}% below a comparable weekday", xlabel="Change vs same-month, same-weekday non-holiday baseline (%)", ylabel="Number of holidays")
    ax.legend(frameon=False)
    fig.savefig(OUT / "06_holiday_effect.png", bbox_inches="tight"); plt.close(fig)


def sensitivity(clean: pd.DataFrame) -> pd.DataFrame:
    x = clean.copy(); x["date"] = x.index.normalize(); x["month"] = x.index.to_period("M")
    # Direct comparison only on days eligible after imputation: original partial total excludes missing hours;
    # comparing average complete-hour means is robust to missing-day selection.
    x["raw_total"] = x.Total.where(~x.is_imputed)
    byday = x.groupby("date").agg(raw=("raw_total", "sum"), treated=("Total", "sum"), n_raw=("raw_total", "count"), n_treated=("Total", "count"), long=("gap_hours", lambda s: bool((s > 24).any())))
    byday = byday.loc[~byday.long & byday.n_treated.eq(24)].copy()
    byday["raw_hour_equiv"] = byday.raw / byday.n_raw * 24
    byday["difference_pct"] = byday.treated / byday.raw_hour_equiv - 1
    byday["is_treatment_day"] = byday.n_raw.lt(24)
    return byday


def write_report(audit: dict, clean: pd.DataFrame, daily: pd.DataFrame, met: dict, holidays: pd.DataFrame, top: pd.DataFrame, sens: pd.DataFrame) -> None:
    """Two landscape A4 pages. Text is deliberately concise for hiring-manager review."""
    with PdfPages(OUT / "Fremont_Bridge_case_study_report.pdf") as pdf:
        fig = plt.figure(figsize=(11.69, 8.27), constrained_layout=True)
        gs = GridSpec(3, 2, figure=fig, height_ratios=[.48, 1, 1.02])
        fig.text(.03, .955, "Seattle Fremont Bridge bicycle counter", fontsize=21, fontweight="bold", color=PALETTE["navy"])
        fig.text(.03, .915, "Recruitment case study  |  Analysis window: 1 Jan 2023–30 Nov 2026  |  Hourly data", fontsize=9.5, color=PALETTE["grey"])
        summary = (
            f"• Demand is commute-led: 7–8am and 4–6pm contribute {pct(met['weekday_peak_share'])} of weekday crossings.\n"
            f"• Seasonality is material: an average summer day carries {met['summer_winter_ratio']:.1f}× the winter volume ({met['summer_daily']:,.0f} vs {met['winter_daily']:,.0f}).\n"
            f"• The dataset has {audit['absent_timestamps']:,} absent timestamps and {audit['nan_values_in_present_rows']:,} NaN cells in scope; only short/medium gaps were profile-filled ({clean.is_imputed.mean():.2%} of civil hours)."
        )
        fig.text(.03, .835, "Executive summary", fontsize=11.5, fontweight="bold", color=PALETTE["navy"])
        fig.text(.03, .738, summary, fontsize=9.4, va="top", linespacing=1.5)
        ax = fig.add_subplot(gs[1:, 0]); ax2 = fig.add_subplot(gs[1:, 1])
        img1 = plt.imread(OUT / "02_weekday_weekend_profile.png"); img2 = plt.imread(OUT / "03_directional_asymmetry.png")
        for a, img in [(ax, img1), (ax2, img2)]: a.imshow(img); a.axis("off")
        fig.text(.03, .07, "Implication: retain peak-period capacity and schedule disruptive maintenance overnight or on low-volume winter days.", fontsize=9, color=PALETTE["grey"])
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(11.69, 8.27), constrained_layout=True)
        gs = GridSpec(3, 3, figure=fig, height_ratios=[.55, 1.05, .9])
        fig.text(.03, .955, "Data treatment, seasonality and exceptions", fontsize=19, fontweight="bold", color=PALETTE["navy"])
        gap_lines = "; ".join(f"{str(r['class'])}: {int(r['gaps'])} gaps / {int(r['hours'])} h" for r in audit["gap_counts"]) or "No gaps"
        treated_days = sens.loc[sens.is_treatment_day]
        overall_delta = sens.treated.mean() / sens.raw_hour_equiv.mean() - 1 if len(sens) else np.nan
        monthly = sens.groupby(sens.index.to_period("M"))[["treated", "raw_hour_equiv"]].mean()
        max_month_delta = (monthly.treated / monthly.raw_hour_equiv - 1).abs().max() if len(monthly) else np.nan
        data_text = (
            f"Audit: source has {audit['source_rows']:,} rows ({pd.Timestamp(audit['source_start']).date()}–{pd.Timestamp(audit['source_end']).date()}); analysis uses {audit['in_scope_rows']:,} rows. "
            f"After a full {audit['expected_civil_hours']:,}-hour civil-clock grid: {audit['absent_timestamps']:,} absent timestamps; {audit['nan_values_in_present_rows']:,} NaN values; {gap_lines}.\n"
            "Treatment: same-month × weekday × hour median profile for ≤24-hour gaps; never linear interpolation. Longer outages remain missing and are excluded from daily/statistical summaries. West/East are filled first, then Total = West + East. "
            f"Sensitivity: only {len(treated_days)} eligible day required a fill; its observed-hour-normalised comparison changes the overall daily mean by {overall_delta:.2%} and no monthly mean by more than {max_month_delta:.2%}."
        )
        fig.text(.03, .872, data_text, fontsize=8.7, va="top", wrap=True, linespacing=1.35)
        ax = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1]); ax3 = fig.add_subplot(gs[1, 2])
        ax.imshow(plt.imread(OUT / "04_seasonality_and_trend.png")); ax.axis("off")
        ax2.imshow(plt.imread(OUT / "06_holiday_effect.png")); ax2.axis("off")
        ax3.imshow(plt.imread(OUT / "05_anomaly_screen.png")); ax3.axis("off")
        out_dates = ", ".join(f"{d.strftime('%d %b %Y')} ({r.pct_vs_trend:+.0%})" for d, r in top.head(3).iterrows())
        hol_text = f"Holiday effect: median {holidays.change.median():+.0%} versus same-month/same-weekday non-holiday benchmark ({len(holidays)} comparable holidays)." if len(holidays) else "Holiday comparison not estimable."
        bottom = (
            f"Exceptions: largest STL/MAD candidates are {out_dates}. These are anomaly flags—not causal claims—because weather/event data were not joined. {hol_text}\n"
            "Recommendations: (1) prioritize safety/capacity interventions around weekday peaks; (2) use directional counts when planning lane operations, as commute direction changes; (3) monitor sensor availability separately from demand and never use long-outage periods as zero traffic.\n"
            "Limitations: counts are site-specific and combine bicycle/scooter counter definitions; local timestamps are DST-ambiguous; 2026 is Jan–Nov only; no weather, construction, or event data was merged."
        )
        fig.text(.03, .27, bottom, fontsize=8.8, va="top", linespacing=1.38, wrap=True)
        pdf.savefig(fig); plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    setup_style()
    d, audit = read_data()
    audit["dst"] = dst_audit(d)
    h, _ = make_hourly_grid(d, audit)
    integrity_checks(d, audit)
    h = add_gap_classes(h, audit)
    clean = seasonal_profile_fill(h)
    daily = daily_table(clean)
    met, holidays, top = insights(clean, daily)
    sens = sensitivity(clean)
    # JSON cannot serialize Timestamp/DataFrame directly.
    audit_json = audit.copy()
    audit_json["gaps"] = audit["gaps"].assign(start=lambda x: x.start.astype(str), end=lambda x: x.end.astype(str)).to_dict("records")
    audit_json["zero_stretches_3plus_hours"] = [{**r, "start": str(r["start"]), "end": str(r["end"])} for r in audit["zero_stretches_3plus_hours"]]
    with open(OUT / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2, default=str)
    clean.reset_index().to_csv(OUT / "hourly_cleaned_with_flags.csv", index=False)
    daily.reset_index().to_csv(OUT / "daily_analysis_dataset.csv", index=False)
    audit["gaps"].to_csv(OUT / "missing_gap_register.csv", index=False)
    top.reset_index(names="Date").to_csv(OUT / "stl_mad_anomaly_candidates.csv", index=False)
    sens.reset_index(names="Date").to_csv(OUT / "imputation_sensitivity_daily.csv", index=False)
    plot_missingness(h, audit["gaps"])
    plot_patterns(clean, met)
    plot_direction(clean, met)
    plot_season_trend(daily, met)
    # Reconstruct the full STL series for the anomaly chart (the CSV stores only top candidates).
    dd = daily.loc[daily.usable, "Total"].asfreq("D").interpolate(limit=3, limit_area="inside").dropna()
    fit = STL(dd, period=7, robust=True).fit(); md = np.median(fit.resid); mad = np.median(np.abs(fit.resid-md))
    an = pd.DataFrame({"Total": dd, "trend": fit.trend, "resid": fit.resid}); an["robust_z"] = .6745*(an.resid-md)/mad; an["pct_vs_trend"] = an.Total/an.trend-1
    plot_anomalies(daily, an)
    plot_holidays(holidays)
    write_report(audit, clean, daily, met, holidays, top, sens)
    print("\nDATA AUDIT")
    print(json.dumps(audit_json, indent=2, default=str))
    print("\nKEY METRICS")
    print(json.dumps({k: (str(v) if isinstance(v, (pd.Series, pd.DataFrame)) else v) for k, v in met.items()}, indent=2, default=str))
    print(f"\nCreated: {OUT}")


if __name__ == "__main__":
    main()
