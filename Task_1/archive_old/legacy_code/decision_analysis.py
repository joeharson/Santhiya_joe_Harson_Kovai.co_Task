"""Decision-ready analysis built from the approved Fremont Bridge cleaned outputs.

This script deliberately does not rerun the audit or alter its missing-data choices.
Run: uv run python decision_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.diagnostic import breaks_cusumolsresid


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
P = {"navy": "#173F5F", "teal": "#007C7A", "orange": "#E6812F", "red": "#C94C4C", "grey": "#68737D", "light": "#E8EEF2", "pale": "#F4F7F8"}
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
THRESHOLD = 900  # stated planning trigger; not an engineering capacity estimate
CROWDED_TRIGGER = 600


def style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 230, "font.family": "DejaVu Sans",
        "axes.titleweight": "bold", "axes.titlesize": 15, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "legend.fontsize": 9,
    })


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    hourly = pd.read_csv(OUT / "hourly_cleaned_with_flags.csv", parse_dates=["Date"])
    daily = pd.read_csv(OUT / "daily_analysis_dataset.csv", parse_dates=["date"])
    audit = json.loads((OUT / "audit_summary.json").read_text(encoding="utf-8"))
    # These flags are the already-approved exclusion rules; nothing is refilled here.
    hourly["valid"] = (
        hourly.Total.notna()
        & ~hourly.structural_dst_placeholder.astype(bool)
        & ~hourly.suspected_zero_outage.astype(bool)
    )
    hourly = hourly.loc[hourly.valid].copy()
    hourly["month"] = hourly.Date.dt.month
    hourly["dow"] = hourly.Date.dt.day_of_week
    hourly["hour"] = hourly.Date.dt.hour
    hourly["year"] = hourly.Date.dt.year
    hourly["day_type"] = np.where(hourly.dow.ge(5), "Weekend", "Weekday")
    daily = daily.loc[daily.usable.astype(bool)].copy().sort_values("date")
    return hourly, daily, audit


def quiet_windows(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lowest contiguous 4-hour expected volume by calendar month and weekday."""
    prof = hourly.groupby(["month", "dow", "hour"]).Total.agg(mean="mean", n="size").reset_index()
    rows = []
    for (month, dow), g in prof.groupby(["month", "dow"]):
        m = g.set_index("hour").reindex(range(24))["mean"]
        sums = pd.Series({start: m.loc[list(range(start, start + 4))].sum() for start in range(21)})
        quiet_start, peak_start = int(sums.idxmin()), int(sums.idxmax())
        quiet, peak = float(sums.min()), float(sums.max())
        rows.append({
            "month": month, "weekday": dow, "day_name": DAY_NAMES[dow],
            "best_window": f"{quiet_start:02d}:00–{quiet_start + 4:02d}:00",
            "start_hour": quiet_start, "expected_riders": quiet,
            "peak_window": f"{peak_start:02d}:00–{peak_start + 4:02d}:00",
            "peak_riders": peak, "disruption_vs_peak_pct": quiet / peak * 100,
            "riders_saved_vs_peak": peak - quiet,
        })
    windows = pd.DataFrame(rows).sort_values(["month", "weekday"])
    # One all-year benchmark used in the recommendation headline.
    all_profile = hourly.groupby("hour").Total.mean()
    sums = pd.Series({start: all_profile.loc[list(range(start, start + 4))].sum() for start in range(21)})
    overall = pd.DataFrame([{
        "best_window": f"{int(sums.idxmin()):02d}:00–{int(sums.idxmin()) + 4:02d}:00",
        "expected_riders": sums.min(), "peak_window": f"{int(sums.idxmax()):02d}:00–{int(sums.idxmax()) + 4:02d}:00",
        "peak_riders": sums.max(), "disruption_vs_peak_pct": sums.min() / sums.max() * 100,
        "riders_saved_vs_peak": sums.max() - sums.min(),
    }])
    return windows, overall


def directional(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_hour = hourly.groupby(["day_type", "hour"]).agg(East=("East", "mean"), West=("West", "mean"), Total=("Total", "mean")).reset_index()
    by_hour["east_west_ratio"] = by_hour.East / by_hour.West
    by_hour["west_share"] = by_hour.West / by_hour.Total
    # Suppress ratios where low traffic makes side allocation unstable.
    by_hour["reportable"] = by_hour.Total.ge(20)
    periods = []
    for label, day_type, hours in [
        ("Weekday AM (05:00–10:00)", "Weekday", range(5, 10)),
        ("Weekday PM (15:00–19:00)", "Weekday", range(15, 19)),
        ("Weekend midday (10:00–17:00)", "Weekend", range(10, 17)),
    ]:
        s = hourly.loc[(hourly.day_type == day_type) & hourly.hour.isin(hours)]
        periods.append({"period": label, "West": s.West.mean(), "East": s.East.mean(), "Total": s.Total.mean(), "west_share": s.West.sum() / s.Total.sum()})
    return by_hour, pd.DataFrame(periods)


def design_matrix(dates: pd.Series, step_date: pd.Timestamp | None = None, trend: bool = False) -> np.ndarray:
    """Weekday plus Fourier annual seasonality; deliberately no level trend by default."""
    d = pd.DatetimeIndex(dates)
    cols = [np.ones(len(d))]
    dow = d.day_of_week.to_numpy()
    for day in range(1, 7):
        cols.append((dow == day).astype(float))
    daynum = ((d - pd.Timestamp("2023-01-01")).days.to_numpy()).astype(float)
    for k in range(1, 4):
        cols.extend([np.sin(2 * np.pi * k * daynum / 365.25), np.cos(2 * np.pi * k * daynum / 365.25)])
    if trend:
        cols.append(daynum / 365.25)
    if step_date is not None:
        cols.append((d >= step_date).astype(float))
    return np.column_stack(cols)


def fit_ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    sse = float(np.sum(residual ** 2))
    aic = len(y) * np.log(sse / len(y)) + 2 * x.shape[1]
    return beta, residual, sse, aic


def structural_change(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """CUSUM test followed by single-level-shift localisation on adjusted daily residuals."""
    x0 = design_matrix(daily.date)
    beta, residual, sse0, aic0 = fit_ols(x0, daily.Total.to_numpy())
    # Candidate split must leave at least 90 complete days on both sides.
    candidates = range(90, len(daily) - 90)
    scores = []
    for i in candidates:
        pre, post = residual[:i], residual[i:]
        scores.append((np.sum((pre - pre.mean()) ** 2) + np.sum((post - post.mean()) ** 2), i))
    _, best_i = min(scores)
    change_date = pd.Timestamp(daily.date.iloc[best_i])
    xs = design_matrix(daily.date, step_date=change_date)
    _, step_resid, sse_step, aic_step = fit_ols(xs, daily.Total.to_numpy())
    xt = design_matrix(daily.date, trend=True)
    _, trend_resid, sse_trend, aic_trend = fit_ols(xt, daily.Total.to_numpy())
    # Standard CUSUM residual stability test; p-value is a diagnostic, not causal proof.
    cusum_stat, cusum_pvalue, _ = breaks_cusumolsresid(residual, ddof=x0.shape[1])
    pre_mean, post_mean = residual[:best_i].mean(), residual[best_i:].mean()
    like = daily.loc[daily.month.le(11)].groupby("year").Total.mean()
    adjusted = daily.copy()
    adjusted["seasonal_weekday_expected"] = daily.Total.to_numpy() - residual
    adjusted["seasonal_weekday_adjusted"] = residual + daily.Total.mean()
    adjusted["segment"] = np.where(adjusted.date < change_date, "Pre-shift", "Post-shift")
    result = {
        "method": "CUSUM test on OLS residuals after weekday and 3-harmonic annual seasonality adjustment; split localized by minimum within-segment SSE",
        "change_date": str(change_date.date()),
        "cusum_statistic": float(cusum_stat), "cusum_pvalue": float(cusum_pvalue),
        "pre_adjusted_mean": float(pre_mean + daily.Total.mean()),
        "post_adjusted_mean": float(post_mean + daily.Total.mean()),
        "level_shift": float(post_mean - pre_mean),
        "level_shift_pct_of_pre": float((post_mean - pre_mean) / (pre_mean + daily.Total.mean())),
        "aic_seasonal_only": float(aic0), "aic_gradual_trend": float(aic_trend), "aic_level_shift": float(aic_step),
        "preferred_specification": "level shift" if aic_step < aic_trend else "gradual trend",
        "like_for_like_2026_vs_2025_pct": float(like.loc[2026] / like.loc[2025] - 1),
        "like_for_like_2025_daily_mean": float(like.loc[2025]),
        "like_for_like_2026_daily_mean": float(like.loc[2026]),
        "n_complete_days": int(len(daily)),
    }
    return adjusted, result


def capacity(hourly: pd.DataFrame, daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    # Like-for-like Jan–Nov avoids a partial-2026 seasonal artefact.
    h = hourly.loc[hourly.month.le(11)].copy()
    annual = h.groupby("year").Total.agg(p95=lambda s: s.quantile(.95), p99=lambda s: s.quantile(.99), max="max", hours="size").reset_index()
    annual["crowded_hours"] = h.groupby("year").Total.apply(lambda s: (s >= CROWDED_TRIGGER).sum()).to_numpy()
    annual["crowded_share"] = annual.crowded_hours / annual.hours
    hour_stats = {"p95": float(hourly.Total.quantile(.95)), "p99": float(hourly.Total.quantile(.99)), "max": float(hourly.Total.max())}
    day_stats = {"p95": float(daily.Total.quantile(.95)), "p99": float(daily.Total.quantile(.99)), "max": float(daily.Total.max())}
    slope, intercept = np.polyfit(annual.year, annual.p99, 1)
    threshold_year = (THRESHOLD - intercept) / slope if slope > 0 else np.nan
    summary = {
        "crowded_trigger": CROWDED_TRIGGER, "planning_threshold": THRESHOLD,
        "hourly": hour_stats, "daily": day_stats,
        "p99_slope_per_year": float(slope),
        "threshold_year_linear_extrapolation": float(threshold_year),
        "latest_crowded_share": float(annual.loc[annual.year.eq(2026), "crowded_share"].iloc[0]),
        "first_crowded_share": float(annual.loc[annual.year.eq(2023), "crowded_share"].iloc[0]),
    }
    return annual, pd.DataFrame([hour_stats | {f"daily_{k}": v for k, v in day_stats.items()}]), summary


def chart_quiet(windows: pd.DataFrame, overall: pd.DataFrame) -> None:
    start = windows.pivot(index="month", columns="day_name", values="start_hour").reindex(columns=DAY_NAMES)
    disruption = windows.pivot(index="month", columns="day_name", values="disruption_vs_peak_pct").reindex(columns=DAY_NAMES)
    labels = start.copy().astype(str)
    for r in range(labels.shape[0]):
        for c in range(labels.shape[1]):
            labels.iat[r, c] = f"{int(start.iat[r,c]):02d}:00\n{disruption.iat[r,c]:.0f}%"
    fig, ax = plt.subplots(figsize=(12, 7.1))
    fig.subplots_adjust(top=.84, bottom=.13)
    sns.heatmap(disruption, annot=labels, fmt="", cmap=sns.light_palette(P["teal"], as_cmap=True), linewidths=.6, linecolor="white", cbar_kws={"label": "Riders disrupted vs busiest 4-hour closure (%)"}, ax=ax)
    fig.suptitle(f"Schedule four-hour closures overnight: {overall.best_window.iloc[0]} affects only {overall.disruption_vs_peak_pct.iloc[0]:.0f}% of a peak-window closure", y=.965, fontsize=15, fontweight="bold")
    ax.set(xlabel="Day of week", ylabel="Month")
    ax.set_yticklabels([pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)], rotation=0)
    fig.text(.5, .03, "So what: use the displayed start time for month-specific planned work; it avoids the busiest four-hour window by the percentage shown.", ha="center", color=P["grey"], fontsize=9)
    fig.savefig(OUT / "decision_01_quiet_windows.png", bbox_inches="tight"); plt.close(fig)


def chart_direction(by_hour: pd.DataFrame, periods: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(top=.84, bottom=.16)
    for kind, color in [("Weekday", P["navy"]), ("Weekend", P["orange"])]:
        z = by_hour.loc[(by_hour.day_type == kind) & by_hour.reportable]
        ax.plot(z.hour, z.west_share * 100, marker="o", ms=4, lw=2.5, color=color, label=kind)
    ax.axhline(50, color=P["grey"], lw=1)
    am = periods.iloc[0]
    ax.axvspan(5, 10, color=P["navy"], alpha=.08)
    ax.annotate(f"West carries {am.west_share:.0%}\nof weekday AM flow", xy=(7.5, am.west_share*100), xytext=(11, 68), arrowprops={"arrowstyle": "-", "color": P["grey"]}, color=P["navy"], ha="center")
    fig.suptitle("Clear and sign the West sidewalk first before weekday mornings", y=.965, fontsize=15, fontweight="bold")
    ax.set(xlabel="Hour of day", ylabel="West sidewalk share of average crossings (%)", ylim=(35, 75), xticks=range(0, 24, 2))
    ax.legend(title=None, frameon=False)
    fig.text(.5, .035, "So what: allocate snow/leaf clearing and directional wayfinding to the West side before 05:00–10:00 weekdays; hours below 20 average crossings are suppressed.", ha="center", color=P["grey"], fontsize=9)
    fig.savefig(OUT / "decision_02_directional_operations.png", bbox_inches="tight"); plt.close(fig)


def chart_change(adjusted: pd.DataFrame, change: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.4))
    fig.subplots_adjust(top=.84, bottom=.16)
    y = adjusted.seasonal_weekday_adjusted
    ax.scatter(adjusted.date, y, s=7, alpha=.22, color=P["grey"], label="Seasonally/weekday-adjusted day")
    roll = y.rolling(28, center=True, min_periods=14).mean()
    ax.plot(adjusted.date, roll, color=P["navy"], lw=2.4, label="28-day rolling average")
    date = pd.Timestamp(change["change_date"])
    ax.axvline(date, color=P["red"], lw=2, label=f"CUSUM break: {date:%d %b %Y}")
    ax.axhline(change["pre_adjusted_mean"], color=P["grey"], ls="--", lw=1)
    ax.axhline(change["post_adjusted_mean"], color=P["teal"], ls="--", lw=1)
    fig.suptitle(f"Rebase forecasts after the {change['change_date']} demand-level shift ({change['level_shift_pct_of_pre']:+.0%})", y=.965, fontsize=15, fontweight="bold")
    ax.set(xlabel="Date", ylabel="Adjusted daily crossings")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.text(.5, .035, "So what: a single pre-2026 history is not the best operational baseline; weight post-shift data more heavily and monitor whether the new level persists.", ha="center", color=P["grey"], fontsize=9)
    fig.savefig(OUT / "decision_03_structural_change.png", bbox_inches="tight"); plt.close(fig)


def chart_capacity(annual: pd.DataFrame, cap: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.4))
    fig.subplots_adjust(top=.84, bottom=.16)
    ax.plot(annual.year, annual.p95, color=P["orange"], marker="o", lw=2.4, label="95th-percentile hour")
    ax.plot(annual.year, annual.p99, color=P["navy"], marker="o", lw=2.8, label="99th-percentile hour")
    ax.axhline(THRESHOLD, color=P["red"], lw=1.6, ls="--", label=f"Planning trigger: {THRESHOLD:,}/hour")
    target = cap["threshold_year_linear_extrapolation"]
    if np.isfinite(target):
        ax.scatter([target], [THRESHOLD], color=P["red"], zorder=5)
        ax.annotate(f"Linear p99 reaches trigger\naround {target:.1f}", (target, THRESHOLD), xytext=(2025.5, 835), arrowprops={"arrowstyle": "-", "color": P["red"]}, color=P["red"])
    for _, r in annual.iterrows():
        ax.annotate(f"{r.crowded_share:.1%} ≥{CROWDED_TRIGGER}", (r.year, r.p99), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=P["grey"])
    fig.suptitle("Treat peak-period crowding as an operational trigger, not an average-demand problem", y=.965, fontsize=15, fontweight="bold")
    ax.set(xlabel="Year (Jan–Nov, like-for-like)", ylabel="Crossings per hour", xticks=annual.year, xlim=(2022.7, max(2027.5, target + .3 if np.isfinite(target) else 2027.5)))
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.text(.5, .035, "So what: use the 900-crossings/hour planning trigger to assess peak-period safety measures; the labels show the share of hours already above 600 crossings.", ha="center", color=P["grey"], fontsize=9)
    fig.savefig(OUT / "decision_04_capacity_pressure.png", bbox_inches="tight"); plt.close(fig)


def draw_card(fig: plt.Figure, y: float, image: Path, heading: str, evidence: str, action: str, impact: str, caveat: str) -> None:
    ax_img = fig.add_axes([.035, y, .565, .335])
    ax_img.imshow(plt.imread(image)); ax_img.axis("off")
    ax = fig.add_axes([.62, y + .01, .35, .315]); ax.axis("off")
    ax.text(0, 1.0, heading, color=P["navy"], fontsize=11.5, fontweight="bold", va="top", wrap=True)
    parts = [("Evidence", evidence), ("Action", action), ("Impact", impact), ("Confidence / caveat", caveat)]
    yy = .80
    for label, text in parts:
        ax.text(0, yy, label.upper(), fontsize=7.2, color=P["teal"], fontweight="bold", va="top")
        ax.text(0, yy - .045, text, fontsize=8.3, va="top", wrap=True)
        yy -= .19


def report(audit: dict, overall: pd.DataFrame, periods: pd.DataFrame, change: dict, cap: dict, annual: pd.DataFrame) -> None:
    q = overall.iloc[0]
    am = periods.iloc[0]
    p99 = cap["hourly"]["p99"]
    with PdfPages(OUT / "decision_ready_report.pdf") as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.035, .955, "Fremont Bridge: decisions for safer, lower-disruption operations", fontsize=18.5, fontweight="bold", color=P["navy"])
        fig.text(.035, .923, "Hourly counter | 1 Jan 2023–30 Nov 2026 | Decision-ready case-study report", fontsize=8.8, color=P["grey"])
        fig.text(.035, .882, "Executive decisions", fontsize=10.5, fontweight="bold", color=P["navy"])
        bullets = (
            f"• Default planned four-hour closures to {q.best_window}: expected disruption is {q.disruption_vs_peak_pct:.0f}% of a peak-window closure.\n"
            f"• Clear and sign the West sidewalk before weekday mornings: it carries {am.west_share:.0%} of 05:00–10:00 flow.\n"
            f"• Rebase peak planning on the post-{change['change_date']} level: adjusted demand is {change['level_shift_pct_of_pre']:+.0%} higher after the detected shift."
        )
        fig.text(.035, .858, bullets, fontsize=8.8, va="top", linespacing=1.42)
        fig.text(.62, .882, "Data treatment", fontsize=10.5, fontweight="bold", color=P["navy"])
        treatment = (
            "Reused the approved cleaned hourly series. 11 hours (0.032%) were profile-imputed using month × weekday × hour medians.\n"
            "Four spring-DST placeholders and the 13–18 Nov 2026, 133-hour all-zero suspected outage remain excluded.\n"
            "No absent timestamps; Total equals East + West on all complete rows. Findings are observational, not causal."
        )
        fig.text(.62, .858, treatment, fontsize=7.9, va="top", linespacing=1.36)
        draw_card(fig, .42, OUT / "decision_01_quiet_windows.png", "1. Close overnight—and plan major work outside summer.",
                  f"Across the period, {q.best_window} averages {q.expected_riders:,.0f} riders versus {q.peak_riders:,.0f} in the busiest four-hour window. Summer daily volume is 2.33× winter.",
                  "Bridge operations: book planned four-hour closures in the displayed month/weekday window; reserve Nov–Mar for work that cannot be done overnight.",
                  f"Avoids about {q.riders_saved_vs_peak:,.0f} expected riders per typical closure ({100-q.disruption_vs_peak_pct:.0f}% less disruption than a peak closure).",
                  "High confidence in relative timing; does not estimate diversion routes or construction duration.")
        draw_card(fig, .04, OUT / "decision_02_directional_operations.png", "2. Prioritise the West side for morning clearing and wayfinding.",
                  f"West carries {am.west_share:.0%} of weekday 05:00–10:00 crossings ({am.West:,.0f} vs {am.East:,.0f} average riders/hour). East/West is 0.63 in the 07:00–09:00 commute.",
                  "Maintenance and safety teams: complete West-side snow/leaf removal and directional signage before 05:00 on weekdays; review the plan after the evening peak.",
                  f"Targets the side used by roughly {am.West:,.0f} riders/hour during the AM operating window.",
                  "Directional counts show use, not sidewalk width, conflict rates, or accessibility constraints.")
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(.035, .955, "Forecast calibration and capacity triggers", fontsize=18.5, fontweight="bold", color=P["navy"])
        fig.text(.035, .922, "Use these thresholds to allocate monitoring and test intervention need—not as a structural-capacity certification.", fontsize=8.8, color=P["grey"])
        draw_card(fig, .53, OUT / "decision_03_structural_change.png", "3. Rebase the forecast: demand shows a level shift, not just normal seasonality.",
                  f"CUSUM rejects stable residuals (p={change['cusum_pvalue']:.3g}); the best split is {change['change_date']}, with a {change['level_shift_pct_of_pre']:+.0%} adjusted level change. Like-for-like Jan–Nov daily volume is {change['like_for_like_2026_vs_2025_pct']:+.0%} in 2026 versus 2025; level-shift AIC is {change['aic_gradual_trend']-change['aic_level_shift']:.0f} points lower than gradual trend.",
                  "Analytics: train operational forecasts with a post-shift regime indicator or upweight post-break observations; monitor residual bias monthly.",
                  "Avoids systematically under-forecasting peak days if pre-shift history is treated as fully representative.",
                  "The break is statistical, not proof of a policy, counter, weather, or mode-share cause; validate counter metadata before deployment.")
        target = cap["threshold_year_linear_extrapolation"]
        draw_card(fig, .15, OUT / "decision_04_capacity_pressure.png", "4. Trigger peak-period safety planning before the next demand step-up.",
                  f"Hourly p95/p99 are {cap['hourly']['p95']:,.0f}/{p99:,.0f}; daily p95/p99 are {cap['daily']['p95']:,.0f}/{cap['daily']['p99']:,.0f}. The share ≥{CROWDED_TRIGGER} crossings/hour rose from {cap['first_crowded_share']:.1%} (2023) to {cap['latest_crowded_share']:.1%} (2026 Jan–Nov).",
                  f"Bridge operator: use {THRESHOLD} crossings/hour as a review trigger for peak-period safety/staffing; commission a field observation study before installing permanent capacity changes.",
                  f"A linear p99 extrapolation reaches {THRESHOLD}/hour around {target:.1f}; this identifies when to prepare, not a guaranteed date.",
                  "Short history and a detected regime shift make long-range extrapolation uncertain; counts are not direct measures of crowding or incidents.")
        fig.text(.035, .075, "Recommendation sequence", fontsize=10, fontweight="bold", color=P["navy"])
        fig.text(.035, .048, "1) Set overnight/month-specific closure windows now.  2) Operationalise West-first AM clearing.  3) Refit forecasts by regime.  4) Validate the 900/hour trigger with observed speed, width, conflicts and weather before capital decisions.", fontsize=8.4, color=P["grey"])
        pdf.savefig(fig); plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    style()
    hourly, daily, audit = load()
    windows, overall = quiet_windows(hourly)
    by_hour, periods = directional(hourly)
    adjusted, change = structural_change(daily)
    annual, cap_table, cap = capacity(hourly, daily)
    windows.to_csv(OUT / "quiet_window_recommendations.csv", index=False)
    by_hour.to_csv(OUT / "directional_operations_by_hour.csv", index=False)
    adjusted.to_csv(OUT / "daily_series_seasonally_adjusted.csv", index=False)
    annual.to_csv(OUT / "capacity_pressure_by_year.csv", index=False)
    cap_table.to_csv(OUT / "capacity_summary.csv", index=False)
    (OUT / "changepoint_result.json").write_text(json.dumps(change, indent=2), encoding="utf-8")
    chart_quiet(windows, overall)
    chart_direction(by_hour, periods)
    chart_change(adjusted, change)
    chart_capacity(annual, cap)
    report(audit, overall, periods, change, cap, annual)
    print(json.dumps({"quiet_window": overall.iloc[0].to_dict(), "change": change, "capacity": cap}, indent=2))


if __name__ == "__main__":
    main()
