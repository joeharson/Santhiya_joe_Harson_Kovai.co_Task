# Seattle Fremont Bridge Bicycle Counter

This project analyses Fremont Bridge bicycle crossings and forecasts daily **Total** crossings for **1–7 December 2026**.

## Selected forecast model

The final operational model is the **holiday-safe four-week same-weekday mean** (`same_weekday_4w`).

For each target date, it:

1. Finds the latest valid dates with the same weekday.
2. Excludes the calendar holiday windows and the November 2026 sensor outage.
3. Uses the latest four eligible observations (at least three are required; it searches back up to eight weeks).
4. Averages those observations to produce the daily forecast.

This is intentionally a simple, interpretable seasonal model—not a fitted machine-learning model. It was selected using a frozen rolling-origin validation protocol because it was the simplest model within one standard error of the best score on the SELECT block.

## Validation result

The selected model achieved a FINAL TEST MAE of **515.3 crossings/day**, compared with **638.7 crossings/day** for the required same-weekday-last-week (`t-7`) baseline. Its FINAL TEST MASE was **0.807**, meaning its MAE was about 19% lower than t-7 on the same forecast dates.

The candidate comparison also included seasonal naïve t-7, ETS, calendar regression, regularised HistGradientBoosting, and two HGB ensembles. They were retained as comparators; no model was chosen using the FINAL TEST scores.

## Important treatment decisions

- Task 2 reuses the audited Task 1 processed Total series; it does not re-clean raw data.
- DST placeholder rows and the 13–18 November 2026 sensor outage are excluded.
- Holiday windows are excluded from fair four-week history: Wednesday before Thanksgiving through the following Monday, and 24 December through 2 January.
- The required t-7 baseline is intentionally left uncorrected, so it shows the Thanksgiving effect for 3–4 December.
- Future actual values are unknown. Backtests are evidence of expected performance, not a guarantee.

## Run everything

```powershell
uv run --project Task_2/code python Task_2/code/run_task2.py
```

The command rebuilds the model comparison, forecast, intervals, level-step sensitivity analysis, hourly operational allocation, facts registry, reports, PDF renders, and automated checks.

## Main outputs

- `Task_2/outputs/forecast_daily.csv` — final seven-day forecast and 80%/95% intervals.
- `Task_2/outputs/common_fold_model_scores.csv` — comparable rolling-validation scores.
- `Task_2/outputs/four_week_mean_dates.csv` — exact historical dates used by the selected model.
- `Task_2/reports/COMPLETE_REPORT_TASK2.pdf` — full technical report.
- `Task_2/reports/TWO_PAGE_TECHNICAL_REPORT.pdf` — concise recruitment-case submission.
- `Task_2/reports/PREPARATION_GUIDE.pdf` — interview preparation material.

The detailed method, caveats, and all source tables are documented in `Task_2/reports/COMPLETE_REPORT_TASK2.md`.
