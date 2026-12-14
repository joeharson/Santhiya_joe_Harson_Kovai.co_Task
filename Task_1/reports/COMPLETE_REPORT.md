# COMPLETE REPORT — Seattle Fremont Bridge bicycle counter

## Table of contents
1. Purpose and original brief  
2. Executive findings  
3. Data description  
4. Data audit  
5. Missing-value treatment  
6. Analyses A–H  
7. Insight ranking  
8. Methods and tools log  
9. Limitations  
10. Hand-off to Task 2  
11. Interview questions  
12. Appendix and glossary

## 1. Purpose and original brief
Original Task 1: *“Prepare a 1 to 2 page report highlighting a few data insights; explain how you treated missing values, and why.”* This complete report is the evidence pack from which `TWO_PAGE_REPORT.pdf` is selected. Every numeric claim is linked to a CSV/JSON output and named script function in `facts.json`.

## 2. Executive findings — ranked decisions
1. **Schedule planned four-hour closures overnight.** The all-period lowest average window starts 00:00; the detailed month × weekday recommendation table quantifies local disruption versus a local peak closure. **INCLUDE.**
2. **Prioritise West-side weekday AM clearing and wayfinding.** West has 61.6% of 05:00–10:00 weekday crossings. **INCLUDE.**
3. **Rebase forecasts after 2026-01-09.** CUSUM p=1.7e-51; adjusted level shift=32.8%. **INCLUDE.**
4. **Use a 900 crossings/hour peak-demand planning screen.** Jan–Nov p99 trend reaches it around 2030.7 under a simple linear extrapolation. **INCLUDE, with caveat.**
5. **Move flexible major work out of summer.** Average summer daily demand is 2.33× winter. **OPTIONAL.**

## 3. Data description
The source CSV is `Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter_20261214.csv`. Original columns were `Date`, `Fremont Bridge Sidewalks, south of N 34th St Total`, `... Cyclist West Sidewalk`, and `... Cyclist East Sidewalk`; analysis names are `Date`, `Total`, `West`, `East`. Source has 124,139 rows from 2012-10-02 13:00:00 to 2026-11-30 23:00:00. Filtering to 2023-01-01 through 2026-11-30 23:00 gives 34,320 rows and 34,320 expected civil hours. See `logs/audit_summary.json`.

## 4. Data audit results
| Check | Result | Evidence |
|---|---:|---|
| Duplicate timestamps | 0 | audit_summary.json |
| Absent timestamps | 0 | audit_summary.json |
| Rows with any NaN | 15 | audit_summary.json |
| NaN numeric cells | 45 | audit_summary.json |
| Negative values | 0 | audit_summary.json |
| Total ≠ West + East | 0 complete rows | audit_summary.json |
| Maximum hour | 951 crossings | hourly_cleaned_with_flags.csv |

The source uses a civil timestamp convention: all four spring-forward 02:00 records are placeholders; each fall-back 01:00 appears once. Therefore it must not be treated as a tz-aware physical-hour series without metadata.

## 5. Missing-value treatment
Three mechanisms were retained separately. (1) **Four DST placeholders**: spring-forward 02:00 has no physical local hour, therefore retained as missing and excluded. (2) **One genuine 11-hour gap**: 2023-04-18 00:00–10:00 was filled at component level using the median for same month × weekday × hour, then `Total = West + East`. This preserves recurring traffic shape and uses medians to limit extreme-day leverage. (3) **133-hour all-zero run**: 2026-11-13 to 2026-11-18 12:00 was classified as suspected sensor outage, retained flagged, never filled and excluded from statistics.

Only 11 of 34,320 civil hours (0.032%) were imputed. Linear interpolation was rejected because it would flatten commute peaks; forward fill would carry stale demand; global means would erase seasonality; deleting the 11 hours discards recoverable information; imputing the long outage manufactures demand. The flag is `is_imputed`. Sensitivity results are in `tables/imputation_sensitivity_daily.csv`: overall daily-mean change 0.003% and maximum monthly-mean change 0.224%.

Gap register:

| start               | end                 |   hours | class   |
|:--------------------|:--------------------|--------:|:--------|
| 2023-04-18 00:00:00 | 2023-04-18 10:00:00 |      11 | medium  |
| 2026-11-13 00:00:00 | 2026-11-18 12:00:00 |     133 | long    |

## 6A. Quiet-window finder
**Method.** For each calendar month × weekday, mean count by hour was summed over all non-wrapping four-hour windows, excluding unavailable hours; minimum and maximum windows were compared. Table: `tables/quiet_window_recommendations.csv`; chart: `charts/02_quiet_windows.png`.

**Insight Card — Schedule planned four-hour closures overnight.** Evidence: each month/weekday cell has a local low window and its disruption percentage. Action: operations schedules work in its listed window. Impact: lower expected disruption relative to its local peak; table gives riders saved. Confidence: high for relative timing; data cannot estimate detours, construction duration, or rider welfare. Scores: impact 5, novelty 4, confidence 5, chart clarity 5 — **INCLUDE**.

|   month |   weekday | day   | best_window   |   start_hour |   expected_riders | peak_window   |   peak_riders |   disruption_vs_peak_pct |   riders_saved |
|--------:|----------:|:------|:--------------|-------------:|------------------:|:--------------|--------------:|-------------------------:|---------------:|
|       1 |         0 | Mon   | 01:00–05:00   |            1 |           19.4444 | 15:00–19:00   |       630.944 |                  3.0818  |        611.5   |
|       1 |         1 | Tue   | 00:00–04:00   |            0 |           14.7778 | 15:00–19:00   |       945.111 |                  1.5636  |        930.333 |
|       1 |         2 | Wed   | 01:00–05:00   |            1 |           20.9444 | 15:00–19:00   |       816.833 |                  2.5641  |        795.889 |
|       1 |         3 | Thu   | 00:00–04:00   |            0 |           13.1111 | 15:00–19:00   |       772.889 |                  1.69638 |        759.778 |
|       1 |         4 | Fri   | 01:00–05:00   |            1 |           16      | 15:00–19:00   |       621.722 |                  2.5735  |        605.722 |
|       1 |         5 | Sat   | 02:00–06:00   |            2 |           20.7059 | 13:00–17:00   |       485.824 |                  4.26202 |        465.118 |
|       1 |         6 | Sun   | 02:00–06:00   |            2 |           16.2353 | 12:00–16:00   |       413     |                  3.93106 |        396.765 |
|       2 |         0 | Mon   | 00:00–04:00   |            0 |           27.4375 | 15:00–19:00   |       631.125 |                  4.3474  |        603.688 |

## 6B. Directional operations
**Method.** East/West means and ratios were calculated separately by weekday/weekend and hour. Raw ratios are retained in `tables/directional_operations_by_hour.csv`; `reportable_20plus` marks the filtered view so 02:00–03:00 ratio noise is not operationally interpreted. Chart: `charts/03_directional_operations.png`.

**Insight Card — Prioritise West-side AM clearing.** Evidence: West share is 61.6% in weekday 05:00–10:00, with 116.6 West versus 72.8 East riders/hour. Action: complete West-side clearing/signage before 05:00 weekdays. Impact: directly targets the side used by the majority of AM riders. Caveat: counts do not measure sidewalk width, conflict rate, accessibility or desired direction. Scores: 4, 4, 4, 4 — **INCLUDE**.

## 6C. Structural change
**Method.** OLS removed weekday fixed effects and three annual Fourier harmonics. CUSUM tested residual stability. A one-step split was localized by minimum within-segment SSE; PELT (`model='l2'`, `min_size=60`, `penalty=3×variance×log(n)`) was run as a corroborating segmentation method. Results: `processed/changepoint_result.json` and `tables/changepoint_result.csv`; chart: `charts/04_structural_change.png`.

**Result.** CUSUM statistic=7.67, p=1.67e-51; best step is 2026-01-09, adjusted level change 32.8%. Jan–Nov growth is 2.6% (2024), 10.6% (2025), and 22.5% (2026). PELT breaks: 2025-01-01, 2026-01-07.

**Insight Card — Rebase forecasting after the detected shift.** Action: use a post-shift indicator or heavier post-shift weights in Task 2. Impact: reduces systematic underforecast risk. Caveat: a statistical discontinuity cannot distinguish genuine growth from counter change, calibration, route change, or construction; obtain maintenance/calibration metadata, inspect side-level discontinuity, compare nearby counters, and conduct weather/calendar-controlled difference-in-differences. Scores: 5, 5, 4, 5 — **INCLUDE**.

## 6D. Capacity pressure
**Method.** Quantiles use valid hourly and daily observations; annual comparison is Jan–Nov for all years. A 600/hour screen tracks rising crowded-hour share; 900/hour is an explicitly illustrative operational review trigger, not physical capacity. Linear regression on annual p99 estimates trigger timing. Table: `tables/capacity_pressure_by_year.csv`; chart: `charts/05_capacity_pressure.png`.

**Insight Card — Prepare peak-period safety review before tail demand reaches 900/hour.** Evidence: hourly p95/p99=385/595; daily p95/p99=5002/5927; share ≥600/hour rose 0.62% to 1.85%. Action: trigger field observation and staffing/safety review at 900/hour. Impact: simple extrapolation reaches trigger in 2030.7. Caveat: four annual observations and a regime shift make extrapolation weak; counts do not prove crowding. Scores: 5, 4, 3, 4 — **INCLUDE**.

## 6E. Seasonality and predictability
**Method.** Average valid daily totals by month; coefficient of variation (sample SD / mean) by month and by day-type/hour. Tables: `tables/cv_by_month.csv`, `tables/cv_by_daytype_hour.csv`; chart `charts/06_seasonality.png`.

**Insight Card — Put flexible major work in low-demand seasons.** Evidence: summer=3918 versus winter=1678 daily crossings (2.33×). Action: plan longer optional works Nov–Mar, while preserving the quiet-window rule. Impact: exposure to demand is lower. Caveat: weather and construction feasibility can reverse the practical choice. Scores: 4, 3, 5, 4 — **OPTIONAL**.

## 6F. Commute versus recreation
**Method.** Weekday peak share is 07:00–08:59 plus 16:00–18:59; weekend midday is 10:00–16:59. Table: `tables/weekday_weekend_by_year.csv`; chart `charts/01_commute_peaks.png`.

**Insight Card — Protect commuter windows; reserve recreational access at weekends.** Evidence: weekday peak windows account for 51.0% of weekday crossings; weekend 10:00–16:00 accounts for 59.0% of weekend crossings. Action: avoid closures in those windows. Impact: protects the majority of each day-type’s demand. Caveat: time shape is not a direct trip-purpose survey. Scores: 5, 3, 5, 5 — **INCLUDE**.

## 6G. Holidays — weak / not recommended for the 2-page report
**Method.** US Federal holidays were compared to non-holiday observations in same year, month and weekday. Near −100% effects were screened before reporting. Table: `tables/holiday_effects.csv`; chart `charts/07_holiday_effects.png`.

Median effect before and after excluding near−100% candidates: -32.9% and -32.9% respectively; excluded near−100% candidates: 0. This is useful scheduling context but the federal calendar omits local events and holiday-specific baselines are thin. Scores: 3, 2, 3, 3 — **DROP**.

## 6H. Anomalies — weak / not recommended for the 2-page report
**Method.** Seasonally/weekday-adjusted daily series is demeaned within the pre/post shift regime; robust z uses `0.6745 × residual / MAD`. Table: `tables/anomaly_candidates_post_shift.csv`; chart `charts/08_anomalies.png`.

Top candidates are statistical flags, not explanations:

| date                |   Total |   robust_z |   seasonal_weekday_adjusted |
|:--------------------|--------:|-----------:|----------------------------:|
| 2026-05-25 00:00:00 |    1338 |   -5.08732 |                    560.036  |
| 2025-04-05 00:00:00 |    4609 |    4.90268 |                   5509.45   |
| 2025-07-04 00:00:00 |     961 |   -4.64947 |                    -56.1062 |
| 2026-02-11 00:00:00 |    5778 |    4.5711  |                   6187.51   |
| 2024-05-21 00:00:00 |    1643 |   -4.17777 |                    218.729  |
| 2026-04-15 00:00:00 |    1814 |   -3.89488 |                   1254.81   |
| 2026-04-14 00:00:00 |    1893 |   -3.84275 |                   1285.18   |
| 2024-06-02 00:00:00 |     462 |   -3.83308 |                    419.563  |
| 2023-06-20 00:00:00 |    2216 |   -3.80372 |                    436.67   |
| 2026-11-26 00:00:00 |     765 |   -3.75419 |                   1336.78   |

The earlier flagged 25 May 2026, 05 Apr 2025 and 11 Feb 2026 are compared by direct table lookup in the supplied candidate file; absent dates do not survive the post-shift top-ten rule. Hypotheses include holiday, weather, events, construction, or counter behaviour. No external data was joined. Scores: 2, 3, 2, 3 — **DROP**.

## 7. Insight ranking
| Finding | Impact | Novelty | Confidence | Chart clarity | 2-page choice |
|---|---:|---:|---:|---:|---|
| Quiet closures | 5 | 4 | 5 | 5 | INCLUDE |
| Directional AM ops | 4 | 4 | 4 | 4 | INCLUDE |
| Structural shift | 5 | 5 | 4 | 5 | INCLUDE |
| Capacity trigger | 5 | 4 | 3 | 4 | INCLUDE |
| Seasonality | 4 | 3 | 5 | 4 | OPTIONAL |
| Commute/recreation | 5 | 3 | 5 | 5 | INCLUDE if replacing capacity |
| Holidays | 3 | 2 | 3 | 3 | DROP |
| Anomalies | 2 | 3 | 2 | 3 | DROP |

## 8. Methods and tools log
Pipeline: raw CSV → filter window → verify timestamp/accounting integrity → label DST/outage → profile-impute only 11-hour gap → aggregate daily → analyses/tables/charts → facts.json → reports.

Python 3.13.15; pandas 3.1.2; numpy 2.5.5; scipy 1.18.1; statsmodels 0.15.0; ruptures 1.1.10; matplotlib 3.11.2; seaborn 0.13.2; tabulate 0.10.0; pypdf 7.3.1. Pandas/NumPy perform data transformation; statsmodels supplies CUSUM; ruptures supplies PELT; matplotlib/seaborn create PNG/PDF; tabulate formats Markdown tables; pypdf independently verifies PDF page counts. No random seed: no randomized method is used. Exact parameters are documented in each analysis above. Runtime is recorded in `logs/run_log.txt`. Code produces every calculation; recommendations and cause hypotheses are interpretations.

## 9. Limitations
This is one counter location, with no weather, event, construction, incident, lane-width, speed, diversion, or counter-maintenance data. Local timestamps are DST-ambiguous. The 2026 window ends November. Counts measure passages rather than people, trip purpose, safety, or capacity. Statistical break detection does not identify cause.

## 10. Hand-off to Task 2
Use `processed/hourly_cleaned_with_flags.csv` and `processed/daily_series_seasonally_adjusted.csv`. Mask 13–18 Nov 2026 outage and all DST placeholders. Include a regime feature after 2026-01-09. Thanksgiving 26–27 Nov 2026 lies inside a t−7 baseline week; guard against contaminating a naive seasonal lag. 1 Dec 2026 is Tuesday. Use weekday/hour volatility tables and holiday effects as features/caveats, not causal proof.

## 11. Interview questions
1. **Why not linear interpolation?** It smooths through commute peaks; a same month×weekday×hour median preserves seasonal shape and limits outlier leverage.  
2. **Why exclude zeros?** The 133-hour zero run across every counter is a sensor-health pattern, not credible demand; treating it as demand biases forecasts.  
3. **Why call a level shift?** CUSUM and a lower-AIC step model support it after calendar adjustment, but neither proves cause.  
4. **How prove real growth rather than counter change?** Audit maintenance/calibration/firmware/placement, check side-level continuity, use nearby controls and weather/calendar-adjusted difference-in-differences.  
5. **Why use 900/hour?** It is a transparent review trigger; validate it with conflict, speed, width and observed queue data before capital investment.

## 12. Appendix
### File index
See `logs/file_inventory.csv` for every file, hash, date and size. Current inputs/outputs are indexed by folder below. `facts.json` is the machine-readable number registry.

### Glossary
**Civil hour:** a displayed local clock hour. **DST placeholder:** a non-physical spring-forward 02:00 entry. **MAD:** median absolute deviation. **CUSUM:** cumulative-sum residual stability test. **PELT:** penalized exact linear-time changepoint segmentation. **p95/p99:** 95th/99th percentile.
