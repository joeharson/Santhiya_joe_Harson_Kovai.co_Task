# COMPLETE REPORT — Task 2: Fremont Bridge daily forecast

## Contents
1. Decision and forecast  
2. Scope, data and exclusions  
3. Frozen validation protocol  
4. Results by TUNE, SELECT and FINAL TEST  
5. Forecast, intervals and scenario uncertainty  
6. Four-week mean / holiday audit  
7. Hourly operational stretch  
8. Choices made after seeing results  
9. Caveats and reproducibility

## 1. Decision and forecast
Use **same_weekday_4w** to forecast daily Total crossings for 1–7 Dec 2026. It is the least complex model within one standard error of the best SELECT-block fold MAE. Its FINAL TEST MAE is **515.3 crossings/day** versus **638.7** for t-7; its fixed-scale MASE is **0.807**. True future values are unknown.

## 2. Scope, data and exclusions
Task 2 reuses only Task 1's processed **Total** data from 1 Jan 2023 to 30 Nov 2026. Structural DST placeholders and the 13–18 Nov 2026 zero outage remain excluded from all targets, fair baselines and features. Observed 23-hour spring-DST totals are retained; Task 2 does not create new imputed values.

## 3. Frozen validation protocol
Candidates frozen before rerun: seasonal_naive_t7, same_weekday_4w, ets_weekly, calendar_ar_regression, hgb_regularized, ensemble_60_40, ensemble_equal. Weekly origins: TUNE=113, SELECT=12, FINAL TEST=12 before shared-date filtering. Every candidate is scored only on forecast dates available for every candidate. The predeclared decision rule chooses the simplest candidate within one standard error of the best SELECT fold-MAE. MASE is each MAE divided by t-7 MAE on the identical common rows; t-7 is asserted to be 1.0.

## 4. Results
### TUNE
| block   | model                  |   n_folds |   n_days |     MAE |    RMSE |   sMAPE |   MASE_fixed_t7 |   fold_MAE_mean |   fold_MAE_std | fold_win_rate_vs_t7   | day_win_rate_vs_t7   |
|:--------|:-----------------------|----------:|---------:|--------:|--------:|--------:|----------------:|----------------:|---------------:|:----------------------|:---------------------|
| tune    | calendar_ar_regression |       108 |      755 | 663.187 | 846.675 | 26.8956 |        0.933474 |         663.383 |        253.37  | 66.66666666666666     | 53.64238410596026    |
| tune    | ensemble_60_40         |       108 |      755 | 580.696 | 749.584 | 23.519  |        0.817363 |         581.039 |        247.636 | 78.70370370370371     | 60.66225165562914    |
| tune    | ensemble_equal         |       108 |      755 | 582.884 | 754.994 | 23.6556 |        0.820443 |         583.281 |        249.908 | 75.92592592592592     | 60.66225165562914    |
| tune    | ets_weekly             |       108 |      755 | 598.609 | 780.106 | 24.3936 |        0.842577 |         598.87  |        261.587 | 76.85185185185185     | 58.27814569536424    |
| tune    | hgb_regularized        |       108 |      755 | 587.174 | 748.828 | 23.5494 |        0.826482 |         587.283 |        239.357 | 76.85185185185185     | 58.01324503311258    |
| tune    | same_weekday_4w        |       108 |      755 | 624.998 | 811.08  | 25.3229 |        0.879721 |         625.621 |        259.796 | 62.96296296296296     | 54.437086092715234   |
| tune    | seasonal_naive_t7      |       108 |      755 | 710.45  | 944.07  | 29.1977 |        1        |         710.59  |        308.85  | n/a                   | n/a                  |

### SELECT
| block   | model                  |   n_folds |   n_days |     MAE |     RMSE |   sMAPE |   MASE_fixed_t7 |   fold_MAE_mean |   fold_MAE_std | fold_win_rate_vs_t7   | day_win_rate_vs_t7   |
|:--------|:-----------------------|----------:|---------:|--------:|---------:|--------:|----------------:|----------------:|---------------:|:----------------------|:---------------------|
| select  | calendar_ar_regression |        12 |       84 | 806.323 | 1065.26  | 18.1376 |        0.989267 |         806.323 |        381.86  | 41.66666666666667     | 44.047619047619044   |
| select  | ensemble_60_40         |        12 |       84 | 635.663 |  829.314 | 13.7791 |        0.779887 |         635.663 |        277.406 | 66.66666666666666     | 55.952380952380956   |
| select  | ensemble_equal         |        12 |       84 | 623.687 |  816.232 | 13.514  |        0.765193 |         623.687 |        270.732 | 66.66666666666666     | 55.952380952380956   |
| select  | ets_weekly             |        12 |       84 | 601.596 |  738.96  | 13.1393 |        0.73809  |         601.596 |        177.393 | 75.0                  | 53.57142857142857    |
| select  | hgb_regularized        |        12 |       84 | 698.982 |  900.869 | 15.1884 |        0.857571 |         698.982 |        309.098 | 66.66666666666666     | 52.38095238095239    |
| select  | same_weekday_4w        |        12 |       84 | 585.324 |  784.304 | 12.7036 |        0.718127 |         585.324 |        260.468 | 83.33333333333334     | 59.523809523809526   |
| select  | seasonal_naive_t7      |        12 |       84 | 815.071 | 1158.53  | 18.2764 |        1        |         815.071 |        450.921 | n/a                   | n/a                  |

### FINAL TEST
| block      | model                  |   n_folds |   n_days |     MAE |    RMSE |   sMAPE |   MASE_fixed_t7 |   fold_MAE_mean |   fold_MAE_std | fold_win_rate_vs_t7   | day_win_rate_vs_t7   |
|:-----------|:-----------------------|----------:|---------:|--------:|--------:|--------:|----------------:|----------------:|---------------:|:----------------------|:---------------------|
| final_test | calendar_ar_regression |        11 |       77 | 573.666 | 782.085 | 16.311  |        0.89823  |         573.666 |        215.32  | 90.9090909090909      | 59.74025974025974    |
| final_test | ensemble_60_40         |        11 |       77 | 444.415 | 644.209 | 12.5216 |        0.695853 |         444.415 |        168.527 | 90.9090909090909      | 66.23376623376623    |
| final_test | ensemble_equal         |        11 |       77 | 434.537 | 648.37  | 12.3516 |        0.680386 |         434.537 |        169.784 | 90.9090909090909      | 71.42857142857143    |
| final_test | ets_weekly             |        11 |       77 | 515.952 | 692.338 | 14.622  |        0.807863 |         515.952 |        161.277 | 72.72727272727273     | 51.94805194805194    |
| final_test | hgb_regularized        |        11 |       77 | 531.647 | 678.152 | 14.6487 |        0.832439 |         531.647 |        169.264 | 72.72727272727273     | 51.94805194805194    |
| final_test | same_weekday_4w        |        11 |       77 | 515.253 | 739.511 | 14.4654 |        0.806769 |         515.253 |        203.621 | 72.72727272727273     | 61.038961038961034   |
| final_test | seasonal_naive_t7      |        11 |       77 | 638.662 | 929.613 | 18.1846 |        1        |         638.662 |        273.395 | n/a                   | n/a                  |

### Error by horizon and interval coverage
| block      |   horizon |     MAE |     RMSE |   n |
|:-----------|----------:|--------:|---------:|----:|
| final_test |         1 | 544.364 |  802.327 |  11 |
| final_test |         2 | 493.227 |  755.121 |  11 |
| final_test |         3 | 550.682 |  696.15  |  11 |
| final_test |         4 | 407.159 |  537.531 |  11 |
| final_test |         5 | 767     |  996.452 |  11 |
| final_test |         6 | 322.136 |  434.987 |  11 |
| final_test |         7 | 522.205 |  811.485 |  11 |
| select     |         1 | 744.958 | 1062.2   |  12 |
| select     |         2 | 802.042 |  910.61  |  12 |
| select     |         3 | 394.708 |  509.372 |  12 |
| select     |         4 | 806.188 |  888.783 |  12 |
| select     |         5 | 636.167 |  872.515 |  12 |
| select     |         6 | 522.938 |  696.375 |  12 |
| select     |         7 | 190.271 |  229.837 |  12 |
| tune       |         1 | 596.569 |  770.661 | 108 |
| tune       |         2 | 665.924 |  837.059 | 108 |
| tune       |         3 | 638.157 |  878.334 | 108 |
| tune       |         4 | 661.1   |  839.415 | 108 |
| tune       |         5 | 629.884 |  827.207 | 108 |
| tune       |         6 | 679.167 |  860.542 | 108 |
| tune       |         7 | 503.056 |  638.084 | 107 |

|   nominal_coverage |   actual_coverage |   mean_interval_width |   n | quantile_source             |
|-------------------:|------------------:|----------------------:|----:|:----------------------------|
|               0.8  |          0.766234 |               1773.76 |  77 | SELECT residuals by horizon |
|               0.95 |          0.909091 |               2733.74 |  77 | SELECT residuals by horizon |

### Paired comparison with t-7
```json
{
  "method": "paired fold-loss t approximation; HLN/overlap caveat",
  "n_final_test_folds": 11,
  "mean_mae_improvement_vs_t7": 123.40909090909095,
  "t_stat": 2.6993586208400644,
  "p_value": 0.022337945182963604,
  "bootstrap_95_low": 38.4508116883117,
  "bootstrap_95_high": 208.81566558441557
}
```
The fold comparison has an overlapping-fold autocorrelation caveat: it supports the result but is not independent-observation proof.

### Nov–Dec fold detail
| block      |   year |     MAE |   n |
|:-----------|-------:|--------:|----:|
| final_test |   2026 | 369.5   |   8 |
| tune       |   2024 | 617.819 |  51 |
| tune       |   2025 | 639.515 |  51 |

Every week in which the selected model did not beat t-7 is retained in `outputs/weeks_lost_to_t7.csv`.

## 5. Forecast, intervals and level-step scenario range
| date                | weekday   |   forecast |   pi80_low |   pi80_high |   pi95_low |   pi95_high |   t7 |   mean4 |   hgb |
|:--------------------|:----------|-----------:|-----------:|------------:|-----------:|------------:|-----:|--------:|------:|
| 2026-12-01 00:00:00 | Tuesday   |    3106.75 |    1985.15 |     4354.09 |    820.288 |     5393.21 | 2417 | 3106.75 |   nan |
| 2026-12-02 00:00:00 | Wednesday |    4205.25 |    2921.85 |     5488.65 |   2737.51  |     5672.99 | 1577 | 4205.25 |   nan |
| 2026-12-03 00:00:00 | Thursday  |    3781    |    3311.15 |     4338.11 |   2870.56  |     4691.44 |  765 | 3781    |   nan |
| 2026-12-04 00:00:00 | Friday    |    2628    |    1588.2  |     3667.8  |   1273.8   |     3982.2  | 1047 | 2628    |   nan |
| 2026-12-05 00:00:00 | Saturday  |    2174.75 |    1220.5  |     3129    |    347.938 |     4001.56 | 1987 | 2174.75 |   nan |
| 2026-12-06 00:00:00 | Sunday    |    1734.5  |     699.2  |     2769.8  |    420.888 |     3048.11 | 1202 | 1734.5  |   nan |
| 2026-12-07 00:00:00 | Monday    |    3084.75 |    2780.8  |     4045.97 |   2675.94  |     4045.97 | 1777 | 3084.75 |   nan |

| date                |   post_step_only |   regime_feature |   trend_term |   recency_weighted |   selected_model |     min |     max |   spread |
|:--------------------|-----------------:|-----------------:|-------------:|-------------------:|-----------------:|--------:|--------:|---------:|
| 2026-12-01 00:00:00 |          3106.75 |          4354.09 |      3753.04 |            3443.22 |          3106.75 | 3106.75 | 4354.09 | 1247.34  |
| 2026-12-02 00:00:00 |          4205.25 |          4370.53 |      4518.92 |            4424.24 |          4205.25 | 4205.25 | 4518.92 |  313.666 |
| 2026-12-03 00:00:00 |          3781    |          4338.11 |      3927.05 |            4031.32 |          3781    | 3781    | 4338.11 |  557.111 |
| 2026-12-04 00:00:00 |          2628    |          3460.37 |      3234.46 |            2800.9  |          2628    | 2628    | 3460.37 |  832.372 |
| 2026-12-05 00:00:00 |          2174.75 |          2884.56 |      2282.73 |            2307.94 |          2174.75 | 2174.75 | 2884.56 |  709.806 |
| 2026-12-06 00:00:00 |          1734.5  |          2596.22 |      1872.85 |            2057.86 |          1734.5  | 1734.5  | 2596.22 |  861.722 |
| 2026-12-07 00:00:00 |          3084.75 |          4045.97 |      3573.93 |            3426.52 |          3084.75 | 3084.75 | 4045.97 |  961.225 |

Prediction intervals use SELECT absolute residual quantiles by horizon and are assessed on FINAL TEST. If the level-step scenario range exceeds an empirical bound, the delivered bound is widened. `post_step_only` uses only comparable dates after 9 Jan 2026; `regime_feature` uses their comparable-weekday level; `trend_term` fits a restrained comparable-weekday trend; `recency_weighted` applies 0.82 decay to the latest eight comparable weekdays. They are uncertainty scenarios, not models selected on FINAL TEST.

## 6. Four-week mean and calendar audit
The selected forecast is the mean of the latest four valid, non-holiday same weekdays (minimum three, search back up to eight weeks). Exact dates, values and fallback status are in `outputs/four_week_mean_dates.csv`. Holiday windows are calendar-defined for all years: Wednesday before Thanksgiving through Monday after, and 24 Dec through 2 Jan. t-7 stays uncorrected because it is the requested baseline, explaining its distorted 3–4 Dec comparator values.

## 7. Hourly operational stretch
`outputs/forecast_hourly.csv` allocates each delivered daily forecast to 24 hours using recent Aug–Nov same-weekday/hour profiles, then asserts the 24-hour sum equals the daily forecast. It is suitable as a staffing profile, but is **not** claimed as a separately selected direct hourly ML model.

## 8. Choices made after seeing results
The old holdout was recognised as exploratory. After detecting Black Friday contamination in the earlier four-week history, the holiday definition was converted to a calendar rule and applied to every year, fold, baseline, lag/rolling feature and flag before the three-block rerun. The candidate list and selection rule did not change. See `logs/choices_after_exploration.md`.

## 9. Caveats and reproducibility
No weather, event, counter-maintenance, directional or independent-count data are included, so the analysis cannot prove the cause of the 2026 level change or physical bridge capacity. Rebuild exactly with `uv run --project Task_2/code python Task_2/code/run_task2.py`; the random seed is 42 and all source tables are in `Task_2/outputs/`.
