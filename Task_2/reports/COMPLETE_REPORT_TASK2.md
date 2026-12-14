# COMPLETE REPORT TASK 2

## Frozen protocol
Candidates: seasonal_naive_t7, same_weekday_4w, ets_weekly, calendar_ar_regression, hgb_regularized, ensemble_60_40, ensemble_equal. Three blocks: tune=113, select=12, final test=12 valid weekly origins. Every model is scored on the same common fold/date set; one fold was unavailable for all candidates after masked-history filtering. Selected by the predeclared one-standard-error rule: **same_weekday_4w**.

## Final test

| block      | model                  |   n_folds |   n_days |     MAE |    RMSE |   sMAPE |   MASE_fixed_t7 |   fold_MAE_mean |   fold_MAE_std | fold_win_rate_vs_t7   | day_win_rate_vs_t7   |
|:-----------|:-----------------------|----------:|---------:|--------:|--------:|--------:|----------------:|----------------:|---------------:|:----------------------|:---------------------|
| final_test | calendar_ar_regression |        11 |       77 | 573.666 | 782.085 | 16.311  |        0.89823  |         573.666 |        215.32  | 90.9090909090909      | 59.74025974025974    |
| final_test | ensemble_60_40         |        11 |       77 | 444.415 | 644.209 | 12.5216 |        0.695853 |         444.415 |        168.527 | 90.9090909090909      | 66.23376623376623    |
| final_test | ensemble_equal         |        11 |       77 | 434.537 | 648.37  | 12.3516 |        0.680386 |         434.537 |        169.784 | 90.9090909090909      | 71.42857142857143    |
| final_test | ets_weekly             |        11 |       77 | 515.952 | 692.338 | 14.622  |        0.807863 |         515.952 |        161.277 | 72.72727272727273     | 51.94805194805194    |
| final_test | hgb_regularized        |        11 |       77 | 531.647 | 678.152 | 14.6487 |        0.832439 |         531.647 |        169.264 | 72.72727272727273     | 51.94805194805194    |
| final_test | same_weekday_4w        |        11 |       77 | 515.253 | 739.511 | 14.4654 |        0.806769 |         515.253 |        203.621 | 72.72727272727273     | 61.038961038961034   |
| final_test | seasonal_naive_t7      |        11 |       77 | 638.662 | 929.613 | 18.1846 |        1        |         638.662 |        273.395 | n/a                   | n/a                  |

## Final forecast

| date                | weekday   |   forecast |   pi80_low |   pi80_high |   pi95_low |   pi95_high |   t7 |   mean4 |   hgb |
|:--------------------|:----------|-----------:|-----------:|------------:|-----------:|------------:|-----:|--------:|------:|
| 2026-12-01 00:00:00 | Tuesday   |    3106.75 |    1985.15 |     4228.35 |    820.288 |     5393.21 | 2417 | 3106.75 |   nan |
| 2026-12-02 00:00:00 | Wednesday |    4205.25 |    2921.85 |     5488.65 |   2737.51  |     5672.99 | 1577 | 4205.25 |   nan |
| 2026-12-03 00:00:00 | Thursday  |    3781    |    3311.15 |     4250.85 |   2870.56  |     4691.44 |  765 | 3781    |   nan |
| 2026-12-04 00:00:00 | Friday    |    2628    |    1588.2  |     3667.8  |   1273.8   |     3982.2  | 1047 | 2628    |   nan |
| 2026-12-05 00:00:00 | Saturday  |    2174.75 |    1220.5  |     3129    |    347.938 |     4001.56 | 1987 | 2174.75 |   nan |
| 2026-12-06 00:00:00 | Sunday    |    1734.5  |     699.2  |     2769.8  |    420.888 |     3048.11 | 1202 | 1734.5  |   nan |
| 2026-12-07 00:00:00 | Monday    |    3084.75 |    2780.8  |     3388.7  |   2675.94  |     3493.56 | 1777 | 3084.75 |   nan |

## Choices made after seeing results
See `Task_2/logs/choices_after_exploration.md`. The Thanksgiving/Christmas calendar-window correction was made after discovering Black Friday contamination and before this rerun; all prior scores are exploratory.

## Limitations
True Dec 1–7 values are unknown. No weather, events or counter metadata are used. The 2026 step cause is unproven.
