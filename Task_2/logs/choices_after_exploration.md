# Choices made after exploratory results

1. **Holiday-window correction (before the next protocol rerun).** The first fair four-week comparator excluded only US federal holidays. Inspection showed it retained Black Friday (27 Nov 2026, 1,047 crossings) because Black Friday is not federal. The corrected predeclared rule is applied across all years and all model stages: Thanksgiving Wednesday through following Monday; Christmas Eve through 2 January; plus federal holidays. This affects the fair four-week baseline, holiday flags, and every fold consistently. The required t-7 baseline remains uncorrected by design, so its Thanksgiving contamination can be measured.

2. **Four-week comparator correction.** It now uses the last four valid, non-holiday dates with the same weekday, requiring at least three observations; if necessary it searches back up to eight weeks. The exact contributing dates will be exported after rerun.

3. **Hourly November audit.** `outputs/hourly_profile_audit_november.csv` shows 10 Nov 2026 (2,359 total) is lower across both commute peaks than 3 Nov (4,212) and the surrounding Thursdays. No repair is made: the day is observed, not flagged missing, and may reflect weather/event/real demand. It is retained and its effect is treated as uncertainty, not corrected.
