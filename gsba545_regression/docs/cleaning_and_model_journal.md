# Data-cleaning and model-building journal

## Source and reproducibility

Input: `../past_rates.parquet` (268,814 rows, 9,114 listing IDs). The project’s CSV input is not used. The source Parquet is read without modification. Python uses pandas, statsmodels, SciPy, matplotlib, seaborn, and openpyxl; installed versions are recorded in the README after execution.

## Sample and cleaning decisions

1. Select July and August 2023 and 2024: 21,172 rows, 8,179 listings.
2. Deduplicate `(listing_id, month_date)`, keeping first if needed. Found 0 duplicate keys.
3. Require nonmissing listing ID, month, reported occupancy, selected native rate and room type; require positive price and occupancy within [0,1]. All 21,172 selected rows pass; no valid rows removed.
4. Preserve all 8,801 genuine zero reported-occupancy rows. Do not filter on `active`; 5,035 rows have `active=False`, including 280 with positive reported occupancy.
5. Main valid sample is untrimmed. A separate top-1%-trimmed sensitivity sample uses the pooled 99th percentile of `native_avg_daily_rate` (€1,090.58); values strictly above the threshold are excluded, not winsorized.
6. Balanced samples require all four study months within the applicable full or trimmed sample.
7. No missing-value imputation. Model 4 uses complete neighborhood rows. Model 5 requires both neighborhood and bedrooms; it is also fit on a common complete-case sample for direct comparison. Counts are given in coefficient outputs.

## Measurement decisions / unresolved source definitions

All study rows report `currency=EUR`; `native_avg_daily_rate` is treated as EUR subject to source definition uncertainty. `avg_daily_rate` is retained as an alternative price field. Their ratio is not one, and the exact older extract definitions are unavailable. The current [Paris AirROI schema](https://www.airroi.com/data-portal/markets/paris-france) describes reserved and vacant days, and separately describes adjusted occupancy excluding owner-blocked days, but uses different names from this historical extract. It does not establish how historical `unavailable_days` maps to reserved versus blocked dates. Occupancy is called **reported occupancy**. It matches `unavailable_days / (available_days + unavailable_days)` within 0.001 in 21,172 of 21,172 study rows. This does not identify whether unavailable dates were booked or blocked. No claim that it measures booked nights is made.

Bedrooms are missing in 2,814 study rows (13.29%), with maximum 50; 6 rows exceed 10. Neighborhood is missing in 794 rows (3.75%). Missing values are not imputed. Six high bedroom rows are retained but flagged for source review.

## Model building

Outcome is reported occupancy × 100, in percentage points. Price is native nightly rate / 100, interpreted as €100 under the caveat. The pooled median price (€163.00) centers Models 1, 2, 3-centered, 4, and 5. The uncentered Model 3 reproduces the old parameterization. Model 4 adds neighborhood indicators and an August indicator (July reference). Model 5 adds bedrooms. Revenue, unavailable days, booked rate, lead time, length of stay, and RevPAR are excluded as controls due to mechanical or potential post-outcome relationships / unclear availability.

For each fit, conventional OLS inference and listing-clustered inference are reported. Clustered errors are preferred for inference because each listing contributes repeated monthly observations; neither type of standard error resolves confounding or measurement error. Residual standard error is `sqrt(SSE / residual_df)` and RMSE is `sqrt(SSE / n)`; both are reported separately in model output.

## Model limitations

Monthly 2024 observations include days outside the Games. Year differences are not an Olympics-only effect. No causal interpretation is warranted. The primary sample remains untrimmed; trimming and balanced-panel subsets are separate sensitivity analyses, not selected based on significance.
