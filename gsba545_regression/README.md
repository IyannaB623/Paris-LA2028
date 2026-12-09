# GSBA 545 Paris Airbnb regression package

This is a separate analysis package for the GSBA 545 final regression project. It reads the existing project source `../past_rates.parquet` and writes all generated files within this folder. It does not alter the DSO 510 analysis, source data, dashboard, or outputs.

## Reproduce

From the repository root:

```bash
python3 -m pip install -r gsba545_regression/requirements.txt
python3 gsba545_regression/scripts/analyze_gsba545.py
```

The script uses Python/statsmodels for OLS, conventional inference, and listing-clustered covariance. Python dependencies are listed in `requirements.txt`. No data is imputed. The analysis keeps four distinct sample layers: full valid, top-1%-trimmed, balanced full valid, and balanced trimmed. Model 4 uses nonmissing neighborhood; Model 5 uses nonmissing neighborhood and bedrooms. Common complete-case fits are also saved for model comparison.

## Folder map

- `scripts/` — reproducible analysis script.
- `data/` — source-derived study samples. The original Parquet remains in the repository root.
- `tables/` — data dictionary, sample counts, descriptive/categorical summaries, missingness, correlations, regression outputs, fitted equations, interaction slopes, residual/multicollinearity diagnostics, alternative-price sensitivity, and independent prior-result verification.
- `figures/` — high-resolution PNG histograms, scatterplots, group charts, and residual diagnostics.
- `docs/` — cleaning/model-building journal and working plain-English results summary.
- `gsba545_results.xlsx` — review workbook containing descriptive statistics, correlations, regression outputs, comparisons, sensitivity results, and diagnostics.

## Measurement caveats

Use “reported occupancy.” In this extract, `occupancy` agrees with `unavailable_days / days in month` to its stored precision, but the exact source does not establish whether unavailable days mean booked or blocked nights. All study rows report `currency=EUR`; the exact relationship between `avg_daily_rate` and `native_avg_daily_rate` is not documented, so treating the native rate as euros is an explicit assumption. The package retains the alternative price field and reports its descriptive statistics.

The primary sample is untrimmed. The pooled q99 sample is a labeled sensitivity analysis, not a significance-driven choice. Monthly 2024 data include dates outside the Olympic Games; estimates are year associations, not causal Olympic effects.

The alternative `avg_daily_rate` field is also evaluated in separate price-field sensitivity outputs. Its estimates are expressed per 100 source units because its currency relationship to `native_avg_daily_rate` is unresolved; do not read them as euro effects.

## Candidate models

1. `occupancy_pp ~ price_100_c`
2. `occupancy_pp ~ price_100_c + olympic_2024 + entire_home`
3. Original uncentered interaction model plus a centered equivalent
4. Model 3 plus `C(neighborhood)` and `august`
5. Model 4 plus `bedrooms`

Price is centered at the pooled full-valid median for interpretable year effects in centered specifications and is scaled by €100. The uncentered Model 3 is retained for comparison with the earlier analysis. Model 4 uses July as the month reference and neighborhood treatment contrasts. Model 5 is subject to bedroom quality review.

For each fitted model, coefficient tables include conventional and listing-clustered standard errors, t statistics, p-values, confidence intervals, R², adjusted R², sample sizes, unique listing counts, and RMSE definitions. Clustered inference is preferred because observations repeat within listing, though neither standard errors nor controls establish causality.

## Source documentation

The [current Paris AirROI schema](https://www.airroi.com/data-portal/markets/paris-france) describes past-calendar `vacant_days`, `reserved_days`, and `occupancy`, and separately defines adjusted occupancy as excluding owner-blocked days. It also labels a native average rate as being in native currency. The current schema uses different field names from this older extract (`available_days`, `unavailable_days`, `avg_daily_rate`, and `native_avg_daily_rate`), so it does not establish the old fields' exact mapping. This supports retaining “reported occupancy” and the currency caveat. See also [AirROI historical data documentation](https://www.airrooi.com/api/tutorials/historical-data).

Analysis environment used for the generated outputs: Python 3.11, pandas 3.0.6, NumPy 2.4.6, statsmodels 0.15.0, SciPy 1.17.1, PyArrow 26.0.1, matplotlib 3.11.2, and openpyxl 3.1.5.
