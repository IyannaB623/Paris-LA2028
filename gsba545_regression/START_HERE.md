# START HERE — GSBA 545 Paris Airbnb Regression

This package studies the association between nightly price and **reported monthly occupancy**, whether the price slope differs between July–August 2023 and July–August 2024, and how property/location controls change the relationship. Results are observational; the 2024 months include dates outside the Olympic Games.

## Primary and sensitivity samples

Use the **untrimmed full valid sample** as the primary data pool: **21,172 listing-months, 8,179 listings**. This retains genuine zero-occupancy records and does not trim price outliers. Model 4 loses rows with missing neighborhood (**20,378 rows, 7,782 listings**); Model 5 also requires bedrooms (**17,736 rows, 6,857 listings**).

For the decision to remove bedrooms, compare Model 4 and Model 5 on the **same full-valid complete-case sample**: **17,736 rows and 6,857 listings**. Do not compare Model 4’s larger-sample fit directly with Model 5’s smaller-sample fit for that decision. The top-1%-trimmed and balanced panels are sensitivity samples only:

| Sample | Rows | Listings | Use |
|---|---:|---:|---|
| Full valid, untrimmed | 21,172 | 8,179 | Primary data pool |
| Full valid, complete cases for bedrooms and neighborhood | 17,736 | 6,857 | Common-sample Model 4 vs Model 5 comparison |
| Top-1%-trimmed | 20,960 | 8,127 | Sensitivity only; pooled native-rate q99 = €1,090.58 |
| Balanced full-valid, all four months | 9,628 | 2,407 | Sensitivity only |
| Balanced trimmed, all four months retained | 9,408 | 2,352 | Sensitivity only |

Sample counts are in `tables/sample_counts.csv` and the Excel **Sample counts** sheet. Detailed sample labels are carried in the other CSV tables and must be retained when filtering results.

## I. Introduction

| Assignment item | Start with these files / workbook sheets / figures |
|---|---|
| Executive summary | `docs/results_summary.md`; this file gives the selected sample and navigation. |
| Data source and measurement caveats | `README.md`, `docs/cleaning_and_model_journal.md`, `tables/analysis_metadata.json`. The script reads `../past_rates.parquet`. Call the outcome **reported occupancy**: the historical source does not distinguish booked from blocked unavailable nights. Native price is treated as euros because the study rows report EUR, but the exact rate-field mapping is not verified. |
| Variable descriptions and missing values | `tables/data_dictionary.csv` covers all 23 source columns and derived regression variables; `tables/missing_value_summary.csv` gives missing counts/percentages. Workbook sheets: **Missing values** (no dictionary sheet). |
| Descriptive statistics and sample sizes | `tables/descriptive_statistics.csv` and `tables/sample_counts.csv`; workbook **Descriptives** and **Sample counts** sheets. Filter to `sample=full_valid` for the primary pool; `year=All years`, `2023`, or `2024` selects the period summary. |
| Correlations | `tables/correlation_matrix_full_valid.csv` and `tables/correlation_matrix_top1_trimmed.csv`; workbook **Correlation full** and **Correlation trimmed** sheets. The untrimmed matrix is primary. |
| Price distribution and scatterplots | `figures/price_histogram_full_valid.png` shows the upper tail and pooled q99 cutoff. Scatterplots: `figures/occupancy_vs_price_full_valid.png` and `figures/occupancy_vs_bedrooms_full_valid.png` (primary); `figures/occupancy_vs_price_top1_trimmed.png` (sensitivity). |
| Grouped categorical plots | `figures/occupancy_by_room_type_year.png` and `figures/occupancy_by_neighborhood.png`. Category counts are in `tables/categorical_counts.csv` and workbook **Category counts**. |
| Regression objective | Stated at the top of this file and in `docs/results_summary.md`. Price is scaled in €100 units and occupancy in percentage points; the € interpretation remains subject to the source caveat. |

## II. Model Building

The team’s selected **initial full model is Model 5**. It includes centered nightly price, 2024 indicator, entire-home indicator, price×2024 interaction, neighborhood indicators, August indicator, and bedrooms. Do not use revenue, unavailable days, booked rate, or other mechanically related/post-outcome fields as controls.

| Assignment item | Exact output location |
|---|---|
| Initial Model 5 coefficient output | `tables/regression_coefficients.csv`; workbook **Coefficients** sheet. Filter to `model=Model 5` and `sample=full_valid_common_complete_case` (17,736 rows / 6,857 listings). Full term-by-term estimates are also in `tables/estimated_equations.csv` and workbook **Equations**. |
| Initial residual plot | `figures/residuals_vs_fitted_model_5.png` (full-valid complete-case Model 5; N=17,736). |
| Model-building journal | `docs/cleaning_and_model_journal.md`. |
| Model comparison | For the bedroom decision, use `tables/model_comparison_common_sample.csv`; workbook **Common sample** sheet. Filter to `sample=full_valid_common_complete_case`. The broader sample-specific results are in `tables/model_comparison.csv` and workbook **Model comparison**. |
| Residual and collinearity checks | `tables/residual_diagnostics.csv`, `tables/multicollinearity_diagnostics.csv`; workbook **Residual checks** and **Multicollinearity**. |

On the common sample, adding bedrooms raises adjusted R² from **.0381 (Model 4)** to **.0419 (Model 5)** and lowers residual standard error from **37.803** to **37.728 percentage points**. The improvement is modest; bedrooms are missing for 13.3% of the study rows and six rows have values above 10 (maximum 50). Keep the original observations and treat the bedroom estimate as provisional pending validation.

## III. Final Model Analysis

The team’s selected **final model is Model 4**, subject to final team review. Its primary final fit uses every row with a reported outcome, price, room type, and neighborhood: **20,378 rows / 7,782 listings**. For evaluating the bedroom decision, use the separate common-sample Model 4 results identified above.

| Assignment item | Exact output location |
|---|---|
| Final Model 4 regression output | `tables/regression_coefficients.csv`; workbook **Coefficients** sheet, filter `model=Model 4`, `sample=full_valid`. This table includes conventional and listing-clustered SEs, t-statistics, p-values, 95% CIs, R², adjusted R², residual standard error, RMSE, N, and unique listings. |
| Final Model 4 residual plot | `figures/residuals_vs_fitted_model_4.png` (primary Model 4 sample, N=20,378). For the like-for-like bedroom comparison use `figures/residuals_vs_fitted_model_4_common_complete_case.png` (N=17,736). |
| Estimated equation | `tables/estimated_equations.csv`; workbook **Equations** sheet, row `sample=full_valid`, `model=Model 4`. The CSV includes all estimated neighborhood dummy coefficients. The equation is also specified in `scripts/analyze_gsba545.py` as Model 4. |
| Coefficient interpretation, R², p-values | `tables/regression_coefficients.csv` and `tables/interaction_slopes.csv`; workbook **Coefficients** and **Interaction slopes**. Use `sample=full_valid` for the final Model 4 estimates. |
| Numerical example | See worked example below. |
| Recommendations and reflection | `docs/results_summary.md`, this section, and `docs/cleaning_and_model_journal.md`. |

### Model 4 interpretation (primary full-valid sample)

Price is centered at the full-valid median, **€163**. The fitted coefficient on centered price is **+0.332 pp per €100** for 2023 (clustered p=.300; 95% CI [−0.296, +0.960]). The 2024-minus-2023 slope difference is **−0.381 pp per €100** (p=.257; CI [−1.040, +0.277]); the implied 2024 slope is **−0.049 pp per €100** (p=.782; CI [−0.396, +0.298]). The data do not provide strong evidence that the adjusted price slope differs by year.

At the median price, the 2024 indicator is **−13.753 pp** (clustered p<.001); it describes a conditional year difference, not an Olympic causal effect. The entire-home indicator is **+2.877 pp** (p=.021; CI [+0.438, +5.316]) versus the pooled non-entire-home reference. August is **−2.730 pp** versus July (p<.001; CI [−3.249, −2.210]). Neighborhood coefficients are relative to the reference neighborhood and appear in the full equation/output. Model 4 has **R²=.0411**, adjusted R² **=.0399**, residual standard error **37.673 pp**, and RMSE **37.647 pp** (`sqrt(SSE/N)`).

### Numerical prediction example

For an entire-home listing in the reference neighborhood (10th Arrondissement), in July 2023, priced at €200/night:

`price_100_c = (€200 − €163) / €100 = 0.37`

`predicted reported occupancy = 42.440391 + 0.332120 × 0.37 + 2.877425 = 45.44%`

This uses the Model 4 intercept, price slope, and entire-home coefficient; year, interaction, August, and reference-neighborhood indicators are zero. It is a model prediction under the price-currency assumption, not a causal or guaranteed booking rate.

### Sensitivity and practical reflection

Use `tables/sensitivity_analysis.csv` and workbook **Sensitivity** for untrimmed, trimmed, and balanced interaction slopes. Alternative `avg_daily_rate` results are in `tables/alternative_price_field_regressions.csv` and `tables/alternative_price_field_slopes.csv`; workbook **Alt price models** and **Alt price slopes**. Its units are not verified as euros. Do not substitute those results silently for the native-rate primary model.

OLS predictions can fall outside the 0–100% range; residual tests flag non-normality and heteroscedasticity. Listing-clustered inference is preferred because listings repeat across months, but it does not remove confounding. Resolve the historical occupancy and currency definitions before making operational pricing claims. These outputs support team review and are not the final academic report.

## Reproduce

From the repository root, install `gsba545_regression/requirements.txt` and run:

```bash
python3 gsba545_regression/scripts/analyze_gsba545.py
```

The source `past_rates.parquet` is ignored by Git and must be obtained locally at the repository root; the script writes package outputs only inside `gsba545_regression/`.
