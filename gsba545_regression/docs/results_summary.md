# Plain-English results summary (working draft)

## Verified sample facts

The selected four summer months contain 21,172 listing-month records from 8,179 listings. The untrimmed valid sample has 21,172 rows and 8,179 listings. The separate pooled top-1%-trimmed sample contains 20,960 rows and 8,127 listings. The all-four-month balanced samples contain 9,628 rows from 2,407 listings before trimming and 9,408 rows from 2,352 listings after trimming.

The outcome is called **reported occupancy** because the available extract does not establish whether unavailable nights were booked or host-blocked. Reported occupancy tracks unavailable days divided by month length to the saved precision. Price is `native_avg_daily_rate`, treated as euros because study records say EUR; the source’s exact currency-field definition is not available. These qualifications affect business interpretation.

## Association estimates

For the untrimmed full-valid sample, Model 3 estimates the price slopes below. Price coefficients are percentage-point changes in reported occupancy for a €100 difference in the source native rate, under the currency assumption:

- 2023 price slope: +0.547 percentage points per €100 (clustered SE 0.340, p=0.1079, 95% CI [-0.120, +1.213]).
- 2024 price slope: +0.311 percentage points per €100 (clustered SE 0.171, p=0.06944, 95% CI [-0.025, +0.646]).
- 2024 minus 2023 slope: -0.236 percentage points per €100 (clustered SE 0.359, p=0.5104, 95% CI [-0.939, +0.467]).

These estimates are observational associations. The 2024 indicator compares different years and listing samples; it is not an isolated Olympic causal effect. Full coefficient tables report conventional and listing-clustered inference. Clustered inference is the more appropriate default because listings repeat across months.

In the full valid sample, adjusted-model slope differences are:

- Model 4: price-slope difference -0.381 pp per €100 (clustered SE 0.336, p=0.2566, 95% CI [-1.040, +0.277]; n=20,378, listings=7,782).
- Model 5: price-slope difference -0.547 pp per €100 (clustered SE 0.324, p=0.09123, 95% CI [-1.182, +0.088]; n=17,736, listings=6,857).

The residual diagnostics flag the bounded-outcome issue: Model 1: fitted range 31.2 to 34.8 pp, 0 predictions outside [0,100]; Model 2: fitted range 24.4 to 61.6 pp, 0 predictions outside [0,100]; Model 3 (uncentered, original form): fitted range 24.6 to 67.9 pp, 0 predictions outside [0,100]; Model 3 (centered): fitted range 24.6 to 67.9 pp, 0 predictions outside [0,100]; Model 4: fitted range -1.7 to 63.7 pp, 3 predictions outside [0,100]; Model 5: fitted range -2.1 to 154.1 pp, 7 predictions outside [0,100]. The residual-versus-fitted figures and Breusch-Pagan/Jarque-Bera checks are available in `figures/` and `tables/residual_diagnostics.csv`; these diagnostics describe OLS limitations and do not select a model automatically.

## Sample sensitivity and model recommendations

See `tables/sensitivity_analysis.csv` for centered and uncentered interaction estimates across full, trimmed, and balanced samples. They should be considered together; the primary analysis keeps the full valid sample and does not select a cutoff for significance. A candidate initial full model is Model 5 on the common complete-case sample, provided bedroom anomalies are reviewed. A candidate final model is Model 4: it adjusts for location and July/August seasonality while retaining more rows and avoids relying on six implausibly high bedroom values. This is a recommendation for team review, not a final model selection. Compare Model 4 and 5 on the common sample in `tables/model_comparison_common_sample.csv`.

## Practical interpretation

The package describes how price and reported occupancy move together in the available sample. It cannot show that raising a price changes bookings, or that any observed difference was caused by the Olympics. Resolve source measurement definitions and bedroom quality before using the estimates to guide host pricing.
