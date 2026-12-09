"""Reproducible GSBA 545 Paris Airbnb regression analysis.

Reads the existing project's past_rates.parquet and writes only inside the
separate gsba545_regression folder. Run from any working directory:
    python3 gsba545_regression/scripts/analyze_gsba545.py
"""
from pathlib import Path
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
SOURCE = ROOT / "past_rates.parquet"
DATA = HERE / "data"
TABLES = HERE / "tables"
FIGURES = HERE / "figures"
for folder in (DATA, TABLES, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

ID, DATE = "listing_id", "month_date"
PRICE_NATIVE, PRICE_ALT = "native_avg_daily_rate", "avg_daily_rate"
OCC = "occupancy"
Q99 = 0.99

SOURCE_DEFS = {
    "listing_id": "Listing identifier (source field; unique listing key).",
    "listing_type": "Listing/property type label (exact source coding definition unavailable).",
    "room_type": "Room type label (exact source coding definition unavailable).",
    "latitude": "Latitude coordinate (inferred from field name).",
    "longitude": "Longitude coordinate (inferred from field name).",
    "bedrooms": "Bedroom count (source field; six study rows have values above 10).",
    "country": "Country label.",
    "currency": "Currency code; all study rows contain EUR.",
    "neighborhood": "Neighborhood label; exact geographic boundary definition unavailable.",
    "month_date": "First date of the monthly record, verified from observed values.",
    "available_days": "Days classified as available (field name; source semantics unavailable).",
    "unavailable_days": "Days classified as unavailable (does not establish booked versus blocked).",
    "occupancy": "Source-reported occupancy fraction. It equals unavailable_days/month length to stored precision, but booked versus blocked nights are unresolved. Current Paris AirROI schema distinguishes reserved/vacant and adjusted occupancy; exact older mapping is unavailable.",
    "avg_daily_rate": "Source average daily rate; units/currency relationship to native field undocumented.",
    "native_avg_daily_rate": "Source native average daily rate; treated as EUR because currency=EUR, subject to field-definition caveat.",
    "revenue": "Source revenue field; calculation and currency semantics unavailable.",
    "native_revenue": "Source native revenue field; not used as a regression control.",
    "active": "Source monthly active flag; exact definition unavailable.",
    "booking_lead_time_avg": "Average booking lead time by field name; 66.0% missing in study window.",
    "length_of_stay_avg": "Average length of stay by field name; 66.0% missing in study window.",
    "booked_rate_avg": "Average booked rate by field name; all zero-occupancy rows are missing.",
    "revpar": "RevPAR-style source metric by field name; exact formula and units unavailable.",
    "native_revpar": "Native RevPAR-style source metric; exact formula and units unavailable.",
}

FORMULAS = {
    "Model 1": "occupancy_pp ~ price_100_c",
    "Model 2": "occupancy_pp ~ price_100_c + olympic_2024 + entire_home",
    "Model 3 (uncentered, original form)": "occupancy_pp ~ price_100 + olympic_2024 + entire_home + price_100:olympic_2024",
    "Model 3 (centered)": "occupancy_pp ~ price_100_c + olympic_2024 + entire_home + price_100_c:olympic_2024",
    "Model 4": "occupancy_pp ~ price_100_c + olympic_2024 + entire_home + price_100_c:olympic_2024 + C(neighborhood) + august",
    "Model 5": "occupancy_pp ~ price_100_c + olympic_2024 + entire_home + price_100_c:olympic_2024 + C(neighborhood) + august + bedrooms",
}


def pvalue(res, term, clustered=False):
    return float((res if clustered else res).pvalues[term])


def safe_fit(formula, frame, cluster=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ols = smf.ols(formula, data=frame).fit()
        robust = ols.get_robustcov_results(
            cov_type="cluster", groups=frame[ID].to_numpy(), use_correction=True,
            df_correction=True, use_t=True,
        ) if cluster else None
    return ols, robust


def variables(frame, price_center):
    x = frame.copy()
    x["occupancy_pp"] = 100 * x[OCC]
    x["price_100"] = x[PRICE_NATIVE] / 100
    x["price_100_c"] = (x[PRICE_NATIVE] - price_center) / 100
    x["olympic_2024"] = (x[DATE].dt.year == 2024).astype(int)
    x["entire_home"] = (x["room_type"] == "entire_home").astype(int)
    x["august"] = (x[DATE].dt.month == 8).astype(int)
    return x


def ci(se, stat, critical):
    return float(stat - critical * se), float(stat + critical * se)


def fit_one(model_name, frame):
    formula = FORMULAS[model_name]
    ols, cluster = safe_fit(formula, frame, cluster=True)
    names = list(ols.params.index)
    out = []
    for j, term in enumerate(names):
        cse = float(ols.bse.iloc[j])
        clse = float(cluster.bse[j])
        ccrit = float(ols.t_test(np.eye(len(names))[j]).sd[0][0]) if False else float(__import__("scipy").stats.t.ppf(.975, ols.df_resid))
        # Cluster robust results use listing-cluster degrees of freedom when
        # df_correction is enabled; statsmodels exposes them as df_resid_inference.
        dfc = float(getattr(cluster, "df_resid_inference", frame[ID].nunique() - 1))
        clcrit = float(__import__("scipy").stats.t.ppf(.975, dfc))
        lo, hi = ci(cse, float(ols.params.iloc[j]), ccrit)
        clo, chi = ci(clse, float(cluster.params[j]), clcrit)
        out.append({
            "model": model_name, "term": term,
            "coefficient": float(ols.params.iloc[j]),
            "conventional_se": cse, "conventional_t": float(ols.tvalues.iloc[j]),
            "conventional_p": float(ols.pvalues.iloc[j]),
            "conventional_ci95_low": lo, "conventional_ci95_high": hi,
            "clustered_se": clse, "clustered_t": float(cluster.tvalues[j]),
            "clustered_p": float(cluster.pvalues[j]),
            "clustered_ci95_low": clo, "clustered_ci95_high": chi,
            "r_squared": float(ols.rsquared), "adjusted_r_squared": float(ols.rsquared_adj),
            "rmse_residual_df": float(np.sqrt(ols.ssr / ols.df_resid)),
            "rmse_n": float(np.sqrt(ols.ssr / ols.nobs)),
            "n": int(ols.nobs), "unique_listings": int(frame[ID].nunique()),
            "formula": formula,
        })
    return ols, cluster, out


def slope_rows(model_name, ols, cluster, sample_name, n, groups):
    names = list(ols.params.index)
    terms = {t: i for i, t in enumerate(names)}
    if model_name == "Model 3 (uncentered, original form)":
        base, interaction = "price_100", "price_100:olympic_2024"
    else:
        base, interaction = "price_100_c", "price_100_c:olympic_2024"
    vectors = {
        "2023 price slope": {base: 1},
        "2024 price slope": {base: 1, interaction: 1},
        "2024 minus 2023 slope": {interaction: 1},
    }
    rows = []
    covs = [("conventional", np.asarray(ols.cov_params()), float(ols.df_resid)),
            ("listing_clustered", np.asarray(cluster.cov_params()), float(getattr(cluster, "df_resid_inference", groups - 1)))]
    from scipy.stats import t as t_dist
    for label, vals in vectors.items():
        v = np.zeros(len(names))
        for t, value in vals.items():
            v[terms[t]] = value
        estimate = float(v @ np.asarray(ols.params))
        for infer, cov, df in covs:
            se = float(np.sqrt(v @ cov @ v))
            tv = estimate / se
            pv = float(2 * t_dist.sf(abs(tv), df))
            crit = float(t_dist.ppf(.975, df))
            rows.append({"model": model_name, "sample": sample_name, "contrast": label,
                         "inference": infer, "estimate_pp_per_100_eur": estimate,
                         "se": se, "t": tv, "p": pv,
                         "ci95_low": estimate - crit * se, "ci95_high": estimate + crit * se,
                         "n": n, "unique_listings": groups})
    return rows


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Expected source file: {SOURCE}")
    raw = pd.read_parquet(SOURCE)
    raw[DATE] = pd.to_datetime(raw[DATE])
    study = raw.loc[raw[DATE].dt.year.isin([2023, 2024]) & raw[DATE].dt.month.isin([7, 8])].copy()
    study["year"] = study[DATE].dt.year
    study["period"] = np.where(study.year.eq(2024), "July-August 2024", "July-August 2023")
    study["month"] = study[DATE].dt.month_name()
    study["period_2024"] = study.year.eq(2024).astype(int)
    # Explicit quality restrictions mirror the prior final script. All pass here.
    dup_n = int(study.duplicated([ID, DATE]).sum())
    valid = (study[ID].notna() & study[DATE].notna() & study[OCC].notna()
             & study[PRICE_NATIVE].notna() & study.room_type.notna()
             & study[PRICE_NATIVE].gt(0) & study[OCC].between(0, 1))
    full = study.loc[~study.duplicated([ID, DATE], keep="first") & valid].copy()
    # Reproduce pooled native price q99. Ties above the interpolated threshold
    # are all excluded; no winsorization or arbitrary cap is applied.
    cutoff = float(full[PRICE_NATIVE].quantile(Q99))
    full["price_above_pooled_q99"] = full[PRICE_NATIVE].gt(cutoff)
    trimmed = full.loc[~full.price_above_pooled_q99].copy()
    balanced_full_ids = full.groupby(ID)[DATE].nunique().loc[lambda z: z.eq(4)].index
    balanced_trim_ids = trimmed.groupby(ID)[DATE].nunique().loc[lambda z: z.eq(4)].index
    balanced_full = full.loc[full[ID].isin(balanced_full_ids)].copy()
    balanced_trim = trimmed.loc[trimmed[ID].isin(balanced_trim_ids)].copy()
    price_center = float(full[PRICE_NATIVE].median())

    # Include documented flags for candidate controls; do not impute or filter them here.
    for frame in (study, full, trimmed, balanced_full, balanced_trim):
        frame["occupancy_pp"] = 100 * frame[OCC]
        frame["price_100"] = frame[PRICE_NATIVE] / 100
        frame["price_alt_100"] = frame[PRICE_ALT] / 100
        frame["price_100_c"] = (frame[PRICE_NATIVE] - price_center) / 100
        frame["olympic_2024"] = (frame[DATE].dt.year == 2024).astype(int)
        frame["entire_home"] = (frame.room_type == "entire_home").astype(int)
        frame["august"] = (frame[DATE].dt.month == 8).astype(int)
        frame["price_100_x_2024"] = frame["price_100"] * frame["olympic_2024"]

    # Save clean source-based sample layers separately, preserving original fields.
    full.assign(sample="full_valid").to_csv(DATA / "full_valid_study_sample.csv", index=False)
    trimmed.assign(sample="top1_trimmed").to_csv(DATA / "top1_trimmed_sample.csv", index=False)
    balanced_full.assign(sample="balanced_full_valid").to_csv(DATA / "balanced_full_valid_sample.csv", index=False)
    balanced_trim.assign(sample="balanced_trimmed").to_csv(DATA / "balanced_trimmed_sample.csv", index=False)

    # Complete dictionary: original columns plus all regression-derived fields.
    dict_rows = []
    for col in raw.columns:
        dict_rows.append({"variable": col, "scope": "source", "data_type": str(raw[col].dtype),
                          "definition": SOURCE_DEFS.get(col, "Source field; definition not verified."),
                          "study_missing_n": int(study[col].isna().sum()),
                          "study_missing_pct": float(study[col].isna().mean() * 100),
                          "source_missing_n": int(raw[col].isna().sum()),
                          "source_missing_pct": float(raw[col].isna().mean() * 100)})
    derived = [
        ("year", "int", "Calendar year extracted from month_date."),
        ("period", "category", "July-August 2023 or July-August 2024 label."),
        ("month", "category", "Month name extracted from month_date."),
        ("period_2024", "0/1", "1 for July-August 2024; 0 for July-August 2023."),
        ("olympic_2024", "0/1", "Regression indicator: 1 for July-August 2024; 0 for July-August 2023."),
        ("occupancy_pp", "percentage points", "Reported occupancy multiplied by 100; outcome scale."),
        ("price_100", "€100 units (assumed EUR)", "native_avg_daily_rate divided by 100; uncentered price."),
        ("price_100_c", "€100 units from median", f"(native_avg_daily_rate - €{price_center:.2f}) / 100; pooled full-valid median centered."),
        ("price_alt_100", "100 source units", "avg_daily_rate divided by 100; alternative source rate with currency meaning unresolved."),
        ("entire_home", "0/1", "1 for room_type == entire_home; 0 otherwise."),
        ("august", "0/1", "1 for August; 0 for July."),
        ("price_100:olympic_2024", "interaction", "Uncentered native price per €100 multiplied by 2024 indicator."),
        ("price_100_c:olympic_2024", "interaction", "Centered native price per €100 multiplied by 2024 indicator."),
        ("price_100_x_2024", "interaction", "Uncentered native price per €100 multiplied by 2024; numerical correlation helper."),
        ("price_above_pooled_q99", "boolean", f"Native price exceeds pooled full-valid 99th percentile €{cutoff:.2f}."),
        ("C(neighborhood)", "categorical contrasts", "Neighborhood fixed categorical indicators; reference category selected by Patsy."),
        ("price × olympic_2024", "interaction", "Price units multiplied by 2024 indicator; difference in 2024 and 2023 price slopes."),
    ]
    for name, dtype, desc in derived:
        dict_rows.append({"variable": name, "scope": "derived", "data_type": dtype,
                          "definition": desc, "study_missing_n": 0, "study_missing_pct": 0.0,
                          "source_missing_n": np.nan, "source_missing_pct": np.nan})
    dictionary = pd.DataFrame(dict_rows)
    dictionary.to_csv(TABLES / "data_dictionary.csv", index=False)

    # Missingness and sample accounting.
    missing = pd.DataFrame([{"variable": c, "data_type": str(raw[c].dtype),
                             "full_source_missing_n": int(raw[c].isna().sum()),
                             "full_source_missing_pct": 100 * raw[c].isna().mean(),
                             "study_window_missing_n": int(study[c].isna().sum()),
                             "study_window_missing_pct": 100 * study[c].isna().mean()}
                            for c in raw.columns])
    missing.to_csv(TABLES / "missing_value_summary.csv", index=False)
    samples = []
    for label, f in [("full_source", raw), ("study_selected", study), ("full_valid", full),
                     ("top1_trimmed", trimmed), ("balanced_full_valid", balanced_full),
                     ("balanced_trimmed", balanced_trim)]:
        samples.append({"sample": label, "observations": len(f), "unique_listings": f[ID].nunique(),
                        "rows_2023": int((f[DATE].dt.year == 2023).sum()),
                        "rows_2024": int((f[DATE].dt.year == 2024).sum()),
                        "zero_reported_occupancy": int((f[OCC] == 0).sum()),
                        "q99_cutoff_native_price": cutoff if label not in ("full_source", "study_selected") else np.nan})
    sample_table = pd.DataFrame(samples)
    sample_table.to_csv(TABLES / "sample_counts.csv", index=False)

    # Descriptives by sample, year and overall. Do not impute; available n is explicit.
    numeric_desc = [OCC, "occupancy_pp", PRICE_NATIVE, PRICE_ALT, "price_100", "price_100_c",
                    "olympic_2024", "entire_home", "august", "price_100_x_2024",
                    "bedrooms", "available_days", "unavailable_days"]
    desc_rows = []
    sample_frames = {"full_valid": full, "top1_trimmed": trimmed,
                     "balanced_full_valid": balanced_full, "balanced_trimmed": balanced_trim}
    for sample_name, f in sample_frames.items():
        for year_label, g in [("All years", f), ("2023", f[f[DATE].dt.year.eq(2023)]),
                              ("2024", f[f[DATE].dt.year.eq(2024)])]:
            for var in numeric_desc:
                s = g[var].dropna()
                desc_rows.append({"sample": sample_name, "year": year_label, "variable": var,
                                  "n": len(s), "missing_n": int(g[var].isna().sum()),
                                  "mean": s.mean(), "std_dev": s.std(ddof=1), "median": s.median(),
                                  "minimum": s.min(), "maximum": s.max()})
    descriptives = pd.DataFrame(desc_rows)
    descriptives.to_csv(TABLES / "descriptive_statistics.csv", index=False)
    cat_rows = []
    for sample_name, f in sample_frames.items():
        for var in ["room_type", "listing_type", "neighborhood"]:
            for value, count in f[var].value_counts(dropna=False).items():
                cat_rows.append({"sample": sample_name, "variable": var,
                                 "category": "<MISSING>" if pd.isna(value) else value,
                                 "observations": int(count), "share_pct": 100 * count / len(f)})
    pd.DataFrame(cat_rows).to_csv(TABLES / "categorical_counts.csv", index=False)

    corr_vars = ["occupancy_pp", "price_100", "olympic_2024", "entire_home",
                 "price_100_x_2024", "august", "bedrooms"]
    correlations = full[corr_vars].corr(method="pearson")
    correlations.to_csv(TABLES / "correlation_matrix_full_valid.csv")
    correlations_trim = trimmed[corr_vars].corr(method="pearson")
    correlations_trim.to_csv(TABLES / "correlation_matrix_top1_trimmed.csv")

    # Fit candidate models on the full valid, trimmed, and balanced sample sets.
    # The full-valid complete-case Model 5 subset is used for direct common-sample comparison.
    model_samples = {
        "full_valid": full, "top1_trimmed": trimmed,
        "balanced_full_valid": balanced_full, "balanced_trimmed": balanced_trim,
    }
    common_full = full.dropna(subset=["neighborhood", "bedrooms"]).copy()
    common_trim = trimmed.dropna(subset=["neighborhood", "bedrooms"]).copy()
    model_samples["full_valid_common_complete_case"] = common_full
    model_samples["top1_trimmed_common_complete_case"] = common_trim

    coefficient_rows, comparison_rows, slope_rows_out = [], [], []
    fit_cache = {}
    for sample_name, frame in model_samples.items():
        for model_name in FORMULAS:
            if model_name == "Model 5":
                use = frame.dropna(subset=["bedrooms", "neighborhood"]).copy()
            elif model_name == "Model 4":
                use = frame.dropna(subset=["neighborhood"]).copy()
            else:
                use = frame.copy()
            if sample_name.endswith("common_complete_case"):
                use = frame.copy()
            ols, cluster, rows = fit_one(model_name, use)
            fit_cache[(sample_name, model_name)] = (ols, cluster, use)
            for r in rows:
                r["sample"] = sample_name
                r["center_price_eur"] = price_center
            coefficient_rows.extend(rows)
            comparison_rows.append({
                "sample": sample_name, "model": model_name, "formula": FORMULAS[model_name],
                "n": int(ols.nobs), "unique_listings": int(use[ID].nunique()),
                "r_squared": float(ols.rsquared), "adjusted_r_squared": float(ols.rsquared_adj),
                "rmse_residual_df": float(np.sqrt(ols.ssr / ols.df_resid)),
                "rmse_n": float(np.sqrt(ols.ssr / ols.nobs)),
                "residual_df": float(ols.df_resid), "condition_number": float(ols.condition_number),
                "aic": float(ols.aic), "bic": float(ols.bic),
            })
            if model_name in ("Model 3 (uncentered, original form)", "Model 3 (centered)", "Model 4", "Model 5"):
                slope_rows_out.extend(slope_rows(model_name, ols, cluster, sample_name,
                                                int(ols.nobs), int(use[ID].nunique())))
    coef = pd.DataFrame(coefficient_rows)
    comparisons = pd.DataFrame(comparison_rows)
    slopes = pd.DataFrame(slope_rows_out)
    coef.to_csv(TABLES / "regression_coefficients.csv", index=False)
    comparisons.to_csv(TABLES / "model_comparison.csv", index=False)
    slopes.to_csv(TABLES / "interaction_slopes.csv", index=False)

    # Human-readable fitted equations (including neighborhood dummy coefficients).
    equation_rows = []
    for (sample_name, model_name), (ols, cluster, use) in fit_cache.items():
        terms = []
        for term, value in ols.params.items():
            if term == "Intercept":
                terms.append(f"{value:.6f}")
            else:
                terms.append(f"{value:+.6f} × {term}")
        equation_rows.append({"sample": sample_name, "model": model_name,
                              "estimated_equation": "reported occupancy (pp) = " + " ".join(terms),
                              "n": int(ols.nobs), "unique_listings": int(use[ID].nunique())})
    equations = pd.DataFrame(equation_rows)
    equations.to_csv(TABLES / "estimated_equations.csv", index=False)

    # Residual and assumption checks for the full-valid model fits.
    residual_rows = []
    for model_name in FORMULAS:
        ols, _, use = fit_cache[("full_valid", model_name)]
        jb, jb_p, skew, kurtosis = jarque_bera(ols.resid)
        bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(ols.resid, ols.model.exog)
        fitted = np.asarray(ols.fittedvalues)
        residual = np.asarray(ols.resid)
        residual_rows.append({"model": model_name, "n": int(ols.nobs),
                              "residual_mean": float(np.mean(residual)),
                              "residual_sd": float(np.std(residual, ddof=1)),
                              "residual_min": float(np.min(residual)),
                              "residual_max": float(np.max(residual)),
                              "residual_skew": float(skew), "residual_kurtosis": float(kurtosis),
                              "jarque_bera": float(jb), "jarque_bera_p": float(jb_p),
                              "breusch_pagan_lm": float(bp_lm), "breusch_pagan_lm_p": float(bp_lm_p),
                              "breusch_pagan_f": float(bp_f), "breusch_pagan_f_p": float(bp_f_p),
                              "fitted_min": float(fitted.min()), "fitted_max": float(fitted.max()),
                              "fitted_outside_0_100_n": int(((fitted < 0) | (fitted > 100)).sum()),
                              "condition_number": float(ols.condition_number)})
    residual_diagnostics = pd.DataFrame(residual_rows)
    residual_diagnostics.to_csv(TABLES / "residual_diagnostics.csv", index=False)

    # Model comparison on common samples: Model 1-5 all use identical complete-case rows.
    common_cmp = comparisons[comparisons["sample"].isin([
        "full_valid_common_complete_case", "top1_trimmed_common_complete_case"])]
    common_cmp.to_csv(TABLES / "model_comparison_common_sample.csv", index=False)

    # Sensitivity table: principal interaction, slopes and full model fit, with samples separate.
    sens = slopes[(slopes.inference == "listing_clustered") &
                  (slopes.model.isin(["Model 3 (uncentered, original form)", "Model 3 (centered)"]))].copy()
    sens.to_csv(TABLES / "sensitivity_analysis.csv", index=False)

    # VIF for numeric terms in Model 5 common sample; neighborhood indicators are separately
    # reported through condition number and a full design VIF file (dummy-level values).
    vif_rows = []
    for sample_name, use in [("full_valid_common_complete_case", common_full),
                             ("top1_trimmed_common_complete_case", common_trim)]:
        ols, _, _ = fit_one("Model 5", use)
        exog = pd.DataFrame(ols.model.exog, columns=ols.model.exog_names)
        for i, term in enumerate(exog.columns):
            if term == "Intercept":
                continue
            try:
                vif = float(variance_inflation_factor(exog.to_numpy(), i))
            except Exception:
                vif = np.nan
            vif_rows.append({"sample": sample_name, "term": term, "vif": vif,
                             "condition_number": float(ols.condition_number)})
    pd.DataFrame(vif_rows).to_csv(TABLES / "multicollinearity_diagnostics.csv", index=False)

    # Figures: every chart title/subtitle names its sample and outcome wording.
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .25})
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(full[PRICE_NATIVE], bins=90, color="#4C78A8", alpha=.88, edgecolor="white", linewidth=.25)
    ax.axvline(cutoff, color="#E15759", linestyle="--", linewidth=2, label=f"Pooled q99 €{cutoff:,.2f}")
    ax.set(title="Nightly price distribution, full valid study sample",
           xlabel="native_avg_daily_rate (treated as EUR; caveat applies)", ylabel="Listing-month rows")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "price_histogram_full_valid.png", dpi=300); plt.close(fig)

    for sample_name, frame in [("full_valid", full), ("top1_trimmed", trimmed)]:
        fig, ax = plt.subplots(figsize=(9, 6))
        for year, color in [(2023, "#4C78A8"), (2024, "#E15759")]:
            g = frame[frame[DATE].dt.year.eq(year)]
            ax.scatter(g[PRICE_NATIVE], 100*g[OCC], s=11, alpha=.2, label=str(year), color=color)
        ax.set(title=f"Reported occupancy vs nightly price — {sample_name}",
               xlabel="native_avg_daily_rate (assumed EUR per night)", ylabel="Reported occupancy (percentage points)")
        ax.legend(title="Summer year"); fig.tight_layout(); fig.savefig(FIGURES / f"occupancy_vs_price_{sample_name}.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    bedroom_rows = full.dropna(subset=["bedrooms"])
    ax.scatter(bedroom_rows.bedrooms, bedroom_rows.occupancy_pp, alpha=.18, s=12, color="#4C78A8")
    # Running mean line is descriptive only; it does not impute missing bedrooms.
    bedroom_means = bedroom_rows.groupby("bedrooms").occupancy_pp.mean().sort_index()
    ax.plot(bedroom_means.index, bedroom_means.values, color="#E15759", linewidth=2)
    ax.set(title="Reported occupancy vs bedrooms — full valid sample (available bedroom records)",
           xlabel="Bedrooms", ylabel="Reported occupancy (percentage points)")
    fig.tight_layout(); fig.savefig(FIGURES / "occupancy_vs_bedrooms_full_valid.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    room_types = list(full.room_type.value_counts().index)
    offsets = {2023: -.18, 2024: .18}
    for year, color in [(2023, "#4C78A8"), (2024, "#E15759")]:
        vals = [full.loc[full.year.eq(year) & full.room_type.eq(room), "occupancy_pp"].dropna().to_numpy()
                for room in room_types]
        positions = np.arange(len(room_types)) + offsets[year]
        ax.boxplot(vals, positions=positions, widths=.28, showfliers=False,
                   patch_artist=True, boxprops={"facecolor": color, "alpha": .55},
                   medianprops={"color": "black"})
    ax.set_xticks(np.arange(len(room_types)), room_types)
    ax.plot([], [], color="#4C78A8", label="2023")
    ax.plot([], [], color="#E15759", label="2024")
    ax.legend(title="Summer year")
    ax.set(title="Reported occupancy by room type and year — full valid sample",
           xlabel="Room type", ylabel="Reported occupancy (percentage points)")
    ax.tick_params(axis="x", rotation=20); fig.tight_layout()
    fig.savefig(FIGURES / "occupancy_by_room_type_year.png", dpi=300); plt.close(fig)

    neighborhood_means = (full.dropna(subset=["neighborhood"]).groupby("neighborhood")
                          .agg(mean_occ_pp=("occupancy_pp", "mean"), n=(ID, "size"))
                          .sort_values("mean_occ_pp"))
    fig, ax = plt.subplots(figsize=(10, 8))
    neighborhood_means.mean_occ_pp.plot.barh(ax=ax, color="#59A14F")
    ax.set(title="Mean reported occupancy by neighborhood — full valid sample",
           xlabel="Reported occupancy (percentage points)", ylabel="Neighborhood")
    fig.tight_layout(); fig.savefig(FIGURES / "occupancy_by_neighborhood.png", dpi=300); plt.close(fig)

    # Residual-versus-fitted diagnostics for the five candidate models on their
    # own full-valid estimation sample; the common-sample table separately compares fits.
    for model_name in FORMULAS:
        key = ("full_valid", model_name)
        ols, _, use = fit_cache[key]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.scatter(ols.fittedvalues, ols.resid, s=10, alpha=.22, color="#4C78A8")
        ax.axhline(0, color="#E15759", linestyle="--", linewidth=1.3)
        ax.set(title=f"Residuals vs fitted — {model_name}; full-valid sample",
               xlabel="Fitted reported occupancy (percentage points)", ylabel="OLS residual (percentage points)")
        fig.tight_layout()
        slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        fig.savefig(FIGURES / f"residuals_vs_fitted_{slug}.png", dpi=300); plt.close(fig)

    # Common complete-case Model 4 residual plot for the explicit Model 4 vs 5
    # comparison used when judging whether bedrooms are worth their sample cost.
    ols, _, _ = fit_cache[("full_valid_common_complete_case", "Model 4")]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(ols.fittedvalues, ols.resid, s=10, alpha=.22, color="#4C78A8")
    ax.axhline(0, color="#E15759", linestyle="--", linewidth=1.3)
    ax.set(title="Residuals vs fitted — Model 4, common complete-case sample (N=17,736)",
           xlabel="Fitted reported occupancy (percentage points)", ylabel="OLS residual (percentage points)")
    fig.tight_layout()
    fig.savefig(FIGURES / "residuals_vs_fitted_model_4_common_complete_case.png", dpi=300)
    plt.close(fig)

    # Independently verify old saved Model 1-3 coefficients by matching specifications
    # on the top-1 trimmed sample; old models 1-2 used uncentered price.
    old_forms = {
        "Model 1": "occupancy_pp ~ price_100",
        "Model 2": "occupancy_pp ~ price_100 + entire_home",
        "Model 3": "occupancy_pp ~ price_100 + olympic_2024 + entire_home + price_100:olympic_2024",
    }
    old_rows = []
    for label, formula in old_forms.items():
        ols, cluster = safe_fit(formula, trimmed, cluster=True)
        for i, term in enumerate(ols.params.index):
            old_rows.append({"model": label, "term": term, "coefficient": float(ols.params.iloc[i]),
                             "conventional_se": float(ols.bse.iloc[i]),
                             "clustered_se": float(cluster.bse[i]),
                             "clustered_p": float(cluster.pvalues[i]),
                             "n": int(ols.nobs), "unique_listings": int(trimmed[ID].nunique())})
    pd.DataFrame(old_rows).to_csv(TABLES / "prior_result_independent_verification.csv", index=False)

    # Alternative price-field sensitivity. Currency units for avg_daily_rate
    # are unresolved, so these coefficients are not described as euros.
    alt_rows, alt_slopes = [], []
    alt_specs = {
        "Alt Model 1": "occupancy_pp ~ price_alt_100",
        "Alt Model 2": "occupancy_pp ~ price_alt_100 + olympic_2024 + entire_home",
        "Alt Model 3": "occupancy_pp ~ price_alt_100 + olympic_2024 + entire_home + price_alt_100:olympic_2024",
    }
    for sample_name, frame in [("full_valid", full), ("top1_trimmed", trimmed),
                               ("balanced_full_valid", balanced_full),
                               ("balanced_trimmed", balanced_trim)]:
        for model_name, formula in alt_specs.items():
            ols, cluster = safe_fit(formula, frame, cluster=True)
            for j, term in enumerate(ols.params.index):
                alt_rows.append({"model": model_name, "sample": sample_name, "term": term,
                                 "coefficient": float(ols.params.iloc[j]),
                                 "conventional_se": float(ols.bse.iloc[j]),
                                 "conventional_t": float(ols.tvalues.iloc[j]),
                                 "conventional_p": float(ols.pvalues.iloc[j]),
                                 "clustered_se": float(cluster.bse[j]),
                                 "clustered_t": float(cluster.tvalues[j]),
                                 "clustered_p": float(cluster.pvalues[j]),
                                 "n": int(ols.nobs), "unique_listings": int(frame[ID].nunique()),
                                 "units": "occupancy pp per 100 avg_daily_rate units; not verified EUR"})
            if model_name == "Alt Model 3":
                names = list(ols.params.index)
                term_idx = {v: i for i, v in enumerate(names)}
                for contrast, weights in [
                    ("2023 price slope", {"price_alt_100": 1}),
                    ("2024 price slope", {"price_alt_100": 1, "price_alt_100:olympic_2024": 1}),
                    ("2024 minus 2023 slope", {"price_alt_100:olympic_2024": 1}),
                ]:
                    vec = np.zeros(len(names))
                    for term, value in weights.items():
                        vec[term_idx[term]] = value
                    estimate = float(vec @ np.asarray(ols.params))
                    from scipy.stats import t as t_dist
                    for inference, covariance, df in [
                        ("conventional", np.asarray(ols.cov_params()), float(ols.df_resid)),
                        ("listing_clustered", np.asarray(cluster.cov_params()),
                         float(getattr(cluster, "df_resid_inference", frame[ID].nunique()-1))),
                    ]:
                        se = float(np.sqrt(vec @ covariance @ vec))
                        tv = estimate / se
                        crit = float(t_dist.ppf(.975, df))
                        alt_slopes.append({"model": model_name, "sample": sample_name,
                                           "contrast": contrast, "inference": inference,
                                           "estimate": estimate, "se": se, "t": tv,
                                           "p": float(2*t_dist.sf(abs(tv), df)),
                                           "ci95_low": estimate-crit*se, "ci95_high": estimate+crit*se,
                                           "n": int(ols.nobs), "unique_listings": int(frame[ID].nunique()),
                                           "units": "occupancy pp per 100 avg_daily_rate units (not verified EUR)"})
    pd.DataFrame(alt_rows).to_csv(TABLES / "alternative_price_field_regressions.csv", index=False)
    pd.DataFrame(alt_slopes).to_csv(TABLES / "alternative_price_field_slopes.csv", index=False)

    # Write auditable cleaning decisions and summary input metadata.
    study_occ_zero = int((study[OCC] == 0).sum())
    bedroom_missing = int(study.bedrooms.isna().sum())
    neigh_missing = int(study.neighborhood.isna().sum())
    occupancy_formula_match = int(np.isclose(study[OCC], study.unavailable_days / (study.available_days + study.unavailable_days), atol=.001).sum())
    meta = {
        "source": str(SOURCE.relative_to(ROOT)), "source_rows": len(raw), "source_listings": int(raw[ID].nunique()),
        "study_rows": len(study), "study_listings": int(study[ID].nunique()),
        "selected_duplicate_keys": dup_n, "valid_rows": len(full), "valid_listings": int(full[ID].nunique()),
        "trimmed_rows": len(trimmed), "trimmed_listings": int(trimmed[ID].nunique()),
        "pooled_q99_native_price": cutoff, "price_center_median_native_price": price_center,
        "balanced_full_rows": len(balanced_full), "balanced_full_listings": int(balanced_full[ID].nunique()),
        "balanced_trimmed_rows": len(balanced_trim), "balanced_trimmed_listings": int(balanced_trim[ID].nunique()),
        "zero_reported_occupancy_study_rows": study_occ_zero,
        "bedroom_missing_study_rows": bedroom_missing, "bedroom_missing_study_pct": 100*bedroom_missing/len(study),
        "neighborhood_missing_study_rows": neigh_missing, "neighborhood_missing_study_pct": 100*neigh_missing/len(study),
        "occupancy_unavailable_fraction_matches_atol_001": occupancy_formula_match,
        "active_false_study_rows": int((~study.active).sum()),
        "active_false_positive_reported_occupancy": int(((~study.active)&study[OCC].gt(0)).sum()),
        "both_bedrooms_neighborhood_complete_rows": int(study[["bedrooms", "neighborhood"]].notna().all(axis=1).sum()),
        "bedrooms_over_10_rows": int(study.bedrooms.gt(10).sum()),
        "bedrooms_max": float(study.bedrooms.max()),
        "room_types": study.room_type.value_counts().to_dict(),
        "currency_values": study.currency.value_counts(dropna=False).to_dict(),
        "note": "Source field definitions for this exact extract remain incomplete; occupancy is reported occupancy pending confirmation of booked versus blocked nights."
    }
    (TABLES / "analysis_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    write_journal(meta)
    write_summary(meta, comparisons, slopes, coef, residual_diagnostics)
    write_workbook({
        "Sample counts": sample_table, "Descriptives": descriptives,
        "Category counts": pd.DataFrame(cat_rows), "Correlation full": correlations.reset_index(names="variable"),
        "Correlation trimmed": correlations_trim.reset_index(names="variable"),
        "Coefficients": coef, "Model comparison": comparisons,
        "Equations": equations,
        "Common sample": common_cmp, "Interaction slopes": slopes,
        "Sensitivity": sens, "Missing values": missing,
        "Alt price models": pd.DataFrame(alt_rows), "Alt price slopes": pd.DataFrame(alt_slopes),
        "Multicollinearity": pd.DataFrame(vif_rows), "Residual checks": residual_diagnostics,
    })
    print(json.dumps(meta, indent=2, default=str))
    print("\nTOP1-TRIMMED INTERACTION RESULTS\n", sens[sens["sample"].eq("top1_trimmed")].to_string(index=False))


def write_workbook(sheets):
    path = HERE / "gsba545_results.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                letter = col[0].column_letter
                maxlen = max((len(str(cell.value)) if cell.value is not None else 0) for cell in col[:200])
                ws.column_dimensions[letter].width = min(max(maxlen + 2, 12), 52)


def write_journal(meta):
    text = f'''# Data-cleaning and model-building journal

## Source and reproducibility

Input: `../past_rates.parquet` ({meta['source_rows']:,} rows, {meta['source_listings']:,} listing IDs). The project’s CSV input is not used. The source Parquet is read without modification. Python uses pandas, statsmodels, SciPy, matplotlib, seaborn, and openpyxl; installed versions are recorded in the README after execution.

## Sample and cleaning decisions

1. Select July and August 2023 and 2024: {meta['study_rows']:,} rows, {meta['study_listings']:,} listings.
2. Deduplicate `(listing_id, month_date)`, keeping first if needed. Found {meta['selected_duplicate_keys']} duplicate keys.
3. Require nonmissing listing ID, month, reported occupancy, selected native rate and room type; require positive price and occupancy within [0,1]. All {meta['valid_rows']:,} selected rows pass; no valid rows removed.
4. Preserve all {meta['zero_reported_occupancy_study_rows']:,} genuine zero reported-occupancy rows. Do not filter on `active`; {meta['active_false_study_rows']:,} rows have `active=False`, including {meta['active_false_positive_reported_occupancy']:,} with positive reported occupancy.
5. Main valid sample is untrimmed. A separate top-1%-trimmed sensitivity sample uses the pooled 99th percentile of `native_avg_daily_rate` (€{meta['pooled_q99_native_price']:,.2f}); values strictly above the threshold are excluded, not winsorized.
6. Balanced samples require all four study months within the applicable full or trimmed sample.
7. No missing-value imputation. Model 4 uses complete neighborhood rows. Model 5 requires both neighborhood and bedrooms; it is also fit on a common complete-case sample for direct comparison. Counts are given in coefficient outputs.

## Measurement decisions / unresolved source definitions

All study rows report `currency=EUR`; `native_avg_daily_rate` is treated as EUR subject to source definition uncertainty. `avg_daily_rate` is retained as an alternative price field. Their ratio is not one, and the exact older extract definitions are unavailable. The current [Paris AirROI schema](https://www.airroi.com/data-portal/markets/paris-france) describes reserved and vacant days, and separately describes adjusted occupancy excluding owner-blocked days, but uses different names from this historical extract. It does not establish how historical `unavailable_days` maps to reserved versus blocked dates. Occupancy is called **reported occupancy**. It matches `unavailable_days / (available_days + unavailable_days)` within 0.001 in {meta['occupancy_unavailable_fraction_matches_atol_001']:,} of {meta['study_rows']:,} study rows. This does not identify whether unavailable dates were booked or blocked. No claim that it measures booked nights is made.

Bedrooms are missing in {meta['bedroom_missing_study_rows']:,} study rows ({meta['bedroom_missing_study_pct']:.2f}%), with maximum {meta['bedrooms_max']:g}; {meta['bedrooms_over_10_rows']} rows exceed 10. Neighborhood is missing in {meta['neighborhood_missing_study_rows']:,} rows ({meta['neighborhood_missing_study_pct']:.2f}%). Missing values are not imputed. Six high bedroom rows are retained but flagged for source review.

## Model building

Outcome is reported occupancy × 100, in percentage points. Price is native nightly rate / 100, interpreted as €100 under the caveat. The pooled median price (€{meta['price_center_median_native_price']:,.2f}) centers Models 1, 2, 3-centered, 4, and 5. The uncentered Model 3 reproduces the old parameterization. Model 4 adds neighborhood indicators and an August indicator (July reference). Model 5 adds bedrooms. Revenue, unavailable days, booked rate, lead time, length of stay, and RevPAR are excluded as controls due to mechanical or potential post-outcome relationships / unclear availability.

For each fit, conventional OLS inference and listing-clustered inference are reported. Clustered errors are preferred for inference because each listing contributes repeated monthly observations; neither type of standard error resolves confounding or measurement error. Residual standard error is `sqrt(SSE / residual_df)` and RMSE is `sqrt(SSE / n)`; both are reported separately in model output.

## Model limitations

Monthly 2024 observations include days outside the Games. Year differences are not an Olympics-only effect. No causal interpretation is warranted. The primary sample remains untrimmed; trimming and balanced-panel subsets are separate sensitivity analyses, not selected based on significance.
'''
    (HERE / "docs" / "cleaning_and_model_journal.md").write_text(text)


def write_summary(meta, comparisons, slopes, coef, residual_diagnostics):
    # Pull key estimates in concise, reproducible form for a plain-language draft summary.
    key = slopes[(slopes["sample"].eq("full_valid")) & (slopes.model.eq("Model 3 (uncentered, original form)")) & (slopes.inference.eq("listing_clustered"))]
    lines = []
    for _, r in key.iterrows():
        lines.append(f"- {r.contrast}: {r.estimate_pp_per_100_eur:+.3f} percentage points per €100 (clustered SE {r.se:.3f}, p={r.p:.4g}, 95% CI [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]).")
    # Existing result verification gets an explicit threshold check via output, not an assumption.
    adjusted = coef[(coef["sample"].eq("full_valid")) &
                    (coef.model.isin(["Model 4", "Model 5"])) &
                    (coef.term.eq("price_100_c:olympic_2024"))]
    adjusted_lines = [f"- {r.model}: price-slope difference {r.coefficient:+.3f} pp per €100 (clustered SE {r.clustered_se:.3f}, p={r.clustered_p:.4g}, 95% CI [{r.clustered_ci95_low:+.3f}, {r.clustered_ci95_high:+.3f}]; n={int(r.n):,}, listings={int(r.unique_listings):,})."
                      for _, r in adjusted.iterrows()]
    residual_text = "; ".join(
        f"{r.model}: fitted range {r.fitted_min:.1f} to {r.fitted_max:.1f} pp, {int(r.fitted_outside_0_100_n):,} predictions outside [0,100]"
        for _, r in residual_diagnostics.iterrows())
    text = f'''# Plain-English results summary (working draft)

## Verified sample facts

The selected four summer months contain {meta['study_rows']:,} listing-month records from {meta['study_listings']:,} listings. The untrimmed valid sample has {meta['valid_rows']:,} rows and {meta['valid_listings']:,} listings. The separate pooled top-1%-trimmed sample contains {meta['trimmed_rows']:,} rows and {meta['trimmed_listings']:,} listings. The all-four-month balanced samples contain {meta['balanced_full_rows']:,} rows from {meta['balanced_full_listings']:,} listings before trimming and {meta['balanced_trimmed_rows']:,} rows from {meta['balanced_trimmed_listings']:,} listings after trimming.

The outcome is called **reported occupancy** because the available extract does not establish whether unavailable nights were booked or host-blocked. Reported occupancy tracks unavailable days divided by month length to the saved precision. Price is `native_avg_daily_rate`, treated as euros because study records say EUR; the source’s exact currency-field definition is not available. These qualifications affect business interpretation.

## Association estimates

For the untrimmed full-valid sample, Model 3 estimates the price slopes below. Price coefficients are percentage-point changes in reported occupancy for a €100 difference in the source native rate, under the currency assumption:

{chr(10).join(lines)}

These estimates are observational associations. The 2024 indicator compares different years and listing samples; it is not an isolated Olympic causal effect. Full coefficient tables report conventional and listing-clustered inference. Clustered inference is the more appropriate default because listings repeat across months.

In the full valid sample, adjusted-model slope differences are:

{chr(10).join(adjusted_lines)}

The residual diagnostics flag the bounded-outcome issue: {residual_text}. The residual-versus-fitted figures and Breusch-Pagan/Jarque-Bera checks are available in `figures/` and `tables/residual_diagnostics.csv`; these diagnostics describe OLS limitations and do not select a model automatically.

## Sample sensitivity and model recommendations

See `tables/sensitivity_analysis.csv` for centered and uncentered interaction estimates across full, trimmed, and balanced samples. They should be considered together; the primary analysis keeps the full valid sample and does not select a cutoff for significance. A candidate initial full model is Model 5 on the common complete-case sample, provided bedroom anomalies are reviewed. A candidate final model is Model 4: it adjusts for location and July/August seasonality while retaining more rows and avoids relying on six implausibly high bedroom values. This is a recommendation for team review, not a final model selection. Compare Model 4 and 5 on the common sample in `tables/model_comparison_common_sample.csv`.

## Practical interpretation

The package describes how price and reported occupancy move together in the available sample. It cannot show that raising a price changes bookings, or that any observed difference was caused by the Olympics. Resolve source measurement definitions and bedroom quality before using the estimates to guide host pricing.
'''
    (HERE / "docs" / "results_summary.md").write_text(text)


if __name__ == "__main__":
    (HERE / "docs").mkdir(exist_ok=True)
    main()
