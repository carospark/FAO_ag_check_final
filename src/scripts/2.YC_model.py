import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pkg import nakagawa_r2
import os
import re


def p_to_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    if p < 0.1:   return '+'
    return ''

def p_display(p):
    if p < 0.001: return r"$<$0.001"
    return f"{p:.3f}".rstrip('0').rstrip('.')

def ci_fmt(lo, hi, ndigits=2):
    return f"{lo:.{ndigits}f} – {hi:.{ndigits}f}"

def clean_whichlag(term):
    m = re.search(r"C\(whichlag.*?\)\[T\.(.+?)\]$", term)
    if m:
        return f"Offset ({m.group(1)})"
    return term

def clean_crop(term):
    m = re.search(r"C\(cropname\)\[T\.(.+?)\]$", term)
    if m:
        return m.group(1)
    return term

NICE = {
    "Intercept": "Intercept",
    "avg_gdp_z": "Avg GDP per capita (log scale)",
    "flag_pct_z": "Survey flag pct",
    "cropland_fraction_z": "Cropland fraction",
    "total_harvarea_z": "Total harvested area",
    "whichlag": "Offset (year ± 1)"
}


def fit_and_emit_table(df, dep_var, header_math):
    """Fit the mixed-effects model with `dep_var` as outcome and print a LaTeX table."""
    formula = f"{dep_var} ~ avg_gdp_z + flag_pct_z + whichlag + total_harvarea_z + cropland_fraction_z"
    res = smf.mixedlm(formula, df, groups="cropname").fit()

    params = res.fe_params
    bse    = res.bse_fe
    conf   = res.conf_int().loc[params.index]
    conf.columns = ["lo", "hi"]
    tvals  = params / bse
    pvals  = res.pvalues.loc[params.index] if hasattr(res, "pvalues") else np.nan

    fe = (
        pd.DataFrame({
            "term": params.index,
            "est": params.values,
            "se": bse.values,
            "t": tvals.values,
            "p": pvals.values
        })
        .merge(conf, left_on="term", right_index=True, how="left")
    )

    is_whichlag = fe["term"].str.contains(r"^C\(whichlag")
    fe_intercept = fe[fe["term"] == "Intercept"]
    fe_main      = fe[(fe["term"] != "Intercept") & (~is_whichlag)]
    fe_lags      = fe[is_whichlag]
    ordered = pd.concat([fe_intercept, fe_main, fe_lags], ignore_index=True)

    rows = []
    for _, r in ordered.iterrows():
        term = r["term"]
        label = NICE.get(term, term)
        if term.startswith("C(whichlag"):
            label = clean_whichlag(term)
        stars = p_to_stars(r["p"])
        est_s = f"{r['est']:.2f} {stars}".rstrip()
        ci_s  = ci_fmt(r["lo"], r["hi"], ndigits=2)
        p_s   = p_display(r["p"])
        rows.append((label, est_s, ci_s, p_s))

    sigma2 = float(res.scale)
    try:
        tau00 = float(np.asarray(res.cov_re)[0, 0])
    except Exception:
        tau00 = np.nan
    icc = tau00 / (tau00 + sigma2) if np.isfinite(tau00) else np.nan
    n_groups = int(df["cropname"].nunique())
    n_obs    = int(len(res.model.endog))
    r2_marg, r2_cond = nakagawa_r2(res)

    def fmt_or_blank(x):
        return "" if (x is None or (isinstance(x, float) and not np.isfinite(x))) else f"{x:.3f}"

    latex_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\begin{tabular}{l l l l}",
        r"\toprule",
        fr"\multicolumn{{4}}{{c}}{{{header_math}}} \\",
        r"\midrule",
        r"\textbf{Predictors} & \textbf{Estimates} & \textbf{CI} & \textbf{p} \\",
        r"\midrule",
    ]
    for label, est_s, ci_s, p_s in rows:
        latex_lines.append(f"{label} & {est_s} & {ci_s} & {p_s} \\\\")
    latex_lines += [
        r"\midrule",
        r"\textbf{Random Effects} & & & \\",
        fr"$\sigma^2$ & {fmt_or_blank(sigma2)} & & \\",
        fr"$\tau_{{00}}$ cropname & {fmt_or_blank(tau00)} & & \\",
        fr"ICC & {fmt_or_blank(icc)} & & \\",
        fr"N cropname & {n_groups} & & \\",
        fr"Observations & {n_obs} & & \\",
        fr"Marginal R2 / Conditional R2 & {fmt_or_blank(r2_marg)} \, / \, {fmt_or_blank(r2_cond)} & & \\",
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize $^{+}$ p $<0.1$ \quad $^{*}$ p $<0.05$ \quad $^{**}$ p $<0.01$ \quad $^{***}$ p $<0.001$} \\",
        r"\end{tabular}",
        r"\end{table}",
    ]
    print("\n".join(latex_lines))


def fit_and_emit_table_fe(df, dep_var, header_math):
    """Same specification as `fit_and_emit_table`, but crop enters as a FIXED
    effect (OLS with `C(cropname)` dummies) rather than a random intercept.
    """
    formula = (f"{dep_var} ~ avg_gdp_z + flag_pct_z + whichlag "
               f"+ total_harvarea_z + cropland_fraction_z + C(cropname)")
    res = smf.ols(formula, df).fit()

    conf = res.conf_int()
    conf.columns = ["lo", "hi"]
    fe = (
        pd.DataFrame({
            "term": res.params.index,
            "est":  res.params.values,
            "se":   res.bse.values,
            "p":    res.pvalues.values,
        })
        .merge(conf, left_on="term", right_index=True, how="left")
    )

    is_crop      = fe["term"].str.contains(r"^C\(cropname")
    fe_intercept = fe[fe["term"] == "Intercept"]
    fe_main      = fe[(fe["term"] != "Intercept") & (~is_crop)]
    fe_crop      = fe[is_crop]

    def build_rows(block):
        out = []
        for _, r in block.iterrows():
            term = r["term"]
            label = clean_crop(term) if term.startswith("C(cropname") else NICE.get(term, term)
            stars = p_to_stars(r["p"])
            est_s = f"{r['est']:.2f} {stars}".rstrip()
            ci_s  = ci_fmt(r["lo"], r["hi"], ndigits=2)
            out.append((label, est_s, ci_s, p_display(r["p"])))
        return out

    main_rows = build_rows(pd.concat([fe_intercept, fe_main], ignore_index=True))
    crop_rows = build_rows(fe_crop)

    # The crop level patsy dropped is the reference category.
    present = {clean_crop(t) for t in fe_crop["term"]}
    ref     = sorted(set(df["cropname"].astype(str)) - present)
    ref     = ref[0] if ref else "?"
    n_obs   = int(res.nobs)

    latex_lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\begin{tabular}{l l l l}",
        r"\toprule",
        fr"\multicolumn{{4}}{{c}}{{{header_math}}} \\",
        r"\midrule",
        r"\textbf{Predictors} & \textbf{Estimates} & \textbf{CI} & \textbf{p} \\",
        r"\midrule",
    ]
    for label, est_s, ci_s, p_s in main_rows:
        latex_lines.append(f"{label} & {est_s} & {ci_s} & {p_s} \\\\")
    latex_lines += [
        r"\midrule",
        fr"\textbf{{Crop fixed effects}} & \multicolumn{{3}}{{l}}{{\footnotesize reference: {ref}}} \\",
    ]
    for label, est_s, ci_s, p_s in crop_rows:
        latex_lines.append(f"{label} & {est_s} & {ci_s} & {p_s} \\\\")
    latex_lines += [
        r"\midrule",
        r"\textbf{Model fit} & & & \\",
        fr"R$^2$ / adj. R$^2$ & {res.rsquared:.3f} \, / \, {res.rsquared_adj:.3f} & & \\",
        fr"N cropname & {int(df['cropname'].nunique())} & & \\",
        fr"Observations & {n_obs} & & \\",
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize $^{+}$ p $<0.1$ \quad $^{*}$ p $<0.05$ \quad $^{**}$ p $<0.01$ \quad $^{***}$ p $<0.001$} \\",
        r"\end{tabular}",
        r"\end{table}",
    ]
    print("\n".join(latex_lines))


def gdp_only_supplement(df, dep_var="r2"):
    """Supplementary check for the Discussion claim that GDP's partial effect
    understates its total association with survey--satellite correspondence."""
    full_formula = (f"{dep_var} ~ avg_gdp_z + flag_pct_z + whichlag "
                    f"+ total_harvarea_z + cropland_fraction_z")
    red_formula  = f"{dep_var} ~ avg_gdp_z"

    full = smf.mixedlm(full_formula, df, groups="cropname").fit()
    red  = smf.mixedlm(red_formula,  df, groups="cropname").fit()

    def grab(res):
        est = res.fe_params["avg_gdp_z"]
        se  = res.bse_fe["avg_gdp_z"]
        ci  = res.conf_int().loc["avg_gdp_z"]
        p   = res.pvalues["avg_gdp_z"]
        return est, se, float(ci[0]), float(ci[1]), p

    fe = grab(full)
    re = grab(red)
    pct = (re[0] - fe[0]) / fe[0] * 100.0

    print("% ===== SUPPLEMENT: GDP-only model (avg_gdp_z as sole predictor) =====")
    print(f"Outcome: {dep_var}   (crop random intercept retained in both models)\n")
    header = f"{'Model':<34}{'Estimate':>10}{'SE':>9}{'95% CI':>18}{'p':>9}"
    print(header)
    print("-" * len(header))
    print(f"{'Full (all predictors)':<34}{fe[0]:>10.4f}{fe[1]:>9.4f}"
          f"{ci_fmt(fe[2], fe[3], 4):>18}{fe[4]:>9.3f}")
    print(f"{'GDP-only (+ crop control)':<34}{re[0]:>10.4f}{re[1]:>9.4f}"
          f"{ci_fmt(re[2], re[3], 4):>18}{re[4]:>9.3f}")
    print("-" * len(header))
    print(f"\nGDP coefficient grows by {pct:.1f}% when the other predictors are removed "
          f"({fe[0]:.4f} -> {re[0]:.4f}).")

    ### LaTeX version for the supplement (3-decimal precision so the growth from
    ### the partial to the total association is legible).
    def _row(label, g):
        est_s = f"{g[0]:.3f} {p_to_stars(g[4])}".rstrip()
        return f"{label} & {est_s} & {ci_fmt(g[2], g[3], 3)} & {p_display(g[4])} \\\\"

    latex = [
        r"\begin{table}[H]",
        r"\centering",
        r"\begin{tabular}{l l l l}",
        r"\toprule",
        r"\multicolumn{4}{c}{Partial vs.\ total association of GDP per capita with $\rho^2_{VS}$} \\",
        r"\midrule",
        r"\textbf{Model} & \textbf{Estimate} & \textbf{95\% CI} & \textbf{p} \\",
        r"\midrule",
        _row("Full model (all predictors)", fe),
        _row("GDP only (crop intercept retained)", re),
        r"\bottomrule",
        r"\multicolumn{4}{l}{\footnotesize $^{+}$ p $<0.1$ \quad $^{*}$ p $<0.05$ "
        r"\quad $^{**}$ p $<0.01$ \quad $^{***}$ p $<0.001$} \\",
        r"\end{tabular}",
        (r"\caption{Partial versus total association between GDP per capita "
         r"(standardized, log scale) and survey--satellite correspondence "
         r"($\rho^2_{VS}$). Both models are linear mixed-effects models with crop "
         r"random intercepts; the ``full'' model includes all covariates from "
         r"\Cref{bmmtab}, while ``GDP only'' drops the other fixed-effect "
         rf"predictors. The GDP coefficient grows by {pct:.0f}\% "
         rf"({fe[0]:.3f} to {re[0]:.3f}) when the covarying predictors are removed, "
         r"consistent with the partial effect understating the total association "
         r"between economic development and correspondence.}"),
        r"\label{gdp_only}",
        r"\end{table}",
    ]
    print("\n" + "\n".join(latex))


if __name__ == "__main__":

    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    df = pd.read_csv(os.path.join(_root, "data", "yield_comparison_df.csv"))

    ### Transform X covariates for modelling
    coeffs = ["avg_gdp","flag_pct","total_harvarea","cropland_fraction","avg_sm","avg_tmax", "whichlag"]
    df["avg_gdp"] = np.log(df["avg_gdp"])
    scaled = df[coeffs].drop(columns="whichlag").apply(lambda x: (x - x.mean()) / x.std()).add_suffix("_z")
    df["whichlag"] = df["whichlag"].isin(["yield_lag", "yield_lead"]).astype(int)
    df = df.drop(columns=df[coeffs].drop(columns="whichlag")).join(scaled)

    ### Main model: rho^2 (Table 2 in manuscript)
    ### crop as a random intercept (original) vs. crop as a fixed effect (OLS). 
    print("% ===== rho^2 -- crop as RANDOM intercept (mixed model, original) =====")
    fit_and_emit_table(df, dep_var="r2",
                       header_math=r"$\rho^2_{VS}$: correlation squared of survey- \& satellite-derived yields")

    print("\n\n% ===== rho^2 -- crop as FIXED effect (OLS robustness check) =====")
    fit_and_emit_table_fe(df, dep_var="r2",
                          header_math=r"$\rho^2_{VS}$ (survey--satellite corr.$^2$) -- crop as \emph{fixed} effect")

    ### Supplementary model: rho (unsquared)
    print("\n\n")
    fit_and_emit_table(df, dep_var="rho",
                       header_math=r"$\rho_{VS}$: correlation of survey \& satellite (supplementary)")

    ### Supplementary: GDP-only model 
    print("\n\n")
    gdp_only_supplement(df, dep_var="r2")
