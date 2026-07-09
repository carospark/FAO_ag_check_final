
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy.stats import norm
from pkg import detrend_group
from pkg.clean import clean_map_gpd
import os

try:
    os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
except NameError:
    pass


# %%
# ---------------- S1: per-crop satellite adj R^2 maps ----------------

CROPS = ["Maize", "Sorghum", "Wheat", "Cassava", "Potatoes"]


def safe_adjr2(group):
    if len(group.dropna(subset=["csif_log_dt", "sm_dt", "tmax_dt"])) <= 4:
        return np.nan
    try:
        return smf.ols("csif_log_dt ~ sm_dt + tmax_dt", data=group).fit().rsquared_adj
    except Exception:
        return np.nan


yields = pd.read_csv("./data/yields.csv")
yields = yields.loc[:, ~yields.columns.str.contains("_lag|_lead|fao_idx|gridcells", regex=True)]
sm_tmax = pd.read_csv("./data/sm_tmax.csv")
yc = yields.merge(sm_tmax, how="left", on=["year", "cropname", "country"])
yc = detrend_group(yc, "sm_og", "sm_dt")
yc = detrend_group(yc, "tmax_og", "tmax_dt")

counts = yc[["country", "cropname"]].value_counts()
keep_idx = counts[counts > 10].index
yc10 = yc.set_index(["country", "cropname"]).loc[keep_idx].reset_index()

per_crop_country = (
    yc10[yc10["cropname"].isin(CROPS)]
    .groupby(["cropname", "country"])
    .apply(safe_adjr2, include_groups=False)
    .rename("adj_r2")
    .reset_index()
)

country_key = pd.read_csv("./data/country_key.csv")[["iso_a3", "country"]]
per_crop_country = per_crop_country.merge(country_key, how="left", on="country").dropna(subset=["adj_r2"])

# %%
countries_geo = clean_map_gpd()

fig, axes = plt.subplots(2, 3, figsize=(24, 12))
axes = axes.flatten()
vmin, vmax = 0, 1
cmap = "plasma_r"

for ax, crop in zip(axes, CROPS):
    sub = per_crop_country[per_crop_country["cropname"] == crop]
    merged = countries_geo.merge(sub[["iso_a3", "adj_r2"]], how="left", on="iso_a3")
    merged.plot(
        column="adj_r2", ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
        missing_kwds={"color": "lightgrey"}, legend=False,
    )
    ax.set_title(crop, fontsize=20)
    ax.set_axis_off()

axes[-1].set_axis_off()
sm_obj = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
cbar_ax = fig.add_axes([0.70, 0.30, 0.20, 0.025])
cbar = fig.colorbar(sm_obj, cax=cbar_ax, orientation="horizontal")
cbar.set_label("Adjusted $R^2$ (satellite weather model)", fontsize=14)

fig.suptitle(
    "Per-crop satellite yield variability explained by SM and TMAX",
    fontsize=22, y=0.97,
)
plt.savefig("./plots/figS1_per_crop_satellite_adjr2.pdf", bbox_inches="tight")
plt.show()
plt.close()


# %%
# ---------------- S2: histogram of rho^2_VS ----------------

df = pd.read_csv("./data/yield_comparison_df.csv")
gdp = pd.read_csv("./data/wb_gdp_per_cap.csv").rename({"value": "gdp"}, axis=1)
gdp = gdp.groupby(["iso_a3"]).agg(avg_gdp=("gdp", "mean")).reset_index()

df = df.merge(gdp, on="iso_a3", how="left", suffixes=("", "_gdp"))
gdp_col = "avg_gdp_gdp" if "avg_gdp_gdp" in df.columns else "avg_gdp"
df = df.dropna(subset=["r2", gdp_col])

# Tercile split on country-level avg GDP
country_gdp = df[["iso_a3", gdp_col]].drop_duplicates()
country_gdp["gdp_tercile"] = pd.qcut(
    country_gdp[gdp_col], q=3, labels=["Low GDP", "Mid GDP", "High GDP"]
)
df = df.merge(country_gdp[["iso_a3", "gdp_tercile"]], on="iso_a3", how="left")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: overall histogram
ax = axes[0]
ax.hist(df["r2"], bins=40, color="steelblue", edgecolor="white")
ax.axvline(df["r2"].mean(), color="black", linestyle="--", linewidth=1.5,
           label=f"mean = {df['r2'].mean():.2f}")
ax.axvline(df["r2"].median(), color="black", linestyle=":", linewidth=1.5,
           label=f"median = {df['r2'].median():.2f}")
ax.set_xlabel(r"$\rho^2_{VS}$ (country--crop)")
ax.set_ylabel("Count")
ax.set_title(f"All country--crop pairs (N = {len(df)})")
ax.legend(frameon=False)

# Panel B: split by GDP tercile
ax = axes[1]
colors = {"Low GDP": "firebrick", "Mid GDP": "goldenrod", "High GDP": "steelblue"}
bins = np.linspace(0, df["r2"].max(), 30)
for label in ["Low GDP", "Mid GDP", "High GDP"]:
    sub = df[df["gdp_tercile"] == label]["r2"]
    ax.hist(sub, bins=bins, alpha=0.55, color=colors[label],
            label=f"{label} (mean = {sub.mean():.2f})")
ax.set_xlabel(r"$\rho^2_{VS}$ (country--crop)")
ax.set_ylabel("Count")
ax.set_title("By country GDP tercile")
ax.legend(frameon=False)

fig.tight_layout()
plt.savefig("./plots/figS2_rho2_distribution.pdf", bbox_inches="tight")
plt.show()
plt.close()




# %%
# ---------------- Offset (lead/lag) significance ----------------

def fisher_z(r):
    """Fisher variance-stabilizing transform of a correlation coefficient."""
    return 0.5 * np.log((1 + r) / (1 - r))


def compare_correlations(r_unshifted, r_shifted, n):
    """Two-tailed p-value for the difference between two correlations (Fisher Z).

    Uses the standard error sqrt(2 / (n - 3)) for the difference of two
    z-transformed correlations estimated on n paired observations.
    """
    z_diff = fisher_z(r_unshifted) - fisher_z(r_shifted)
    return 2 * norm.sf(abs(z_diff / np.sqrt(2 / (n - 3))))


# Same country--crop pairs as the YC model sample (N = 1,744).
yc_pairs = (pd.read_csv("./data/yield_comparison_df.csv")
            [["iso_a3", "cropname"]].drop_duplicates())
lagdf = (pd.read_csv("./data/yields.csv")
         [["cropname", "year", "yield_og", "csif_og", "country", "iso_a3"]]
         .merge(yc_pairs, on=["iso_a3", "cropname"], how="inner"))
lagdf = detrend_group(lagdf, "yield_og", "yield_log_dt", log_transform=True)
lagdf = detrend_group(lagdf, "csif_og", "csif_log_dt", log_transform=True)

# +/-1-year shifts of the (unshifted) detrended yield.
lagdf["yield_lag"]  = lagdf.groupby(["cropname", "country"])["yield_log_dt"].shift(1)
lagdf["yield_lead"] = lagdf.groupby(["cropname", "country"])["yield_log_dt"].shift(-1)

_align = ["yield_log_dt", "yield_lag", "yield_lead"]
lagcorrs = (lagdf.groupby(["country", "cropname"])
            .apply(lambda g: g[_align].corrwith(g["csif_log_dt"]), include_groups=False))
lagcorrs["n"] = lagdf.groupby(["country", "cropname"])["yield_log_dt"].count()
# The Fisher's Z significance
# test additionally requires n > 3 (its SE is undefined at n = 3); this excludes
# exactly one no-offset pair from the test column only, not from the counts.
lagcorrs = lagcorrs.dropna(subset=_align)
lagcorrs["argmax"] = lagcorrs[_align].idxmax(axis=1)

_offset   = lagcorrs[lagcorrs["argmax"] != "yield_log_dt"].copy()
_testable = _offset[_offset["n"] > 3].copy()
_testable["p_value"] = _testable.apply(
    lambda r: compare_correlations(r["yield_log_dt"], r.at[r["argmax"]], r["n"]), axis=1
)

_n_total  = len(lagcorrs)
_n_none   = int((lagcorrs["argmax"] == "yield_log_dt").sum())
_n_lag    = int((lagcorrs["argmax"] == "yield_lag").sum())
_n_lead   = int((lagcorrs["argmax"] == "yield_lead").sum())
_n_offset = _n_lag + _n_lead
_n_sig     = int((_testable["p_value"] < 0.1).sum())
_n_sig_lag  = int(((_testable["argmax"] == "yield_lag")  & (_testable["p_value"] < 0.1)).sum())
_n_sig_lead = int(((_testable["argmax"] == "yield_lead") & (_testable["p_value"] < 0.1)).sum())

print("% ===== Offset (lead/lag) significance -- Methods diagnostic =====")
print(f"Total country--crop pairs (YC model sample): {_n_total}")
print(f"Assigned a lead/lag offset: {_n_offset} ({_n_offset / _n_total * 100:.1f}% of pairs)")
print(f"Of those, significantly better than unshifted at p < 0.1 (Fisher's Z): "
      f"{_n_sig} ({_n_sig / _n_offset * 100:.1f}%)")

# Supplementary Table 
def _pct(k):
    return f"{k / _n_total * 100:.1f}"

_offset_table = [
    r"\begin{table}[H]",
    r"\centering",
    r"\begin{tabular}{l r r r}",
    r"\toprule",
    rf"\multicolumn{{4}}{{c}}{{Harvest-year offset diagnostic (N = {_n_total:,} country--crop pairs)}} \\",
    r"\midrule",
    r"\textbf{Assigned alignment} & \textbf{N} & \textbf{\% of pairs} "
    r"& \textbf{Sig. $>$ unshifted ($p<0.1$)} \\",
    r"\midrule",
    rf"Unshifted (no offset) & {_n_none} & {_pct(_n_none)} & -- \\",
    rf"Lag ($-1$ yr) & {_n_lag} & {_pct(_n_lag)} & {_n_sig_lag} \\",
    rf"Lead ($+1$ yr) & {_n_lead} & {_pct(_n_lead)} & {_n_sig_lead} \\",
    r"\midrule",
    rf"\textbf{{Any offset (lead or lag)}} & {_n_offset} & {_pct(_n_offset)} "
    rf"& {_n_sig} ({_n_sig / _n_offset * 100:.1f}\% of offset) \\",
    rf"Total & {_n_total:,} & 100.0 & \\",
    r"\bottomrule",
    r"\end{tabular}",
    r"\caption{Harvest-year offset diagnostic. For each country--crop pair the CSIF "
    r"proxy is correlated against the unshifted detrended log yield and its $\pm1$-year "
    r"shifts; the highest-correlation alignment is assigned. The final column counts "
    r"offset pairs whose best-shifted correlation is significantly greater than the "
    r"unshifted correlation (two-tailed Fisher's Z, $p<0.1$; the test requires "
    r"$n>3$, excluding one no-offset pair with $n=3$ from that column only). The "
    r"$\sim$55\% offset share is $(\text{Lag}+\text{Lead})/\text{Total}$ and the "
    r"$\sim$8\% is the share of those offset pairs reaching significance.}",
    r"\label{lag_sig}",
    r"\end{table}",
]
print("\n" + "\n".join(_offset_table))
