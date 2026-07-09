# FAO Agricultural Yield Check

Compares FAO survey-reported crop yields against a CSIF satellite proxy, models what drives agreement between the two, and visualizes results.

## Setup

Requires Python >= 3.9.

```bash
pip install -e .
```

This installs the local `pkg` package and all dependencies.

## Running the pipeline

Run all scripts from the **repository root**:

```bash
python src/scripts/2.YC_model.py
python src/scripts/3.YC_line_plots.py
python src/scripts/4.YC_map_plots.py
python src/scripts/5.teaser_weather_analysis.py
python src/scripts/6.supplementary.py
```

### Scripts 0 and 1 (optional — full pipeline regeneration from raw data)

`0.generating_csif_proxy.py` and `1.generating_YC_model_df.py` build the intermediate CSVs in `data/` from raw source data. **You do not need to run them** — all required CSVs are already provided in `data/`.

If you do want to regenerate everything from scratch, the raw inputs are not bundled in this repository (they total tens of GB), but every source is publicly available at the links below:

| Variable | Source |
|---|---|
| Crop yields & FAO quality flags | [FAOSTAT — Crops and livestock products (QCL)](https://www.fao.org/faostat/en/#data/QCL) |
| Satellite vegetation activity (CSIF) | [Zhang et al. 2018, hosted on OSF](https://osf.io/8xqy6/) |
| Crop growing-season calendar | [Sacks et al. 2010 — SAGE crop calendar](https://sage.nelson.wisc.edu/data-and-models/datasets/crop-calendar-dataset/) |
| Harvested area fraction (year 2000) | [Ramankutty et al. 2008 — EarthStat](http://www.earthstat.org/) |
| Cropland land-cover type | [MODIS MCD12C1 v006](https://doi.org/10.5067/MODIS/MCD12C1.006) |
| Surface soil moisture | [ESA CCI Soil Moisture](https://climate.esa.int/en/projects/soil-moisture/) |
| Maximum daily temperature | [NOAA CPC Global Daily Temperature](https://psl.noaa.gov/data/gridded/data.cpc.globaltemp.html) |
| GDP per capita | [World Bank — GDP per capita (current US$)](https://data.worldbank.org/indicator/NY.GDP.PCAP.CD) |
| World Bank income classification | [World Bank country and lending groups](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519-world-bank-country-and-lending-groups) |

Before running script 0, update the `BASE` path at the top of the script to point to your local copy of the raw data.

### Scripts 2–6

| Script | Description |
|--------|-------------|
| `2.YC_model.py` | Fits a mixed-effects model predicting survey–satellite ρ² (and an unsquared-ρ supplementary version) and emits LaTeX tables |
| `3.YC_line_plots.py` | Time-series plots of survey vs. satellite yields (USA crops, global maize) |
| `4.YC_map_plots.py` | Choropleth maps of R², GDP, lead/lag, and FAO flags |
| `5.teaser_weather_analysis.py` | Regresses yields on soil moisture and tmax; produces summary tables, maps, and the GDP-gap scatter (Figure 5) |
| `6.supplementary.py` | Supplementary figures (per-crop satellite adj-R² maps, ρ²_VS distribution histograms, per-crop ρ²_VS choropleths) and the harvest-year offset (Fisher's Z) significance table |

## Repository structure

- `src/pkg/` — Shared utility functions (cleaning, metrics, visualization)
- `src/scripts/` — Analysis pipeline (run in order, starting from step 2)
- `data/` — Finished data products used in analysis
- `plots/` — All plots included in manuscript

## Quickstart for reviewers

```bash
git clone https://github.com/carospark/FAO_ag_check_code_final.git
cd FAO_ag_check_code_final
pip install -e .
python src/scripts/2.YC_model.py
python src/scripts/3.YC_line_plots.py
python src/scripts/4.YC_map_plots.py
python src/scripts/5.teaser_weather_analysis.py
python src/scripts/6.supplementary.py
```

All inputs for scripts 2–6 are bundled under `data/`. Script 5 fetches a small country-centroids file from GitHub at runtime; no other network access is required. Outputs (figures and LaTeX tables) are written to `plots/` and stdout respectively.
