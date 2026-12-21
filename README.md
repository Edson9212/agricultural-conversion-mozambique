# Agricultural conversion in Mozambique: logistic regression and spatial validation

Code accompanying the article **"Probabilistic analysis and determinants of agricultural conversion in Mozambique via logistic regression"** (Costa & Ferreira, submitted). *Versão em português: [README_PT.md](README_PT.md).*

The scripts estimate the probability that a non-cropland pixel (100 m) becomes cropland between 2003–2007 and 2015–2019, quantify the biophysical, accessibility and administrative determinants, validate the models with spatial block cross-validation, and produce a national probability map and risk classes.

## Method in brief
- **Dependent variable:** GLAD Global Cropland (Potapov et al., 2022; 2003, 2007, 2011, 2015, 2019), aggregated to a 100 m grid (EPSG:32736). Conversion = cropland < 50% in 2003 and 2007 and ≥ 50% in 2015 and 2019. At-risk population: 74.35 million pixels; 1.53% converted.
- **Models:** three nested logistic regressions (M1 biophysical; M2 + accessibility; M3 + province) fitted by IRLS on a 1% random sample of the at-risk population (743,970 pixels, 11,357 events), cluster-robust standard errors by 50 km blocks.
- **Validation:** 5-fold spatial block CV (AUC, Brier, decile calibration); six sensitivity analyses; comparison with Random Forest and gradient boosting; temporal and temporal + spatial validation (train to 2011, test 2015–2019).
- **Reproducibility:** fixed random seed (`SEMENTE = 42` in `src/modelo_logistico.py`); all thresholds and parameters are constants at the top of each script.

## Repository structure
```
src/        Python scripts (run in the order below) and config.py
metadata/   tabela_solo.csv, tabela_geologia.csv  (raster code -> model group)
data/       NOT included; expected layout in data/README.md
results/    summary tables and figures of the article (see results/README.md)
outputs/    created when running the scripts (ignored by git)
```

## Installation
Python 3.10+ is recommended.
```
pip install -r requirements.txt
```
Then point the code to your data: copy `src/config_local.example.py` to `src/config_local.py` and edit the paths (or see `src/config.py` for the alternatives).

## Run order
Run from the repository root; every script writes to `outputs/` (or to `SAIDA` in your config).

| Step | Command | What it does | Main outputs |
|---|---|---|---|
| 1 | `python src/preparar_glad.py` | Aligns GLAD 2003–2019 to the 100 m grid; counts transitions | `saida_glad/` |
| 2 | `python src/distancia_estradas.py` | Rasterises the road network and computes distance (m) to the nearest road | `saida_estradas/` |
| 3 | `python src/diagnostico_preditores.py` | Diagnostics of predictors in the at-risk population | `saida_glad/diagnostico_preditores.txt` |
| 4 | `python src/modelo_logistico.py` | Models M1, M2, M3; block CV; VIF; calibration | `resultados_modelo/` |
| 5 | `python src/sensibilidade.py` | Six sensitivity variants of M3 | `resultados_sensibilidade/` |
| 6 | `python src/mapa_probabilidade.py` | Applies M3 to all at-risk pixels; risk classes | `saida_mapa/` (GeoTIFFs, ~350 MB) |
| 7 | `python src/comparacao_ml_temporal.py` | Random Forest / gradient boosting; temporal validation (≈ 1 h) | `resultados_ml/` |
| 8 | `python src/figuras_bilingues.py` | Figures, tables and captions in Portuguese and English | `resultados_PT/`, `resultados_EN/` |

Optional exploratory scripts: `inventario_dados.py` (lists the contents of the data folders) and `verificar_dados.py` (checks the predictors and agricultural transitions).
Maps in the article (Figures 1, 2, 3 and 6) were produced in QGIS from the rasters in step 6.

## Data availability
Input rasters are **not** redistributed: they come from the Mozambique–Brazil cooperation project and from third-party products (GLAD cropland: Potapov et al., 2022; Copernicus GLO-90 DEM). Derived tables and figures are in `results/`. Contact the authors for access to the processed grid.

## License
- **Code:** MIT License (see [LICENSE](LICENSE)).
- **Derived tables, figures and documentation in `results/`:** CC BY 4.0, unless stated otherwise.
- **Input data:** not covered by this license; subject to the terms of their original providers.

## How to cite
Please cite the article (once published) and this repository (see [CITATION.cff](CITATION.cff)). The archived code is available on Zenodo: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25506598.svg)](https://doi.org/10.5281/zenodo.25506598) (concept DOI, always resolves to the latest version; v1.0.0 is [10.5281/zenodo.25506599](https://doi.org/10.5281/zenodo.25506599)).

Suggested citation: Costa, E. S. da; Ferreira, N. C. (2026). *Agricultural conversion in Mozambique: logistic regression code* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25506598

## Authors and contact
Edson Subtil da Costa and Nilson Clementino Ferreira. Open an issue on GitHub for questions.
