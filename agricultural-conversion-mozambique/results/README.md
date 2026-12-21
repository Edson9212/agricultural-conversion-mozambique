# Results / Resultados

Copy here, after running the scripts, the small files you want to share (do not commit the GeoTIFFs):

| Source folder (in `outputs/`) | Copy to | Content |
|---|---|---|
| `resultados_modelo/*.csv`, `resumo_modelos.txt` | `results/model/` | coefficients M1–M3, model comparison, calibration, VIF, standardisation |
| `resultados_sensibilidade/*.csv` | `results/sensitivity/` | six sensitivity variants |
| `saida_mapa/*.csv`, `resumo_mapa.txt` | `results/map/` | risk-class and province summaries |
| `resultados_ml/*.csv`, `resumo_ml.txt` | `results/ml_temporal/` | algorithm comparison and temporal validation |
| `resultados_PT/`, `resultados_EN/` | `results/figures_tables_PT/`, `results/figures_tables_EN/` | figures, tables and captions |

The probability and risk-class GeoTIFFs (`saida_mapa/prob_conversao_M3.tif`, `classe_risco_M3.tif`) are too large for GitHub; deposit them on Zenodo and link the DOI here.
