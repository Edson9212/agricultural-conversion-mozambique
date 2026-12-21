# Data / Dados

**Os dados de entrada não estão neste repositório / The input data are not included in this repository.**
They belong to the Mozambique–Brazil cooperation project and to third parties (GLAD: Potapov et al., 2022; Copernicus GLO-90).
Contact the authors for access conditions. / Contacte os autores para as condições de acesso.

Expected layout (or set the paths in `src/config_local.py`) / Estrutura esperada:

```
data/
  preditores/      Provincia.tif  Estradas.tif  Rodovias.tif  Rios.tif  Regadios.tif  Abastecimento.tif
                   Precip.tif  Solo.tif  Geologia.tif  Temperatura.tif  Agricultura_2024.tif
  glad/            agricultura_2003.tif ... agricultura_2019.tif (GLAD cropland, 30 m)
                   Declividade.tif  Altitude.tif   (derived from Copernicus GLO-90)
  estradas/        rodovias_total_utm36.shp  (road network, UTM 36S)
```

Common grid / Grelha comum: 100 m, EPSG:32736 (WGS 84 / UTM 36S), 11 463 × 18 050 pixels.
Distances in metres. Slope in degrees. Province codes in alphabetical order (1 Cabo Delgado ... 11 Zambézia).
Soil and geology class codes are mapped to model groups in `metadata/tabela_solo.csv` and `metadata/tabela_geologia.csv`.
