# Conversão agrícola em Moçambique: regressão logística e validação espacial

Código que acompanha o artigo **"Análise probabilística e determinantes da conversão agrícola em Moçambique via regressão logística"** (Costa e Ferreira, submetido). *English version: [README.md](README.md).*

Os scripts estimam a probabilidade de um pixel (100 m) sem cultura passar a agrícola entre 2003–2007 e 2015–2019, quantificam os determinantes biofísicos, de acessibilidade e administrativos, validam os modelos por validação cruzada em blocos espaciais e produzem um mapa nacional de probabilidade e classes de risco.

## Método em resumo
- **Variável dependente:** GLAD Global Cropland (Potapov et al., 2022; 2003, 2007, 2011, 2015, 2019) agregado a uma grelha de 100 m (EPSG:32736). Conversão = cultura < 50% em 2003 e 2007 e ≥ 50% em 2015 e 2019. População em risco: 74,35 milhões de pixels; 1,53% convertidos.
- **Modelos:** três regressões logísticas encaixadas (M1 biofísico; M2 + acessibilidade; M3 + província), ajustadas por IRLS a uma amostra aleatória de 1% da população em risco (743 970 pixels, 11 357 conversões), com erros-padrão robustos por blocos de 50 km.
- **Validação:** validação cruzada espacial em 5 dobras (AUC, Brier, calibração por decis); seis análises de sensibilidade; comparação com Random Forest e gradient boosting; validação temporal e temporal + espacial (treino até 2011, teste 2015–2019).
- **Reprodutibilidade:** semente aleatória fixa (`SEMENTE = 42` em `src/modelo_logistico.py`); limiares e parâmetros são constantes no início de cada script.

## Estrutura
```
src/        scripts Python (executar pela ordem abaixo) e config.py
metadata/   tabela_solo.csv, tabela_geologia.csv  (código do raster -> grupo do modelo)
data/       NÃO incluída; estrutura esperada em data/README.md
results/    tabelas e figuras de resumo do artigo (ver results/README.md)
outputs/    criada ao correr os scripts (ignorada pelo git)
```

## Instalação
Recomenda-se Python 3.10 ou superior.
```
pip install -r requirements.txt
```
Depois indique onde estão os dados: copie `src/config_local.example.py` para `src/config_local.py` e edite os caminhos (alternativas em `src/config.py`).

## Ordem de execução
Execute a partir da raiz do repositório; todos os scripts gravam em `outputs/` (ou em `SAIDA`, no seu config).

| Passo | Comando | O que faz | Resultados principais |
|---|---|---|---|
| 1 | `python src/preparar_glad.py` | Alinha o GLAD 2003–2019 à grelha de 100 m; conta transições | `saida_glad/` |
| 2 | `python src/distancia_estradas.py` | Rasteriza a rede viária e calcula a distância (m) à estrada mais próxima | `saida_estradas/` |
| 3 | `python src/diagnostico_preditores.py` | Diagnóstico dos preditores na população em risco | `saida_glad/diagnostico_preditores.txt` |
| 4 | `python src/modelo_logistico.py` | Modelos M1, M2, M3; validação por blocos; VIF; calibração | `resultados_modelo/` |
| 5 | `python src/sensibilidade.py` | Seis variantes de sensibilidade do M3 | `resultados_sensibilidade/` |
| 6 | `python src/mapa_probabilidade.py` | Aplica o M3 a todos os pixels em risco; classes de risco | `saida_mapa/` (GeoTIFF, ~350 MB) |
| 7 | `python src/comparacao_ml_temporal.py` | Random Forest / gradient boosting; validação temporal (≈ 1 h) | `resultados_ml/` |
| 8 | `python src/figuras_bilingues.py` | Figuras, tabelas e legendas em português e inglês | `resultados_PT/`, `resultados_EN/` |

Scripts exploratórios opcionais: `inventario_dados.py` (lista o conteúdo das pastas de dados) e `verificar_dados.py` (verifica preditores e transições agrícolas).
Os mapas do artigo (Figuras 1, 2, 3 e 6) foram feitos no QGIS a partir dos rasters do passo 6.

## Disponibilidade dos dados
Os rasters de entrada **não** são redistribuídos: provêm do projeto de cooperação Moçambique–Brasil e de produtos de terceiros (GLAD: Potapov et al., 2022; MDE Copernicus GLO-90). As tabelas e figuras derivadas estão em `results/`. Contacte os autores para aceder à grelha processada.

## Licença
- **Código:** Licença MIT (ver [LICENSE](LICENSE)).
- **Tabelas, figuras e documentação derivadas em `results/`:** CC BY 4.0, salvo indicação em contrário.
- **Dados de entrada:** não abrangidos por esta licença; sujeitos aos termos dos fornecedores originais.

## Como citar
Cite o artigo (depois de publicado) e este repositório (ver [CITATION.cff](CITATION.cff)). O código arquivado está no Zenodo: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25506598.svg)](https://doi.org/10.5281/zenodo.25506598) (DOI do conceito, aponta sempre para a versão mais recente; a v1.0.0 é [10.5281/zenodo.25506599](https://doi.org/10.5281/zenodo.25506599)).

Citação sugerida: Costa, E. S. da; Ferreira, N. C. (2026). *Agricultural conversion in Mozambique: logistic regression code* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25506598

## Autores e contacto
Edson Subtil da Costa e Nilson Clementino Ferreira. Para dúvidas, abra uma issue no GitHub.
