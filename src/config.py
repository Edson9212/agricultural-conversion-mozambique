# -*- coding: utf-8 -*-
"""Caminhos centrais do projeto / Central paths of the project.

Todos os scripts importam este módulo. Ele (1) define onde estão os dados de entrada e (2) muda a pasta de trabalho
para 'outputs/', onde os scripts gravam os resultados (saida_glad, resultados_modelo, saida_mapa, ...).
All scripts import this module. It (1) defines where the input data are and (2) changes the working directory to
'outputs/', where the scripts write their results.

Como configurar / How to configure (escolha uma opção / choose one):
  A) copie config_local.example.py para config_local.py e edite os caminhos (o ficheiro não vai para o GitHub);
     copy config_local.example.py to config_local.py and edit the paths (it is not committed);
  B) defina variáveis de ambiente / set environment variables: MOZ_PREDITORES, MOZ_GLAD, MOZ_ESTRADAS, MOZ_SAIDA;
  C) coloque os dados em data/preditores, data/glad e data/estradas (ver data/README.md).
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

PREDITORES = os.environ.get("MOZ_PREDITORES", str(RAIZ / "data" / "preditores"))     # Provincia.tif, Estradas.tif, ...
GLAD_ORIGINAIS = os.environ.get("MOZ_GLAD", str(RAIZ / "data" / "glad"))              # agricultura_2003.tif ..., Declividade.tif, Altitude.tif
ESTRADAS_SHP = os.environ.get("MOZ_ESTRADAS", str(RAIZ / "data" / "estradas"))        # shapefile da rede viária
SAIDA = os.environ.get("MOZ_SAIDA", str(RAIZ / "outputs"))
METADATA = str(RAIZ / "metadata")                                                     # tabela_solo.csv, tabela_geologia.csv

try:                                    # opcional: substitui os valores acima / optional override
    from config_local import *          # noqa: F401,F403
except ImportError:
    pass

PREDITORES, GLAD_ORIGINAIS, ESTRADAS_SHP, SAIDA = (str(Path(p).resolve()) for p in (PREDITORES, GLAD_ORIGINAIS, ESTRADAS_SHP, SAIDA))
os.makedirs(SAIDA, exist_ok=True)
os.chdir(SAIDA)
