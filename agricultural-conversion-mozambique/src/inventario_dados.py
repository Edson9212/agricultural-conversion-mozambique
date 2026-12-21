# -*- coding: utf-8 -*-
"""Resume o conteúdo das duas pastas de dados (somente leitura dos dados)."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os

PASTAS = [config.PREDITORES]
SAIDA = "inventario_dados.txt"


def raster(caminho, escrever):
    import numpy as np
    import rasterio
    with rasterio.open(caminho) as r:
        escrever(f"  CRS: {r.crs} | resolução: {r.res} | tamanho: {r.width} x {r.height} | bandas: {r.count}")
        escrever(f"  extensão: {tuple(r.bounds)} | tipo: {r.dtypes[0]} | NoData: {r.nodata}")
        # leitura reduzida para não esgotar a memória
        f = max(1, max(r.width, r.height) // 1000)
        a = r.read(1, out_shape=(max(1, r.height // f), max(1, r.width // f)), masked=True)
        v = a.compressed()
        v = v[np.isfinite(v)]
        if v.size == 0:
            escrever("  amostra sem valores válidos")
            return
        escrever(f"  amostra: min={v.min()} max={v.max()} média={v.mean():.4f}")
        u, n = np.unique(v, return_counts=True)
        if u.size <= 30:
            escrever("  classes (valor: % da amostra): " +
                     ", ".join(f"{x}: {100 * c / v.size:.2f}%" for x, c in zip(u, n)))


def tabela(df, escrever):
    escrever(f"  linhas: {len(df)} | colunas: {len(df.columns)}")
    for c in df.columns:
        escrever(f"    - {c} ({df[c].dtype}), vazios: {df[c].isna().sum()}, distintos: {df[c].astype(str).nunique()}")


def vetor(caminho, escrever):
    import geopandas as gpd
    camadas = [None]
    if caminho.lower().endswith(".gpkg"):
        import sqlite3
        con = sqlite3.connect(caminho)
        camadas = [x[0] for x in con.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features'")]
        con.close()
    for camada in camadas:
        g = gpd.read_file(caminho, layer=camada) if camada else gpd.read_file(caminho)
        escrever(f"  camada: {camada or '-'} | CRS: {g.crs} | geometrias: {sorted(g.geom_type.dropna().unique())}")
        tabela(g.drop(columns=g.geometry.name), escrever)


def main():
    with open(SAIDA, "w", encoding="utf-8") as out:
        def escrever(t):
            out.write(t + "\n")

        for pasta in PASTAS:
            escrever(f"\n===== PASTA: {pasta} =====")
            if not os.path.isdir(pasta):
                escrever("PASTA NÃO ENCONTRADA")
                continue
            for raiz, _, arquivos in os.walk(pasta):
                for nome in sorted(arquivos):
                    caminho = os.path.join(raiz, nome)
                    ext = os.path.splitext(nome)[1].lower()
                    escrever(f"\n{os.path.relpath(caminho, pasta)} ({os.path.getsize(caminho) / 1e6:.2f} MB)")
                    try:
                        if ext in (".tif", ".tiff", ".img", ".vrt"):
                            raster(caminho, escrever)
                        elif ext in (".gpkg", ".shp", ".geojson"):
                            vetor(caminho, escrever)
                        elif ext == ".csv":
                            import pandas as pd
                            tabela(pd.read_csv(caminho, sep=None, engine="python"), escrever)
                        elif ext in (".xlsx", ".xls"):
                            import pandas as pd
                            for aba, df in pd.read_excel(caminho, sheet_name=None).items():
                                escrever(f"  aba: {aba}")
                                tabela(df, escrever)
                    except Exception as e:
                        escrever(f"  ERRO ao ler: {type(e).__name__}: {e}")
    print("Pronto:", os.path.abspath(SAIDA))


if __name__ == "__main__":
    main()
