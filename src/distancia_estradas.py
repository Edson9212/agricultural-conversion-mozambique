# -*- coding: utf-8 -*-
"""Rasteriza a rede de estradas na grelha de 100 m dos preditores e calcula a distância (m)
à estrada mais próxima. Só lê os dados originais; grava os resultados em 'saida_estradas'."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np

PASTA = config.ESTRADAS_SHP
NOME = "rodovias_total_utm36"
GRELHA = os.path.join(config.PREDITORES, "Provincia.tif")
SAIDA = "saida_estradas"
FAIXA = 1000    # linhas processadas de cada vez
MARGEM = 1500   # linhas de margem acima e abaixo de cada faixa (150 km com pixels de 100 m)


def distancia_por_faixas(estradas, pixel, faixa=FAIXA, margem=MARGEM, progresso=None):
    """Distância euclidiana (em unidades de 'pixel') de cada célula à célula de estrada mais próxima.
    'estradas' é um array 2D em que valores > 0 são estrada. Trabalha por faixas de linhas, com margem,
    para não esgotar a memória. Devolve (distancia float32, nº de células com distância >= margem)."""
    from scipy import ndimage
    h, w = estradas.shape
    saida = np.empty((h, w), dtype="float32")
    teto = margem * pixel
    n_teto = 0
    for a in range(0, h, faixa):
        b = min(a + faixa, h)
        i0, i1 = max(0, a - margem), min(h, b + margem)
        sub = estradas[i0:i1] > 0
        if sub.any():
            d = ndimage.distance_transform_edt(~sub, sampling=pixel)
        else:
            d = np.full(sub.shape, teto, dtype="float64")
        bloco = d[a - i0:b - i0]
        n_teto += int((bloco >= teto).sum())
        saida[a:b] = bloco
        if progresso:
            progresso(b / h)
    return saida, n_teto


def main():
    import geopandas as gpd
    import rasterio
    from rasterio.features import rasterize

    os.makedirs(SAIDA, exist_ok=True)
    log = open(os.path.join(SAIDA, "resumo_estradas.txt"), "w", encoding="utf-8")

    def esc(t):
        print(t)
        log.write(t + "\n")

    caminho = None
    for ext in (".shp", ".gpkg", ".geojson"):
        p = os.path.join(PASTA, NOME + ext)
        if os.path.exists(p):
            caminho = p
            break
    if caminho is None:
        esc(f"Não encontrei '{NOME}' (.shp, .gpkg ou .geojson) na pasta {PASTA}. Conteúdo da pasta:")
        try:
            for f in sorted(os.listdir(PASTA)):
                esc("   " + f)
        except OSError as e:
            esc(f"   (não consegui listar a pasta: {e})")
        log.close()
        return

    g = gpd.read_file(caminho)
    esc(f"Ficheiro: {caminho}")
    esc(f"Feições: {len(g)}; tipos de geometria: {sorted(g.geom_type.dropna().unique())}; CRS: {g.crs}")
    grelha = rasterio.open(GRELHA)
    if g.crs is None:
        esc("O ficheiro não tem CRS; assumido o da grelha (EPSG:32736).")
        g = g.set_crs(grelha.crs.to_wkt())
    elif g.crs.to_epsg() is None or g.crs.to_epsg() != grelha.crs.to_epsg():
        esc("A reprojetar as estradas para o CRS da grelha.")
        g = g.to_crs(grelha.crs.to_wkt())
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    esc(f"Comprimento total da rede: {g.length.sum() / 1000:,.0f} km")

    estradas = rasterize(((geom, 1) for geom in g.geometry), out_shape=grelha.shape,
                         transform=grelha.transform, fill=0, all_touched=True, dtype="uint8")
    perfil = dict(driver="GTiff", height=grelha.height, width=grelha.width, count=1, crs=grelha.crs,
                  transform=grelha.transform, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(os.path.join(SAIDA, "Estradas_binario.tif"), "w", dtype="uint8", **perfil) as o:
        o.write(estradas, 1)
    esc(f"Pixels de estrada: {int(estradas.sum())} ({100 * estradas.mean():.3f}% da grelha)")

    def progresso(f):
        print(f"\r{100 * f:.0f}%", end="", flush=True)

    dist, n_teto = distancia_por_faixas(estradas, abs(grelha.transform.a), progresso=progresso)
    print()
    with rasterio.open(os.path.join(SAIDA, "Estradas_distancia_m.tif"), "w", dtype="float32",
                       nodata=-9999, **perfil) as o:
        o.write(dist, 1)

    prov = grelha.read(1)
    dentro = (prov != 255) & (prov != 0)
    d = dist[dentro]
    q = np.percentile(d[::20], [50, 90, 99])
    esc("\nDistância à estrada mais próxima, em metros, dentro de Moçambique:")
    esc(f"   mínimo={d.min():.0f}  média={d.mean():.0f}  mediana={q[0]:.0f}  p90={q[1]:.0f}  "
        f"p99={q[2]:.0f}  máximo={d.max():.0f}")
    esc(f"   células com distância igual ou superior a {MARGEM * abs(grelha.transform.a):.0f} m "
        f"(valor aproximado): {int((d >= MARGEM * abs(grelha.transform.a)).sum())}")
    esc("\nResultados em: " + os.path.abspath(SAIDA))
    log.close()


if __name__ == "__main__":
    main()
