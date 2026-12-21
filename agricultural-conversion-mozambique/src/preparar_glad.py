# -*- coding: utf-8 -*-
"""Alinha o GLAD (2003-2019) à grelha de 100 m dos preditores e conta as transições.
Só lê os dados originais; grava os resultados na pasta 'saida_glad' (ao lado do script)."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

GLAD = config.GLAD_ORIGINAIS
PRED = config.PREDITORES
ANOS = [2003, 2007, 2011, 2015, 2019]
LIMIARES = [0.25, 0.5, 0.75]
SAIDA = "saida_glad"
PASSO = 512


def main():
    os.makedirs(SAIDA, exist_ok=True)
    prov = rasterio.open(os.path.join(PRED, "Provincia.tif"))
    ftw = rasterio.open(os.path.join(PRED, "Agricultura_2024.tif"))
    srcs = [rasterio.open(os.path.join(GLAD, f"agricultura_{a}.tif")) for a in ANOS]
    log = open(os.path.join(SAIDA, "resumo_glad.txt"), "w", encoding="utf-8")

    def escrever(t):
        print(t)
        log.write(t + "\n")

    escrever("Entrada GLAD: " + "; ".join(f"{a}: CRS={s.crs}, pixel={s.res[0]:.2f} m, nodata={s.nodata}" for a, s in zip(ANOS, srcs)))
    vrts = [WarpedVRT(s, crs=prov.crs, transform=prov.transform, width=prov.width, height=prov.height,
                      resampling=Resampling.average, nodata=-1, dtype="float32") for s in srcs]
    perfil = prov.profile.copy()
    perfil.update(dtype="uint8", nodata=255, count=1, compress="lzw", tiled=True, blockxsize=256, blockysize=256)
    saidas = [rasterio.open(os.path.join(SAIDA, f"glad_{a}_pct100m.tif"), "w", **perfil) for a in ANOS]

    combos = {t: np.zeros(32, dtype=np.int64) for t in LIMIARES}
    soma = np.zeros(len(ANOS))
    n_valido = 0
    cruz = np.zeros(4, dtype=np.int64)  # GLAD2019 (>=0,5) x FTW2024

    for linha in range(0, prov.height, PASSO):
        j = Window(0, linha, prov.width, min(PASSO, prov.height - linha))
        p = prov.read(1, window=j)
        f = [v.read(1, window=j) for v in vrts]
        ok = (p != 255) & (p != 0)
        for x in f:
            ok &= x >= 0
        for x, o in zip(f, saidas):
            pct = np.where(x >= 0, np.round(x * 100), 255).astype("uint8")
            o.write(pct, 1, window=j)
        if ok.any():
            n_valido += int(ok.sum())
            for i, x in enumerate(f):
                soma[i] += float(x[ok].sum())
            for t in LIMIARES:
                cod = np.zeros(int(ok.sum()), dtype=np.int64)
                for i, x in enumerate(f):
                    cod += (x[ok] >= t).astype(np.int64) << i
                combos[t] += np.bincount(cod, minlength=32)
            a = ftw.read(1, window=j)[ok]
            bom = (a == 0) | (a == 1)
            g = (f[4][ok] >= 0.5)[bom].astype(np.int64)
            cruz += np.bincount(g * 2 + a[bom].astype(np.int64), minlength=4)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    for o in saidas:
        o.close()
    print()

    escrever(f"\nPixels de 100 m dentro de Moçambique com dados em todos os anos: {n_valido}")
    escrever("Área agrícola GLAD (soma das frações, ha aproximados): " +
             ", ".join(f"{a}: {s:,.0f}" for a, s in zip(ANOS, soma)))

    for t in LIMIARES:
        risco = sum(int(combos[t][k]) for k in range(32) if not (k & 1) and not (k >> 1) & 1)
        evento = sum(int(combos[t][k]) for k in range(32)
                     if not (k & 1) and not (k >> 1) & 1 and (k >> 3) & 1 and (k >> 4) & 1)
        escrever(f"\nLimiar de fração {t}: população em risco (sem cultura em 2003 e 2007) = {risco}; "
                 f"eventos (cultura em 2015 e 2019) = {evento} ({100 * evento / max(risco, 1):.2f}%)")
        ev1119 = sum(int(combos[t][k]) for k in range(32)
                     if not (k & 1) and not (k >> 1) & 1 and not (k >> 2) & 1 and (k >> 3) & 1 and (k >> 4) & 1)
        escrever(f"   alternativa: sem cultura em 2003, 2007 e 2011, com cultura em 2015 e 2019 = {ev1119}")
    escrever("\nCoincidência GLAD 2019 (>=0,5) x FTW 2024 (pixels): "
             f"nenhum={cruz[0]}, só FTW={cruz[1]}, só GLAD={cruz[2]}, ambos={cruz[3]}")
    log.close()
    print("Pronto. Veja a pasta:", os.path.abspath(SAIDA))


if __name__ == "__main__":
    main()
