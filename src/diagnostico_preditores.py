# -*- coding: utf-8 -*-
"""Diagnóstico dos preditores na população em risco (sem cultura em 2003 e 2007).
Só lê os dados; grava o relatório em saida_glad\\diagnostico_preditores.txt.
Requer que preparar_glad.py já tenha criado os rasters em saida_glad."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

PRED = config.PREDITORES
PROC = config.GLAD_ORIGINAIS
GLADDIR = "saida_glad"
CONT = ["Abastecimento", "Estradas", "Regadios", "Rios", "Rodovias", "Precip"]
CAT = ["Solo", "Geologia", "Temperatura", "Provincia"]
EXTRA = ["Declividade", "Altitude"]  # lidos de PROC, só se existirem
FRACAO = 0.02
LIMIAR = 50
PASSO = 512


def validos(x, nodata):
    ok = np.ones(x.shape, dtype=bool)
    if x.dtype.kind == "f":
        ok &= np.isfinite(x)
    if nodata is not None:
        ok &= x != nodata
    return ok


def main():
    os.makedirs(GLADDIR, exist_ok=True)
    rng = np.random.default_rng(42)
    prov = rasterio.open(os.path.join(PRED, "Provincia.tif"))
    glad = {a: rasterio.open(os.path.join(GLADDIR, f"glad_{a}_pct100m.tif")) for a in (2003, 2007, 2015, 2019)}
    fontes = {v: rasterio.open(os.path.join(PRED, v + ".tif")) for v in CONT + CAT}
    cont = list(CONT)
    for v in EXTRA:
        p = os.path.join(PROC, v + ".tif")
        if os.path.exists(p):
            fontes[v] = WarpedVRT(rasterio.open(p), crs=prov.crs, transform=prov.transform, width=prov.width,
                                  height=prov.height, resampling=Resampling.average, nodata=-9999, dtype="float32")
            cont.append(v)

    n_pop = n_ev = 0
    sem_dado = {v: 0 for v in fontes}
    amostra = {v: [] for v in fontes}
    ev_amostra = []
    for linha in range(0, prov.height, PASSO):
        j = Window(0, linha, prov.width, min(PASSO, prov.height - linha))
        p = prov.read(1, window=j)
        g = {a: r.read(1, window=j) for a, r in glad.items()}
        ok = (p != 255) & (p != 0)
        for x in g.values():
            ok &= x != 255
        risco = ok & (g[2003] < LIMIAR) & (g[2007] < LIMIAR)
        if not risco.any():
            continue
        evento = (g[2015] >= LIMIAR) & (g[2019] >= LIMIAR)
        n_pop += int(risco.sum())
        n_ev += int((risco & evento).sum())
        idx = np.flatnonzero(risco.ravel())
        sel = idx[rng.random(idx.size) < FRACAO]
        ev_amostra.append(evento.ravel()[sel])
        for v, src in fontes.items():
            x = src.read(1, window=j)
            val = validos(x, src.nodata)
            sem_dado[v] += int((~val & risco).sum())
            s = x.ravel()[sel].astype("float64")
            s[~val.ravel()[sel]] = np.nan
            amostra[v].append(s)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    print()

    df = pd.DataFrame({v: np.concatenate(a) for v, a in amostra.items()})
    df["evento"] = np.concatenate(ev_amostra).astype(int)
    L = []
    L.append(f"População em risco: {n_pop} pixels de 100 m; conversões: {n_ev} ({100 * n_ev / n_pop:.2f}%); "
             f"linhas na amostra: {len(df)}")
    L.append("Rasters extra usados: " + (", ".join(v for v in EXTRA if v in fontes) or "nenhum"))

    L.append("\n=== VARIÁVEIS CONTÍNUAS ===")
    for v in cont:
        s = df[v].dropna()
        q = s.quantile([0.01, 0.5, 0.99])
        L.append(f"{v}: min={s.min():.2f} p1={q[0.01]:.2f} mediana={q[0.5]:.2f} p99={q[0.99]:.2f} max={s.max():.2f} | "
                 f"sem dado={100 * sem_dado[v] / n_pop:.3f}% | no valor máximo={100 * (s == s.max()).mean():.3f}% | "
                 f"iguais a 32767={100 * (s == 32767).mean():.3f}%")
    if "Declividade" in df:
        L.append(f"Declividade acima de 90: {100 * (df['Declividade'] > 90).mean():.3f}% da amostra")
    L.append("\nTaxa de conversão (%) por decil de cada variável contínua (n, taxa):")
    for v in cont:
        s = df[v]
        try:
            b = pd.qcut(s, 10, duplicates="drop")
        except ValueError:
            continue
        t = df.groupby(b, observed=True)["evento"].agg(["size", "mean"])
        L.append(f"  {v}: " + " | ".join(f"{i.left:.0f}-{i.right:.0f}: {int(r['size'])}, {100 * r['mean']:.2f}%"
                                         for i, r in t.iterrows()))
    L.append("\nCorrelação de Spearman entre as variáveis contínuas:")
    L.append(df[cont].corr(method="spearman").round(2).to_string())

    L.append("\n=== VARIÁVEIS CATEGÓRICAS (código: % da área em risco, n, taxa de conversão) ===")
    for v in CAT:
        t = df.groupby(v)["evento"].agg(["size", "mean"]).sort_values("size", ascending=False)
        L.append(f"{v} (sem dado: {100 * sem_dado[v] / n_pop:.3f}%):")
        pequenos = 0.0
        for cod, r in t.iterrows():
            pct = 100 * r["size"] / len(df)
            if pct >= 0.1:
                L.append(f"   {cod:.0f}: {pct:.2f}%, n={int(r['size'])}, taxa={100 * r['mean']:.2f}%")
            else:
                pequenos += pct
        L.append(f"   (códigos com menos de 0,1% da área, juntos: {pequenos:.2f}%)")

    texto = "\n".join(L)
    with open(os.path.join(GLADDIR, "diagnostico_preditores.txt"), "w", encoding="utf-8") as f:
        f.write(texto)
    print(texto)
    print("\nPronto:", os.path.abspath(os.path.join(GLADDIR, "diagnostico_preditores.txt")))


if __name__ == "__main__":
    main()
