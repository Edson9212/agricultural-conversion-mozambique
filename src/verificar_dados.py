# -*- coding: utf-8 -*-
"""Transicoes agricolas e controlo dos preditores (somente leitura dos dados)."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import rasterio
from rasterio.windows import Window

PASTA = config.PREDITORES
SAIDA = "verificacao_dados.txt"
ANOS = ["2011", "2024", "2025"]
VARS = ["Abastecimento", "Estradas", "Geologia", "Posto_administrativo", "Precip",
        "Provincia", "Regadios", "Rios", "Rodovias", "Solo", "Temperatura"]


def main():
    agri = [rasterio.open(os.path.join(PASTA, f"Agricultura_{a}.tif")) for a in ANOS]
    pred = {v: rasterio.open(os.path.join(PASTA, v + ".tif")) for v in VARS}
    ref = agri[0]
    for r in agri + list(pred.values()):
        assert (r.shape, r.transform, r.crs) == (ref.shape, ref.transform, ref.crs), "Grelha diferente: " + r.name

    combos = np.zeros(8, dtype=np.int64)
    parcial = 0
    est = {v: {"min": np.inf, "max": -np.inf, "falta": 0, "teto": 0} for v in VARS}
    for linha in range(0, ref.height, 512):
        j = Window(0, linha, ref.width, min(512, ref.height - linha))
        a = [r.read(1, window=j) for r in agri]
        ok = [(x == 0) | (x == 1) for x in a]
        todos = ok[0] & ok[1] & ok[2]
        parcial += int(((ok[0] | ok[1] | ok[2]) & ~todos).sum())
        codigo = a[0][todos].astype(np.int64) * 4 + a[1][todos] * 2 + a[2][todos]
        combos += np.bincount(codigo, minlength=8)
        for v, r in pred.items():
            x = r.read(1, window=j)[todos]
            valido = np.isfinite(x)
            if r.nodata is not None:
                valido &= x != r.nodata
            e = est[v]
            e["falta"] += int((~valido).sum())
            x = x[valido]
            if x.size:
                e["min"] = min(e["min"], float(x.min()))
                e["max"] = max(e["max"], float(x.max()))
                e["teto"] += int((x == 32767).sum())
        print(f"\r{100 * (linha + j.height) / ref.height:.0f}%", end="", flush=True)

    total = int(combos.sum())
    with open(SAIDA, "w", encoding="utf-8") as f:
        f.write(f"Pixels com dados nos 3 anos: {total}\n")
        f.write(f"Pixels com dados só em alguns anos: {parcial}\n\n")
        f.write("2011 2024 2025 : pixels (ha)\n")
        for c in range(8):
            f.write(f"   {c >> 2}    {(c >> 1) & 1}    {c & 1} : {combos[c]}\n")
        f.write("\nPreditores (nos pixels com dados nos 3 anos)\n")
        for v, e in est.items():
            f.write(f"{v}: min={e['min']} max={e['max']} sem_dado={e['falta']} iguais_a_32767={e['teto']}\n")
    print("\nPronto:", os.path.abspath(SAIDA))


if __name__ == "__main__":
    main()
