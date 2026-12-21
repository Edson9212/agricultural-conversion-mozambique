# -*- coding: utf-8 -*-
"""Mapa da probabilidade de conversão agrícola (modelo M3) para todo Moçambique, a 100 m.
Usa os coeficientes já calculados (resultados_modelo\\coeficientes_M3_mais_provincia.csv e padronizacao.csv),
as tabelas de solo e geologia e os mesmos rasters do modelo. Precisa de modelo_logistico.py na mesma pasta.
Só são calculados os pixels da população em risco: dentro do país, com todos os dados, e SEM cultura
(GLAD) em 2003 e 2007. Os restantes ficam sem valor (nodata).
Saídas em 'saida_mapa':
  prob_conversao_M3.tif   Float32, probabilidade (0 a 1), nodata -9999
  classe_risco_M3.tif     Byte, 1 (muito baixa) a 5 (muito alta), nodata 0
  resumo_mapa.txt / resumo_mapa_classes.csv / resumo_mapa_provincias.csv
"""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import modelo_logistico as m

PASTA_MODELO = "resultados_modelo"
SAIDA = "saida_mapa"
CORTES = [0.005, 0.01, 0.02, 0.04]          # limites das classes de risco (probabilidade)
ROTULOS = ["1 Muito baixa (<0,5%)", "2 Baixa (0,5-1%)", "3 Média (1-2%)", "4 Alta (2-4%)", "5 Muito alta (>=4%)"]
REF = {"Temp": "T6", "Solo": "Luvissolos_Lixissolos", "Geo": "Gnaisses_granitoides", "Prov": "Niassa"}
EXCLUIDOS = {"Sem_dados_ou_agua", "Agua"}


def buscar(cod, tabela):
    chaves, vals, fallback = tabela
    ok = np.isfinite(cod)
    c = np.where(ok, np.rint(np.where(ok, cod, 0)), -1).astype("int64")
    pos = np.clip(np.searchsorted(chaves, c), 0, len(chaves) - 1)
    out = np.where(chaves[pos] == c, vals[pos], fallback)
    out[~ok] = np.nan
    return out


class Modelo:
    def __init__(self, pasta=PASTA_MODELO):
        t = pd.read_csv(os.path.join(pasta, "coeficientes_M3_mais_provincia.csv"))
        self.b = dict(zip(t.variavel, t.coef))
        p = pd.read_csv(os.path.join(pasta, "padronizacao.csv")).set_index("variavel")
        self.media, self.desvio = p["media"].to_dict(), p["desvio"].to_dict()
        self.ref = dict(REF)
        resumo = os.path.join(pasta, "resumo_modelos.txt")
        if os.path.exists(resumo):
            for linha in open(resumo, encoding="utf-8"):
                if linha.startswith("Categorias de referência:"):
                    for par in linha.split(":", 1)[1].split(";"):
                        k, _, v = par.strip().partition("=")
                        if k in self.ref and v:
                            self.ref[k] = v.strip()
        print("Categorias de referência usadas:", self.ref)
        self.solo = self._tabela(m.ler_tabela("tabela_solo.csv"), "Solo", "Outros")
        self.geo = self._tabela(m.ler_tabela("tabela_geologia.csv"), "Geo", "Outros")
        self.temp = self._tabela(m.TEMP, "Temp")
        self.prov = self._tabela(m.PROV, "Prov")

    def _coef(self, pref, g):
        if g in EXCLUIDOS:
            return np.nan
        if f"{pref}:{g}" in self.b:
            return self.b[f"{pref}:{g}"]
        return 0.0 if g == self.ref[pref] else np.nan

    def _tabela(self, dic, pref, fallback=None):
        chaves = np.array(sorted(dic))
        vals = np.array([self._coef(pref, dic[k]) for k in chaves], dtype="float64")
        return chaves, vals, (self._coef(pref, fallback) if fallback else np.nan)

    def eta(self, a):
        e = np.full(a["Precip"].shape, self.b["(intercepto)"])
        for v in ("Estradas", "Rodovias", "Rios", "Regadios"):
            k = "log_" + v
            e = e + self.b[k] * (np.log1p(a[v] / 1000.0) - self.media[k]) / self.desvio[k]
        e = e + self.b["Precip"] * (a["Precip"] / 100.0 - self.media["Precip"]) / self.desvio["Precip"]
        for v, esc in (("Declividade", 1.0), ("Altitude", 100.0)):
            z = (a[v] / esc - self.media[v]) / self.desvio[v]
            e = e + self.b[v] * z + self.b[v + "2"] * z ** 2
        for tab, campo in ((self.temp, "Temperatura"), (self.solo, "Solo"), (self.geo, "Geologia"), (self.prov, "Provincia")):
            e = e + buscar(a[campo], tab)
        return e

    def prob(self, a):
        return 1.0 / (1.0 + np.exp(-np.clip(self.eta(a), -30, 30)))


def abrir_fontes(prov):
    fontes = {}
    for v in m.CONT_RASTER + m.CAT_RASTER:
        if v == "Abastecimento":
            continue
        p = os.path.join(m.PRED, v + ".tif")
        if v == "Estradas" and os.path.exists(m.ESTRADAS_NOVA):
            p = m.ESTRADAS_NOVA
        fontes[v] = rasterio.open(p)
    for v in m.EXTRA:
        fontes[v] = m.WarpedVRT(rasterio.open(os.path.join(m.PROC, v + ".tif")), crs=prov.crs, transform=prov.transform,
                                width=prov.width, height=prov.height, resampling=m.Resampling.average, nodata=-9999,
                                dtype="float32")
    return fontes


def principal():
    os.makedirs(SAIDA, exist_ok=True)
    modelo = Modelo()
    prov = rasterio.open(os.path.join(m.PRED, "Provincia.tif"))
    glad = {a: rasterio.open(os.path.join(m.GLADDIR, f"glad_{a}_pct100m.tif")) for a in (2003, 2007, 2015, 2019)}
    fontes = abrir_fontes(prov)
    perfil = prov.profile.copy()
    for k in ("blockxsize", "blockysize", "tiled", "photometric", "interleave"):
        perfil.pop(k, None)
    perfil.update(count=1, compress="lzw", BIGTIFF="IF_SAFER")
    out_p = rasterio.open(os.path.join(SAIDA, "prob_conversao_M3.tif"), "w", **{**perfil, "dtype": "float32", "nodata": -9999})
    out_c = rasterio.open(os.path.join(SAIDA, "classe_risco_M3.tif"), "w", **{**perfil, "dtype": "uint8", "nodata": 0})
    nome_prov = sorted(set(m.PROV.values()))
    cod_prov = {c: nome_prov.index(n) for c, n in m.PROV.items()}
    n_cl, ev_cl, pr_cl = np.zeros(5), np.zeros(5), np.zeros(5)
    n_pv, ev_pv, pr_pv = np.zeros(len(nome_prov)), np.zeros(len(nome_prov)), np.zeros(len(nome_prov))
    for linha in range(0, prov.height, m.PASSO):
        j = Window(0, linha, prov.width, min(m.PASSO, prov.height - linha))
        p = prov.read(1, window=j)
        g = {a: r.read(1, window=j) for a, r in glad.items()}
        ok = (p != 255) & (p != 0)
        for x in g.values():
            ok &= x != 255
        ok &= (g[2003] < m.LIMIAR) & (g[2007] < m.LIMIAR)
        prob_j = np.full(p.shape, -9999, dtype="float32")
        cls_j = np.zeros(p.shape, dtype="uint8")
        if ok.any():
            a = {}
            for v, src in fontes.items():
                x = src.read(1, window=j).astype("float64")
                x[~m.validos(x, src.nodata)] = np.nan
                a[v] = x
            pr = modelo.prob(a)
            bom = ok & np.isfinite(pr)
            prob_j[bom] = pr[bom]
            cl = np.digitize(pr, CORTES)
            cls_j[bom] = cl[bom] + 1
            evento = ((g[2015] >= m.LIMIAR) & (g[2019] >= m.LIMIAR))[bom]
            c0, pb = cl[bom], pr[bom]
            n_cl += np.bincount(c0, minlength=5)
            ev_cl += np.bincount(c0, weights=evento, minlength=5)
            pr_cl += np.bincount(c0, weights=pb, minlength=5)
            idx = np.array([cod_prov.get(int(c), -1) for c in range(256)])[p[bom].astype(int)]
            k = idx >= 0
            n_pv += np.bincount(idx[k], minlength=len(nome_prov))
            ev_pv += np.bincount(idx[k], weights=evento[k], minlength=len(nome_prov))
            pr_pv += np.bincount(idx[k], weights=pb[k], minlength=len(nome_prov))
        out_p.write(prob_j, 1, window=j)
        out_c.write(cls_j, 1, window=j)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    print()
    out_p.close()
    out_c.close()
    ha = (abs(prov.transform.a) * abs(prov.transform.e)) / 10000.0
    cl = pd.DataFrame({"classe": ROTULOS, "area_ha": n_cl * ha, "area_%": 100 * n_cl / n_cl.sum(),
                       "prob_media_prevista_%": 100 * pr_cl / np.maximum(n_cl, 1),
                       "conversao_observada_%": 100 * ev_cl / np.maximum(n_cl, 1), "pixels_convertidos": ev_cl})
    pv = pd.DataFrame({"provincia": nome_prov, "area_em_risco_ha": n_pv * ha, "prob_media_prevista_%": 100 * pr_pv / np.maximum(n_pv, 1),
                       "conversao_observada_%": 100 * ev_pv / np.maximum(n_pv, 1)})
    cl.round(3).to_csv(os.path.join(SAIDA, "resumo_mapa_classes.csv"), index=False, encoding="utf-8-sig")
    pv.round(3).to_csv(os.path.join(SAIDA, "resumo_mapa_provincias.csv"), index=False, encoding="utf-8-sig")
    texto = (f"Pixels em risco: {int(n_cl.sum())} ({n_cl.sum() * ha:,.0f} ha)\n"
             f"Probabilidade média prevista: {100 * pr_cl.sum() / n_cl.sum():.3f}%  |  conversão observada: {100 * ev_cl.sum() / n_cl.sum():.3f}%\n\n"
             "Por classe de risco (conversão observada = pixels que de facto passaram a cultura em 2015 e 2019):\n" + cl.round(2).to_string(index=False) +
             "\n\nPor província:\n" + pv.round(2).to_string(index=False) + "\n")
    print(texto)
    open(os.path.join(SAIDA, "resumo_mapa.txt"), "w", encoding="utf-8").write(texto)
    print("Mapas em:", os.path.abspath(SAIDA))


if __name__ == "__main__":
    principal()
