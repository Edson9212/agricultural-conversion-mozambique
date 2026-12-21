# -*- coding: utf-8 -*-
"""Análises de sensibilidade do modelo M3 (conversão agrícola, GLAD). Usa funções do modelo_logistico.py,
que tem de estar na mesma pasta, e as mesmas tabelas de solo e geologia.
Variantes:
  A_base            limiar 50%, ausência em 2003 e 2007, cultura em 2015 e 2019 (como no modelo principal)
  B_limiar25        limiar 25%
  C_limiar75        limiar 75%
  D_ausente_2011    ausência também em 2011 (população em risco mais restrita)
  E_so_2019         evento = cultura em 2019 (não exige 2015)
  F_com_abastecimento  modelo base + distância a abastecimento de água
Só lê os dados; grava em 'resultados_sensibilidade'."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import modelo_logistico as m

SAIDA = "resultados_sensibilidade"
LIMITE_MAX = 75            # a amostra cobre a população em risco do limiar mais permissivo
EPOCAS = (2003, 2007, 2011, 2015, 2019)


def amostrar_todas(log):
    """Amostra 1% dos pixels sem cultura (<75%) em 2003 e 2007 e guarda a % de cultura de cada época."""
    rng = np.random.default_rng(m.SEMENTE)
    prov = rasterio.open(os.path.join(m.PRED, "Provincia.tif"))
    glad = {a: rasterio.open(os.path.join(m.GLADDIR, f"glad_{a}_pct100m.tif")) for a in EPOCAS}
    fontes = {}
    for v in m.CONT_RASTER + m.CAT_RASTER:
        p = os.path.join(m.PRED, v + ".tif")
        if v == "Estradas" and os.path.exists(m.ESTRADAS_NOVA):
            p = m.ESTRADAS_NOVA
        fontes[v] = rasterio.open(p)
    for v in m.EXTRA:
        p = os.path.join(m.PROC, v + ".tif")
        fontes[v] = m.WarpedVRT(rasterio.open(p), crs=prov.crs, transform=prov.transform, width=prov.width,
                                height=prov.height, resampling=m.Resampling.average, nodata=-9999, dtype="float32")
    cols = {k: [] for k in list(fontes) + ["linha", "coluna"] + [f"g{a}" for a in EPOCAS]}
    for linha in range(0, prov.height, m.PASSO):
        j = Window(0, linha, prov.width, min(m.PASSO, prov.height - linha))
        p = prov.read(1, window=j)
        g = {a: r.read(1, window=j) for a, r in glad.items()}
        ok = (p != 255) & (p != 0)
        for x in g.values():
            ok &= x != 255
        risco = ok & (g[2003] < LIMITE_MAX) & (g[2007] < LIMITE_MAX)
        if not risco.any():
            continue
        idx = np.flatnonzero(risco.ravel())
        sel = idx[rng.random(idx.size) < m.FRACAO]
        cols["linha"].append(linha + sel // prov.width)
        cols["coluna"].append(sel % prov.width)
        for a in EPOCAS:
            cols[f"g{a}"].append(g[a].ravel()[sel].astype("float64"))
        for v, src in fontes.items():
            x = src.read(1, window=j)
            val = m.validos(x, src.nodata)
            s = x.ravel()[sel].astype("float64")
            s[~val.ravel()[sel]] = np.nan
            cols[v].append(s)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    print()
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    log(f"Amostra bruta: {len(df)} pixels")
    return df


def definir(df, nome):
    """Devolve (máscara da população em risco, evento 0/1, incluir abastecimento) para cada variante."""
    g = {a: df[f"g{a}"].values for a in EPOCAS}
    L = 50
    if nome == "B_limiar25":
        L = 25
    if nome == "C_limiar75":
        L = 75
    risco = (g[2003] < L) & (g[2007] < L)
    if nome == "D_ausente_2011":
        risco &= g[2011] < L
    evento = (g[2015] >= L) & (g[2019] >= L)
    if nome == "E_so_2019":
        evento = g[2019] >= L
    return risco, evento.astype(int), nome == "F_com_abastecimento"


def ajustar_variante(df, nome, log):
    risco, evento, abast = definir(df, nome)
    sub = df[risco].copy()
    sub["evento"] = evento[risco]
    cont, cat, info = m.preparar(sub, lambda t: None)
    y = info["evento"].values.astype(float)
    X, media, desvio, grupos = m.montar(cont, cat, info)
    bio = ["Precip", "Declividade", "Declividade2", "Altitude", "Altitude2"] + grupos["Temp"][0] + grupos["Solo"][0] + grupos["Geo"][0]
    ace = ["log_Estradas", "log_Rodovias", "log_Rios", "log_Regadios"] + (["log_Abastecimento"] if abast else [])
    cols = bio + ace + grupos["Prov"][0]
    M = np.column_stack([np.ones(len(y)), X[cols].values])
    bloco = (info["linha"].values // m.BLOCO).astype(int) * 100000 + (info["coluna"].values // m.BLOCO).astype(int)
    ids = np.unique(bloco)
    rng = np.random.default_rng(m.SEMENTE)
    dobra_do_bloco = dict(zip(rng.permutation(ids), np.arange(len(ids)) % m.N_FOLDS))
    dobra = np.array([dobra_do_bloco[b] for b in bloco])
    beta, p, A, ll = m.ajustar(M, y)
    tab, G = m.coeficientes(["(intercepto)"] + cols, beta, p, A, M, y, bloco)
    aucs = []
    for f in range(m.N_FOLDS):
        tr, te = dobra != f, dobra == f
        b_f, _, _, _ = m.ajustar(M[tr], y[tr])
        aucs.append(m.auc(y[te], 1 / (1 + np.exp(-np.clip(M[te] @ b_f, -30, 30)))))
    res = {"variante": nome, "pixels": len(y), "conversoes": int(y.sum()), "taxa_%": round(100 * y.mean(), 2),
           "AUC_treino": round(m.auc(y, p), 4), "AUC_blocos_media": round(float(np.mean(aucs)), 4),
           "AUC_blocos_dp": round(float(np.std(aucs)), 4)}
    log(f"{nome}: {res['pixels']} pixels, {res['conversoes']} conversões, AUC blocos {res['AUC_blocos_media']}")
    return tab, res


def principal(df=None):
    os.makedirs(SAIDA, exist_ok=True)
    arq = open(os.path.join(SAIDA, "resumo_sensibilidade.txt"), "w", encoding="utf-8")

    def log(t):
        print(t)
        arq.write(t + "\n")

    if df is None:
        df = amostrar_todas(log)
    nomes = ["A_base", "B_limiar25", "C_limiar75", "D_ausente_2011", "E_so_2019", "F_com_abastecimento"]
    tabs, resumos = {}, []
    for n in nomes:
        tabs[n], r = ajustar_variante(df, n, log)
        resumos.append(r)
    resumo = pd.DataFrame(resumos)
    resumo.to_csv(os.path.join(SAIDA, "sensibilidade_resumo.csv"), index=False, encoding="utf-8-sig")
    variaveis = [v for v in tabs["F_com_abastecimento"].variavel if v != "(intercepto)"]
    OR = pd.DataFrame({"variavel": variaveis})
    P = pd.DataFrame({"variavel": variaveis})
    for n in nomes:
        t = tabs[n].set_index("variavel")
        OR[n] = [t.OR.get(v, np.nan) for v in variaveis]
        P[n] = [t.p_robusto.get(v, np.nan) for v in variaveis]
    OR.to_csv(os.path.join(SAIDA, "sensibilidade_OR.csv"), index=False, encoding="utf-8-sig")
    P.to_csv(os.path.join(SAIDA, "sensibilidade_p.csv"), index=False, encoding="utf-8-sig")

    # consistência com a variante base: mesmo sentido do efeito e mesma significância
    linhas = []
    for i, v in enumerate(variaveis):
        base_or, base_p = OR.loc[i, "A_base"], P.loc[i, "A_base"]
        if np.isnan(base_or):
            continue
        outras = [n for n in nomes[1:] if not np.isnan(OR.loc[i, n])]
        mesmo_sentido = sum((OR.loc[i, n] > 1) == (base_or > 1) for n in outras)
        mesma_signif = sum((P.loc[i, n] < 0.05) == (base_p < 0.05) for n in outras)
        linhas.append({"variavel": v, "OR_base": round(base_or, 3), "signif_base": base_p < 0.05,
                       "variantes": len(outras), "mesmo_sentido": mesmo_sentido, "mesma_significancia": mesma_signif,
                       "OR_min": round(OR.loc[i, outras].min(), 3), "OR_max": round(OR.loc[i, outras].max(), 3)})
    cons = pd.DataFrame(linhas)
    cons.to_csv(os.path.join(SAIDA, "sensibilidade_consistencia.csv"), index=False, encoding="utf-8-sig")
    log("\nResumo das variantes:\n" + resumo.to_string(index=False))
    log("\nVariáveis cujo sentido ou significância mudam em alguma variante:\n" +
        cons[(cons.mesmo_sentido < cons.variantes) | (cons.mesma_significancia < cons.variantes)].to_string(index=False))
    log("\nOR por 1 desvio-padrão (contínuas), por variante:\n" + OR.round(2).to_string(index=False))
    try:
        with pd.ExcelWriter(os.path.join(SAIDA, "tabela_sensibilidade.xlsx"), engine="openpyxl") as w:
            resumo.to_excel(w, sheet_name="Resumo", index=False)
            OR.round(3).to_excel(w, sheet_name="Odds ratios", index=False)
            P.to_excel(w, sheet_name="p robusto", index=False)
            cons.to_excel(w, sheet_name="Consistencia", index=False)
    except ImportError:
        log("openpyxl não instalado: Excel não gerado (os CSV foram gravados).")
    log("Resultados em: " + os.path.abspath(SAIDA))
    arq.close()


if __name__ == "__main__":
    principal()
