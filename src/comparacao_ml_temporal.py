# -*- coding: utf-8 -*-
"""Compara a regressão logística (M3) com Random Forest e gradient boosting, e testa a validação temporal.
Usa a MESMA amostra do modelo principal (mesma semente), as mesmas variáveis do M3 e os mesmos blocos de 50 km.
Precisa de: modelo_logistico.py na mesma pasta, a pasta saida_glad (com glad_2011_pct100m.tif) e a biblioteca scikit-learn
(se faltar: py -m pip install scikit-learn).

Cenários (todos com a AUC calculada em dados que o modelo não viu):
  espacial            5 dobras de blocos de 50 km; evento = cultura em 2015 e 2019 (como no artigo).
  temporal            treino com a transição 2003/2007 -> 2011 (evento = cultura >= 50% em 2011);
                      teste com a transição seguinte 2011 -> 2015/2019, só em pixels ainda sem cultura em 2011.
  temporal_espacial   igual ao temporal, mas o teste é feito só em blocos que ficaram fora do treino (o mais exigente).
Grava em 'resultados_ml': ml_resumo.csv, ml_auc_por_dobra.csv, resumo_ml.txt."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import modelo_logistico as m

SAIDA = "resultados_ml"
N_ARVORES = 200        # Random Forest; baixe para 100 se o computador for lento
SEMENTE = m.SEMENTE


# ------------------------------------------------------------------ amostragem (igual à do modelo principal + GLAD 2011)
def amostrar_temporal(log):
    rng = np.random.default_rng(m.SEMENTE)
    prov = rasterio.open(os.path.join(m.PRED, "Provincia.tif"))
    glad = {a: rasterio.open(os.path.join(m.GLADDIR, f"glad_{a}_pct100m.tif")) for a in (2003, 2007, 2011, 2015, 2019)}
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
    cols = {k: [] for k in list(fontes) + ["linha", "coluna", "evento", "evento_2011", "sem_cultura_2011"]}
    for linha in range(0, prov.height, m.PASSO):
        j = Window(0, linha, prov.width, min(m.PASSO, prov.height - linha))
        p = prov.read(1, window=j)
        g = {a: r.read(1, window=j) for a, r in glad.items()}
        ok = (p != 255) & (p != 0)
        for a in (2003, 2007, 2015, 2019):          # o 2011 não entra na máscara, para a amostra ser igual à do modelo principal
            ok &= g[a] != 255
        risco = ok & (g[2003] < m.LIMIAR) & (g[2007] < m.LIMIAR)
        if not risco.any():
            continue
        idx = np.flatnonzero(risco.ravel())
        sel = idx[rng.random(idx.size) < m.FRACAO]
        cols["linha"].append(linha + sel // prov.width)
        cols["coluna"].append(sel % prov.width)
        cols["evento"].append(((g[2015] >= m.LIMIAR) & (g[2019] >= m.LIMIAR)).ravel()[sel].astype(int))
        g11 = g[2011].ravel()[sel]
        cols["evento_2011"].append(((g11 >= m.LIMIAR) & (g11 != 255)).astype(int))
        cols["sem_cultura_2011"].append(((g11 < m.LIMIAR)).astype(int))   # 255 (sem dados) conta como "não"
        for v, src in fontes.items():
            x = src.read(1, window=j)
            val = m.validos(x, src.nodata)
            s = x.ravel()[sel].astype("float64")
            s[~val.ravel()[sel]] = np.nan
            cols[v].append(s)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    print()
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    log(f"Amostra: {len(df)} pixels; conversões 2015/2019: {int(df.evento.sum())}; conversões até 2011: {int(df.evento_2011.sum())}; "
        f"em risco ainda em 2011: {int(df.sem_cultura_2011.sum())}")
    return df


# ------------------------------------------------------------------ modelos e métricas
def novo_modelo(nome):
    if nome == "RandomForest":
        return RandomForestClassifier(n_estimators=N_ARVORES, min_samples_leaf=100, max_features=0.33, max_samples=0.5,
                                      n_jobs=-1, random_state=SEMENTE)
    if nome == "GradientBoosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                              l2_regularization=1.0, random_state=SEMENTE)
    return None


def prever(nome, Xtr, ytr, Xte):
    if nome == "Logistica":
        A = np.column_stack([np.ones(len(ytr)), Xtr])
        beta, _, _, _ = m.ajustar(A, ytr)
        return 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xte)), Xte]) @ beta, -30, 30)))
    mod = novo_modelo(nome)
    mod.fit(Xtr, ytr)
    return mod.predict_proba(Xte)[:, 1]


def captura(y, p, frac):
    """Percentagem dos eventos que caem nos 'frac' pixels com maior probabilidade prevista."""
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / max(y.sum(), 1))


def metricas(y, p):
    return {"AUC": m.auc(y, p), "Brier": float(np.mean((y - p) ** 2)), "captura_top10": captura(y, p, 0.10),
            "captura_top20": captura(y, p, 0.20)}


def resumir(cenario, modelo, ys, ps, aucs, n_teste, ev_teste):
    y, p = np.concatenate(ys), np.concatenate(ps)
    r = metricas(y, p)
    return {"cenario": cenario, "modelo": modelo, "AUC_media": float(np.mean(aucs)),
            "AUC_dp": float(np.std(aucs)) if len(aucs) > 1 else np.nan, "Brier": r["Brier"],
            "captura_top10": r["captura_top10"], "captura_top20": r["captura_top20"],
            "n_teste": int(n_teste), "eventos_teste": int(ev_teste)}


def avaliar(X, y, y11, sem11, dobra, modelos, log):
    """X: matriz numpy das variáveis do M3; y: evento 2015/2019; y11: evento até 2011; sem11: pixel ainda sem cultura em 2011."""
    linhas, por_dobra = [], []
    sem11 = sem11.astype(bool)
    for nome in modelos:
        t0 = time.time()
        # 1) espacial
        ys, ps, aucs = [], [], []
        for f in range(m.N_FOLDS):
            tr, te = dobra != f, dobra == f
            p = prever(nome, X[tr], y[tr], X[te])
            ys.append(y[te]); ps.append(p); aucs.append(m.auc(y[te], p))
            por_dobra.append({"cenario": "espacial", "modelo": nome, "dobra": f, "AUC": aucs[-1]})
        linhas.append(resumir("espacial", nome, ys, ps, aucs, len(y), y.sum()))
        # 2) temporal (treino: evento até 2011; teste: pixels sem cultura em 2011, evento 2015/2019)
        te = sem11
        p = prever(nome, X, y11, X[te])
        r = metricas(y[te], p)
        linhas.append({"cenario": "temporal", "modelo": nome, "AUC_media": r["AUC"], "AUC_dp": np.nan, "Brier": r["Brier"],
                       "captura_top10": r["captura_top10"], "captura_top20": r["captura_top20"],
                       "n_teste": int(te.sum()), "eventos_teste": int(y[te].sum())})
        # 3) temporal + espacial
        ys, ps, aucs, nt = [], [], [], 0
        for f in range(m.N_FOLDS):
            tr = dobra != f
            te = (dobra == f) & sem11
            p = prever(nome, X[tr], y11[tr], X[te])
            ys.append(y[te]); ps.append(p); aucs.append(m.auc(y[te], p)); nt += int(te.sum())
            por_dobra.append({"cenario": "temporal_espacial", "modelo": nome, "dobra": f, "AUC": aucs[-1]})
        linhas.append(resumir("temporal_espacial", nome, ys, ps, aucs, nt, np.concatenate(ys).sum()))
        log(f"{nome}: concluído em {(time.time() - t0) / 60:.1f} min")
    return pd.DataFrame(linhas), pd.DataFrame(por_dobra)


def principal():
    os.makedirs(SAIDA, exist_ok=True)
    arq = open(os.path.join(SAIDA, "resumo_ml.txt"), "w", encoding="utf-8")

    def log(t):
        print(t)
        arq.write(t + "\n")

    df = amostrar_temporal(log)
    cont, cat, info = m.preparar(df, log)
    y = info["evento"].values.astype(float)
    y11 = info["evento_2011"].values.astype(float)
    sem11 = info["sem_cultura_2011"].values
    X, media, desvio, grupos = m.montar(cont, cat, info)
    bio = ["Precip", "Declividade", "Declividade2", "Altitude", "Altitude2"] + grupos["Temp"][0] + grupos["Solo"][0] + grupos["Geo"][0]
    ace = ["log_Estradas", "log_Rodovias", "log_Rios", "log_Regadios"]
    cols = bio + ace + grupos["Prov"][0]
    log(f"Variáveis do M3: {len(cols)}; pixels: {len(y)}; conversões: {int(y.sum())}")
    bloco = (info["linha"].values // m.BLOCO).astype(int) * 100000 + (info["coluna"].values // m.BLOCO).astype(int)
    ids = np.unique(bloco)
    rng = np.random.default_rng(m.SEMENTE)
    dobra_do_bloco = dict(zip(rng.permutation(ids), np.arange(len(ids)) % m.N_FOLDS))
    dobra = np.array([dobra_do_bloco[b] for b in bloco])

    res, folds = avaliar(X[cols].values, y, y11, sem11, dobra, ["Logistica", "RandomForest", "GradientBoosting"], log)
    res.to_csv(os.path.join(SAIDA, "ml_resumo.csv"), index=False, encoding="utf-8-sig")
    folds.to_csv(os.path.join(SAIDA, "ml_auc_por_dobra.csv"), index=False, encoding="utf-8-sig")
    log("\nResultados (AUC em dados não vistos no treino):\n" + res.round(4).to_string(index=False))
    log("\nNota: no cenário temporal os pixels de teste também estão na amostra de treino (com rótulo 0 em 2011); "
        "o cenário temporal_espacial elimina essa sobreposição e é o mais exigente. captura_topXX = fração das conversões "
        "observadas nos XX% de pixels com maior probabilidade prevista.")
    log("Resultados em: " + os.path.abspath(SAIDA))
    arq.close()


if __name__ == "__main__":
    principal()
