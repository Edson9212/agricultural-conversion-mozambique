# -*- coding: utf-8 -*-
"""Regressão logística da conversão agrícola em Moçambique (GLAD: sem cultura em 2003 e 2007 ->
cultura em 2015 e 2019). Só lê os dados; grava os resultados na pasta 'resultados_modelo'.
Requer: preparar_glad.py já executado (pasta saida_glad), tabela_solo.csv e tabela_geologia.csv
na mesma pasta deste script, e (opcional) distancia_estradas.py já executado."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from scipy.stats import norm, rankdata

# ------------------------------------------------------------------ configuração
PRED = config.PREDITORES
PROC = config.GLAD_ORIGINAIS
GLADDIR = "saida_glad"
ESTRADAS_NOVA = os.path.join("saida_estradas", "Estradas_distancia_m.tif")  # usada se existir
SAIDA = "resultados_modelo"
AQUI = os.path.dirname(os.path.abspath(__file__))

LIMIAR = 50                 # % de cultura num pixel de 100 m para o contar como agrícola
FRACAO = 0.01               # fração da população em risco que entra na amostra
BLOCO = 500                 # lado dos blocos espaciais (pixels de 100 m = 50 km)
N_FOLDS = 5
INCLUIR_ABASTECIMENTO = False
SEMENTE = 42
PASSO = 512

PROV = {1: "Cabo_Delgado", 2: "Gaza", 3: "Inhambane", 4: "Manica", 5: "Maputo_Provincia",
        6: "Maputo_Provincia", 7: "Nampula", 8: "Niassa", 9: "Sofala", 10: "Tete", 11: "Zambezia"}
TEMP = {1: "T1_3", 2: "T1_3", 3: "T1_3", 4: "T4", 5: "T5", 6: "T6"}
DIST = ["Estradas", "Rodovias", "Rios", "Regadios", "Abastecimento"]
CONT_RASTER = DIST + ["Precip"]
CAT_RASTER = ["Solo", "Geologia", "Temperatura", "Provincia"]
EXTRA = ["Declividade", "Altitude"]


# ------------------------------------------------------------------ amostragem
def validos(x, nodata):
    ok = np.ones(x.shape, dtype=bool)
    if x.dtype.kind == "f":
        ok &= np.isfinite(x)
    if nodata is not None:
        ok &= x != nodata
    return ok


def amostrar(log):
    rng = np.random.default_rng(SEMENTE)
    prov = rasterio.open(os.path.join(PRED, "Provincia.tif"))
    glad = {a: rasterio.open(os.path.join(GLADDIR, f"glad_{a}_pct100m.tif")) for a in (2003, 2007, 2015, 2019)}
    fontes = {}
    for v in CONT_RASTER + CAT_RASTER:
        p = os.path.join(PRED, v + ".tif")
        if v == "Estradas" and os.path.exists(ESTRADAS_NOVA):
            p = ESTRADAS_NOVA
            log("Estradas: a usar a distância nova (" + ESTRADAS_NOVA + ")")
        elif v == "Estradas":
            log("Estradas: a usar o raster ANTIGO (cortado em 32 767 m)")
        fontes[v] = rasterio.open(p)
    for v in EXTRA:
        p = os.path.join(PROC, v + ".tif")
        fontes[v] = WarpedVRT(rasterio.open(p), crs=prov.crs, transform=prov.transform, width=prov.width,
                              height=prov.height, resampling=Resampling.average, nodata=-9999, dtype="float32")
    cols = {k: [] for k in list(fontes) + ["linha", "coluna", "evento"]}
    n_pop = 0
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
        n_pop += int(risco.sum())
        evento = (g[2015] >= LIMIAR) & (g[2019] >= LIMIAR)
        idx = np.flatnonzero(risco.ravel())
        sel = idx[rng.random(idx.size) < FRACAO]
        cols["linha"].append(linha + sel // prov.width)
        cols["coluna"].append(sel % prov.width)
        cols["evento"].append(evento.ravel()[sel].astype(int))
        for v, src in fontes.items():
            x = src.read(1, window=j)
            val = validos(x, src.nodata)
            s = x.ravel()[sel].astype("float64")
            s[~val.ravel()[sel]] = np.nan
            cols[v].append(s)
        print(f"\r{100 * (linha + j.height) / prov.height:.0f}%", end="", flush=True)
    print()
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    log(f"População em risco: {n_pop} pixels; amostra: {len(df)} pixels ({100 * df.evento.mean():.2f}% de conversões)")
    return df


# ------------------------------------------------------------------ preparação das variáveis
def ler_tabela(nome):
    t = pd.read_csv(os.path.join(config.METADATA, nome), sep=None, engine="python", encoding="utf-8-sig")
    return dict(zip(t["codigo_raster"].astype(int), t["grupo_modelo"].astype(str)))


def preparar(df, log):
    solo, geo = ler_tabela("tabela_solo.csv"), ler_tabela("tabela_geologia.csv")
    d = pd.DataFrame(index=df.index)
    d["grupo_solo"] = df["Solo"].round().map(solo)
    d["grupo_geo"] = df["Geologia"].round().map(geo)
    d["grupo_temp"] = df["Temperatura"].round().map(TEMP)
    d["grupo_prov"] = df["Provincia"].round().map(PROV)
    for v, c in (("Solo", "grupo_solo"), ("Geologia", "grupo_geo")):
        n_sem = int((d[c].isna() & df[v].notna()).sum())
        if n_sem:
            log(f"Aviso: {n_sem} pixels com código de {v} que não está na tabela; ficam como 'Outros'.")
            d.loc[d[c].isna() & df[v].notna(), c] = "Outros"
    cont = pd.DataFrame(index=df.index)
    for v in DIST:
        cont["log_" + v] = np.log1p(df[v] / 1000.0)
    cont["Precip"] = df["Precip"] / 100.0
    cont["Declividade"] = df["Declividade"]
    cont["Altitude"] = df["Altitude"] / 100.0
    usados = pd.concat([cont, d], axis=1)
    bom = usados.notna().all(axis=1)
    bom &= d["grupo_solo"] != "Sem_dados_ou_agua"
    bom &= d["grupo_geo"] != "Agua"
    log(f"Pixels excluídos (sem dados, água ou solo sem classificação): {int((~bom).sum())} de {len(df)}")
    return cont[bom], d[bom], df.loc[bom]


def montar(cont, cat, info):
    media, desvio = cont.mean(), cont.std()
    z = (cont - media) / desvio
    X = z.copy()
    X["Declividade2"] = z["Declividade"] ** 2
    X["Altitude2"] = z["Altitude"] ** 2
    grupos = {}
    for prefixo, col in (("Temp", "grupo_temp"), ("Solo", "grupo_solo"), ("Geo", "grupo_geo"), ("Prov", "grupo_prov")):
        ref = cat[col].value_counts().index[0]
        dm = pd.get_dummies(cat[col]).drop(columns=ref).astype(float)
        dm.columns = [f"{prefixo}:{c}" for c in dm.columns]
        grupos[prefixo] = (list(dm.columns), ref)
        X = pd.concat([X, dm], axis=1)
    return X, media, desvio, grupos


# ------------------------------------------------------------------ regressão logística
def ajustar(X, y, ridge=1e-6, max_iter=50):
    n, k = X.shape
    beta = np.zeros(k)
    beta[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(max_iter):
        eta = X @ beta
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        w = np.maximum(p * (1 - p), 1e-10)
        xtw = X.T * w
        nova = np.linalg.solve(xtw @ X + ridge * np.eye(k), xtw @ (eta + (y - p) / w))
        parou = np.max(np.abs(nova - beta)) < 1e-8
        beta = nova
        if parou:
            break
    eta = X @ beta
    p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
    w = np.maximum(p * (1 - p), 1e-10)
    A = (X.T * w) @ X + ridge * np.eye(k)
    return beta, p, A, float(np.sum(y * eta - np.logaddexp(0, eta)))


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def coeficientes(nomes, beta, p, A, X, y, cluster):
    Ainv = np.linalg.inv(A)
    S = pd.DataFrame(X * (y - p)[:, None]).groupby(cluster).sum().values
    G, n, k = S.shape[0], len(y), len(beta)
    robusta = (G / (G - 1)) * ((n - 1) / (n - k)) * Ainv @ (S.T @ S) @ Ainv
    ep_r, ep_n = np.sqrt(np.diag(robusta)), np.sqrt(np.diag(Ainv))
    t = pd.DataFrame({"variavel": nomes, "coef": beta, "ep_robusto": ep_r,
                      "OR": np.exp(beta), "IC95_inf": np.exp(beta - 1.96 * ep_r), "IC95_sup": np.exp(beta + 1.96 * ep_r),
                      "p_robusto": 2 * norm.sf(np.abs(beta / ep_r)),
                      "ep_ingenuo": ep_n, "p_ingenuo": 2 * norm.sf(np.abs(beta / ep_n))})
    return t, G


def principal():
    os.makedirs(SAIDA, exist_ok=True)
    arq = open(os.path.join(SAIDA, "resumo_modelos.txt"), "w", encoding="utf-8")

    def log(t):
        print(t)
        arq.write(t + "\n")

    df = amostrar(log)
    cont, cat, info = preparar(df, log)
    y = info["evento"].values.astype(float)
    X, media, desvio, grupos = montar(cont, cat, info)
    log(f"Amostra final: {len(y)} pixels, {int(y.sum())} conversões ({100 * y.mean():.2f}%)")
    log("Categorias de referência: " + "; ".join(f"{k}={v[1]}" for k, v in grupos.items()))
    pd.DataFrame({"variavel": media.index, "media": media.values, "desvio": desvio.values}).to_csv(
        os.path.join(SAIDA, "padronizacao.csv"), index=False, encoding="utf-8-sig")

    bio = ["Precip", "Declividade", "Declividade2", "Altitude", "Altitude2"] + grupos["Temp"][0] + grupos["Solo"][0] + grupos["Geo"][0]
    ace = ["log_Estradas", "log_Rodovias", "log_Rios", "log_Regadios"] + (["log_Abastecimento"] if INCLUIR_ABASTECIMENTO else [])
    modelos = {"M1_biofisico": bio, "M2_mais_acessibilidade": bio + ace, "M3_mais_provincia": bio + ace + grupos["Prov"][0]}

    bloco = (info["linha"].values // BLOCO).astype(int) * 100000 + (info["coluna"].values // BLOCO).astype(int)
    ids = np.unique(bloco)
    rng = np.random.default_rng(SEMENTE)
    dobra_do_bloco = dict(zip(rng.permutation(ids), np.arange(len(ids)) % N_FOLDS))
    dobra = np.array([dobra_do_bloco[b] for b in bloco])

    linhas, p_cv_m3 = [], None
    for nome, cols in modelos.items():
        M = np.column_stack([np.ones(len(y)), X[cols].values])
        nomes = ["(intercepto)"] + cols
        beta, p, A, ll = ajustar(M, y)
        tab, G = coeficientes(nomes, beta, p, A, M, y, bloco)
        tab.to_csv(os.path.join(SAIDA, f"coeficientes_{nome}.csv"), index=False, encoding="utf-8-sig")
        ll0 = len(y) * (y.mean() * np.log(y.mean()) + (1 - y.mean()) * np.log(1 - y.mean()))
        p_cv = np.zeros(len(y))
        auc_f = []
        for f in range(N_FOLDS):
            tr, te = dobra != f, dobra == f
            b_f, _, _, _ = ajustar(M[tr], y[tr])
            p_cv[te] = 1 / (1 + np.exp(-np.clip(M[te] @ b_f, -30, 30)))
            auc_f.append(auc(y[te], p_cv[te]))
        if nome.startswith("M3"):
            p_cv_m3 = p_cv
            Z = M[:, 1:]
            vif = np.diag(np.linalg.inv(np.corrcoef(Z, rowvar=False)))
            pd.DataFrame({"variavel": cols, "VIF": vif}).to_csv(os.path.join(SAIDA, "VIF_M3.csv"), index=False, encoding="utf-8-sig")
            log(f"VIF máximo no M3: {vif.max():.1f} ({cols[int(vif.argmax())]})")
        linhas.append({"modelo": nome, "parametros": len(beta), "AIC": round(2 * len(beta) - 2 * ll, 1),
                       "pseudoR2_McFadden": round(1 - ll / ll0, 4), "AUC_treino": round(auc(y, p), 4),
                       "AUC_blocos_media": round(float(np.mean(auc_f)), 4), "AUC_blocos_dp": round(float(np.std(auc_f)), 4),
                       "Brier": round(float(np.mean((y - p) ** 2)), 5), "blocos_50km": G})
    comp = pd.DataFrame(linhas)
    comp.to_csv(os.path.join(SAIDA, "comparacao_modelos.csv"), index=False, encoding="utf-8-sig")
    log("\nComparação dos modelos:\n" + comp.to_string(index=False))

    dec = pd.qcut(p_cv_m3, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p_cv_m3, "y": y}).groupby(dec, observed=True).agg(
        n=("y", "size"), prob_prevista=("p", "mean"), taxa_observada=("y", "mean")).reset_index(drop=True)
    cal.to_csv(os.path.join(SAIDA, "calibracao_M3.csv"), index=False, encoding="utf-8-sig")
    log("\nCalibração do M3 (previsões fora dos blocos de treino):\n" + cal.round(4).to_string(index=False))

    t3 = pd.read_csv(os.path.join(SAIDA, "coeficientes_M3_mais_provincia.csv"))
    t3 = t3[t3.variavel != "(intercepto)"].sort_values("p_robusto")
    log("\nM3: 15 variáveis mais significativas (OR por 1 desvio-padrão nas contínuas):\n" +
        t3.head(15)[["variavel", "OR", "IC95_inf", "IC95_sup", "p_robusto"]].round(4).to_string(index=False))
    log("\nNota: os erros-padrão e p-valores usam agrupamento por blocos de 50 km (robustos à autocorrelação espacial). "
        "A validação (AUC_blocos) deixa blocos inteiros de fora do treino.")
    log("Resultados em: " + os.path.abspath(SAIDA))
    arq.close()


if __name__ == "__main__":
    principal()
