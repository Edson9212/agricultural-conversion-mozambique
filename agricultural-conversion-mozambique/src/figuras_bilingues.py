# -*- coding: utf-8 -*-
"""Gera as figuras, as tabelas e as legendas do artigo em PORTUGUÊS e em INGLÊS, em duas pastas separadas:
    resultados_PT\\  (figuras\\, tabelas\\, legendas_PT.txt, LEIAME_PT.txt)
    resultados_EN\\  (figures\\, tables\\, captions_EN.txt, README_EN.txt)
Lê só os resultados já calculados (não toca nos rasters). Usa, se existirem:
    resultados_modelo\\        (modelo_logistico.py)
    resultados_sensibilidade\\ (sensibilidade.py)
    saida_mapa\\               (mapa_probabilidade.py)
    resultados_ml\\            (comparacao_ml_temporal.py)
Figuras com letra grande (legíveis quando reduzidas à largura de uma página), sem título dentro da imagem
(o título vai na legenda, no texto do artigo) e a 300 dpi."""
import config  # caminhos dos dados e pasta de saída (ver config.py)
import os
import unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

ENTRADA, SENS, MAPA, ML = "resultados_modelo", "resultados_sensibilidade", "saida_mapa", "resultados_ml"
AZUL, CINZA, LARANJA = "#1f5f99", "#7f7f7f", "#d95f02"
DPI = 300
LANGS = ("pt", "en")
PASTAS = {"pt": ("resultados_PT", "figuras", "tabelas"), "en": ("resultados_EN", "figures", "tables")}

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return s.lower().replace("_", "").replace(" ", "").replace(",", "").replace("-", "")


def num(x, lang, nd=2):
    t = f"{x:.{nd}f}"
    return t.replace(".", ",") if lang == "pt" else t


def p_txt(p, lang):
    return "<0,001" if (p < 0.001 and lang == "pt") else "<0.001" if p < 0.001 else num(p, lang, 3)


def existe(*partes):
    return os.path.exists(os.path.join(*partes))


def ler(pasta, nome):
    return pd.read_csv(os.path.join(pasta, nome), encoding="utf-8-sig")


# ------------------------------------------------------------------ nomes nas duas línguas
VAR = {
    "pt": {"log_Estradas": "Distância a estradas (log)", "log_Rodovias": "Distância a rodovias (log)",
           "log_Rios": "Distância a rios (log)", "log_Regadios": "Distância a regadios (log)",
           "log_Abastecimento": "Distância a abastecimento de água (log)", "Precip": "Precipitação",
           "Declividade": "Declividade (linear)", "Declividade2": "Declividade (quadrática)",
           "Altitude": "Altitude (linear)", "Altitude2": "Altitude (quadrática)"},
    "en": {"log_Estradas": "Distance to roads (log)", "log_Rodovias": "Distance to highways (log)",
           "log_Rios": "Distance to rivers (log)", "log_Regadios": "Distance to irrigation schemes (log)",
           "log_Abastecimento": "Distance to water supply points (log)", "Precip": "Precipitation",
           "Declividade": "Slope (linear)", "Declividade2": "Slope (quadratic)",
           "Altitude": "Elevation (linear)", "Altitude2": "Elevation (quadratic)"}}
PREF = {"pt": {"Temp": "Temperatura", "Solo": "Solo", "Geo": "Geologia", "Prov": "Província"},
        "en": {"Temp": "Temperature", "Solo": "Soil", "Geo": "Geology", "Prov": "Province"}}
GRUPO_NOME = {"pt": {0: "Variáveis contínuas", 1: "Temperatura", 2: "Solo", 3: "Geologia", 4: "Província"},
              "en": {0: "Continuous variables", 1: "Temperature", 2: "Soil", 3: "Geology", 4: "Province"}}
# (português, inglês); a chave é normalizada (sem acentos, maiúsculas, vírgulas nem sublinhados)
GRUPOS = {
    "T1_3": ("T1–T3", "T1–T3"), "T4": ("T4", "T4"), "T5": ("T5", "T5"), "T6": ("T6", "T6"),
    "Arenossolos": ("Arenossolos", "Arenosols"), "Cambissolos": ("Cambissolos", "Cambisols"),
    "Ferralsolos_Acrissolos_Nitissolos": ("Ferralsolos, Acrissolos, Nitissolos", "Ferralsols, Acrisols, Nitisols"),
    "Fluvissolos_Gleissolos": ("Fluvissolos, Gleissolos", "Fluvisols, Gleysols"),
    "Leptossolos": ("Leptossolos", "Leptosols"), "Outros": ("Outros", "Others"),
    "Planossolos_Feozems": ("Planossolos, Feozems", "Planosols, Phaeozems"), "Solonetz": ("Solonetz", "Solonetz"),
    "Vertissolos": ("Vertissolos", "Vertisols"), "Luvissolos_Lixissolos": ("Luvissolos, Lixissolos", "Luvisols, Lixisols"),
    "Aluvioes": ("Aluviões", "Alluvium"), "Carbonatadas": ("Rochas carbonatadas", "Carbonate rocks"),
    "Quaternario_indiferenciado": ("Quaternário indiferenciado", "Undifferentiated Quaternary"),
    "Rochas_basicas_ultrabasicas": ("Rochas básicas e ultrabásicas", "Mafic and ultramafic rocks"),
    "Sedimentares": ("Rochas sedimentares", "Sedimentary rocks"), "Terracos_dunas": ("Terraços e dunas", "Terraces and dunes"),
    "Xistos_quartzitos_metavulcanicas": ("Xistos, quartzitos, metavulcânicas", "Schists, quartzites, metavolcanics"),
    "Gnaisses_granitoides": ("Gnaisses, granitoides", "Gneisses, granitoids"),
    "Cabo_Delgado": ("Cabo Delgado", "Cabo Delgado"), "Gaza": ("Gaza", "Gaza"), "Inhambane": ("Inhambane", "Inhambane"),
    "Manica": ("Manica", "Manica"), "Maputo_Provincia": ("Maputo Província", "Maputo Province"),
    "Nampula": ("Nampula", "Nampula"), "Niassa": ("Niassa", "Niassa"), "Sofala": ("Sofala", "Sofala"),
    "Tete": ("Tete", "Tete"), "Zambezia": ("Zambézia", "Zambézia")}
GRUPOS = {norm(k): v for k, v in GRUPOS.items()}
AVISOS = set()


def legivel(v, lang):
    if v in VAR[lang]:
        return VAR[lang][v]
    if ":" in v:
        pref, g = v.split(":", 1)
        k = norm(g)
        if k in GRUPOS:
            nome = GRUPOS[k][0 if lang == "pt" else 1]
        else:
            AVISOS.add(g)
            nome = g.replace("_", " ")
        return f"{PREF[lang].get(pref, pref)}: {nome}"
    return v


def ordem_grupo(v):
    if ":" in v:
        return {"Temp": 1, "Solo": 2, "Geo": 3, "Prov": 4}.get(v.split(":")[0], 0)
    return 0


def formatador(lang):
    return mt.FuncFormatter(lambda x, _: (f"{x:g}".replace(".", ",") if lang == "pt" else f"{x:g}"))


# ------------------------------------------------------------------ figuras
def fig_floresta(lang, pasta):
    t = ler(ENTRADA, "coeficientes_M3_mais_provincia.csv")
    t = t[t.variavel != "(intercepto)"].copy()
    t["g"] = [ordem_grupo(v) for v in t.variavel]
    t = t.sort_values("g", kind="stable").reset_index(drop=True)
    n = len(t)
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(11, 0.36 * n + 2.2))
    for g in sorted(t.g.unique()):
        idx = y[t.g.values == g]
        if g % 2 == 1:
            ax.axhspan(idx.min() - 0.5, idx.max() + 0.5, color="#efefef", zorder=0)
    cor = np.where(t.p_robusto < 0.05, AZUL, CINZA)
    ax.hlines(y, t.IC95_inf, t.IC95_sup, color=cor, lw=2.2, zorder=2)
    ax.scatter(t.OR, y, color=cor, s=48, zorder=3)
    ax.axvline(1, color="black", lw=1, ls="--", zorder=1)
    ax.set_xscale("log")
    lo_x, hi_x = float(t.IC95_inf.min()) / 1.15, float(t.IC95_sup.max()) * 1.15
    ax.set_xlim(lo_x, hi_x)
    ax.set_xticks([v for v in (0.1, 0.2, 0.25, 0.5, 1, 2, 4, 8, 16) if lo_x <= v <= hi_x])
    ax.xaxis.set_major_formatter(formatador(lang))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels([legivel(v, lang) for v in t.variavel], fontsize=12)
    ax.set_ylim(-0.8, n - 0.2)
    ax.set_xlabel("Odds ratio (escala logarítmica) e IC 95%" if lang == "pt" else "Odds ratio (log scale) and 95% CI", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    leg = [Line2D([0], [0], color=AZUL, marker="o", lw=2.2, label="p < 0,05" if lang == "pt" else "p < 0.05"),
           Line2D([0], [0], color=CINZA, marker="o", lw=2.2, label="Não significativo" if lang == "pt" else "Not significant")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=12)
    fig.tight_layout()
    nome = "Figura_4_floresta_M3.png" if lang == "pt" else "Figure_4_forest_plot_M3.png"
    fig.savefig(os.path.join(pasta, nome), dpi=DPI)
    plt.close(fig)


def fig_curvas(lang, pasta):
    c = ler(ENTRADA, "coeficientes_M3_mais_provincia.csv").set_index("variavel")["coef"]
    pad = ler(ENTRADA, "padronizacao.csv").set_index("variavel")
    pt = lang == "pt"

    def z(nome, valor):
        return (valor - pad.loc[nome, "media"]) / pad.loc[nome, "desvio"]

    painel = []
    dist = (("log_Estradas", "Distância a estradas", "Distance to roads", 60),
            ("log_Rodovias", "Distância a rodovias", "Distance to highways", 60),
            ("log_Regadios", "Distância a regadios", "Distance to irrigation schemes", 150),
            ("log_Rios", "Distância a rios", "Distance to rivers", 60),
            ("log_Abastecimento", "Distância a abastecimento", "Distance to water supply", 60))
    for v, tp, te, xmax in dist:
        if v in c.index:
            x = np.linspace(0.1, xmax, 300)
            painel.append((tp if pt else te, x, np.exp(c[v] * z(v, np.log1p(x))), "km", np.expm1(pad.loc[v, "media"])))
    if "Precip" in c.index:
        x = np.linspace(350, 2000, 300)
        painel.append(("Precipitação" if pt else "Precipitation", x, np.exp(c["Precip"] * z("Precip", x / 100)), "mm",
                       pad.loc["Precip", "media"] * 100))
    for v, tp, te, xmax, esc, un_p, un_e in (("Declividade", "Declividade", "Slope", 20, 1, "graus", "degrees"),
                                             ("Altitude", "Altitude", "Elevation", 1500, 100, "m", "m")):
        if v in c.index:
            x = np.linspace(0, xmax, 300)
            zz = z(v, x / esc)
            painel.append((tp if pt else te, x, np.exp(c[v] * zz + c.get(v + "2", 0.0) * zz ** 2), un_p if pt else un_e,
                           pad.loc[v, "media"] * esc))
    n = len(painel)
    cols = 4
    lin = int(np.ceil(n / cols))
    fig, eixos = plt.subplots(lin, cols, figsize=(5.0 * cols, 4.2 * lin), squeeze=False)
    for ax, (titulo, x, o, un, ref) in zip(eixos.ravel(), painel):
        ax.plot(x, o, color=AZUL, lw=2.8)
        ax.axhline(1, color="black", lw=1, ls="--")
        ax.axvline(ref, color=CINZA, lw=1.2, ls=":")
        ax.set_yscale("log")
        ax.set_title(titulo, fontsize=15)
        ax.set_xlabel(un, fontsize=13)
        lo, hi = o.min() / 1.25, o.max() * 1.1
        cand = [0.1, 0.25, 0.5, 1, 2, 4, 8, 16]
        if hi / lo < 2.5:
            cand = [0.8, 0.9, 1, 1.1, 1.25, 1.5]
        tk = [t for t in cand if lo <= t <= hi]
        ax.set_ylim(lo, hi)
        ax.set_yticks(tk)
        ax.yaxis.set_major_formatter(formatador(lang))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
        ax.tick_params(labelsize=12)
        ax.grid(alpha=0.3)
    for ax in eixos.ravel()[n:]:
        ax.axis("off")
    livre = eixos.ravel()[n:]
    if len(livre):
        leg = [Line2D([0], [0], color=AZUL, lw=2.8, label="Odds relativas ao valor médio" if pt else "Odds relative to the mean value"),
               Line2D([0], [0], color="black", lw=1, ls="--", label="Sem efeito (OR = 1)" if pt else "No effect (OR = 1)"),
               Line2D([0], [0], color=CINZA, lw=1.2, ls=":", label="Média da amostra" if pt else "Sample mean")]
        livre[0].legend(handles=leg, loc="center", fontsize=13, frameon=False)
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    fig.text(0.008, 0.5, "Odds de conversão (escala logarítmica)" if pt else "Conversion odds (log scale)", rotation=90,
             va="center", fontsize=14)
    nome = "Figura_5_curvas_efeito.png" if pt else "Figure_5_effect_curves.png"
    fig.savefig(os.path.join(pasta, nome), dpi=DPI)
    plt.close(fig)


def fig_calibracao(lang, pasta):
    if not existe(ENTRADA, "calibracao_M3.csv"):
        return
    t = ler(ENTRADA, "calibracao_M3.csv")
    pt = lang == "pt"
    fig, ax = plt.subplots(figsize=(6.5, 6.2))
    prev, obs = 100 * t.prob_prevista.values, 100 * t.taxa_observada.values
    lim = (0.1, 12)
    ax.plot(lim, lim, color="black", lw=1.2, ls="--", label="Calibração perfeita" if pt else "Perfect calibration")
    ax.plot(prev, obs, color=AZUL, lw=1.5, alpha=0.7)
    ax.scatter(prev, obs, color=AZUL, s=70, zorder=3, label="Decis de probabilidade" if pt else "Probability deciles")
    for i, (a, b) in enumerate(zip(prev, obs), 1):
        ax.annotate(str(i), (a, b), textcoords="offset points", xytext=(6, -12), fontsize=11, color=AZUL)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ticks = [0.1, 0.3, 1, 3, 10]
    for eixo in (ax.xaxis, ax.yaxis):
        eixo.set_major_locator(mt.FixedLocator(ticks))
        eixo.set_major_formatter(formatador(lang))
        eixo.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("Probabilidade prevista (%)" if pt else "Predicted probability (%)", fontsize=13)
    ax.set_ylabel("Conversão observada (%)" if pt else "Observed conversion (%)", fontsize=13)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=12)
    fig.tight_layout()
    nome = "Figura_S1_calibracao_M3.png" if pt else "Figure_S1_calibration_M3.png"
    fig.savefig(os.path.join(pasta, nome), dpi=DPI)
    plt.close(fig)


MODELO_ML = {"pt": {"Logistica": "Regressão logística (M3)", "RandomForest": "Random Forest", "GradientBoosting": "Gradient boosting"},
             "en": {"Logistica": "Logistic regression (M3)", "RandomForest": "Random Forest", "GradientBoosting": "Gradient boosting"}}
CENARIO = {"pt": {"espacial": "Validação espacial\n(blocos de 50 km)", "temporal_espacial": "Temporal + espacial\n(2011 → 2015–2019)",
                  "temporal": "Temporal\n(2011 → 2015–2019)"},
           "en": {"espacial": "Spatial validation\n(50 km blocks)", "temporal_espacial": "Temporal + spatial\n(2011 → 2015–2019)",
                  "temporal": "Temporal\n(2011 → 2015–2019)"}}


def fig_ml(lang, pasta):
    if not existe(ML, "ml_resumo.csv"):
        return
    t = ler(ML, "ml_resumo.csv")
    pt = lang == "pt"
    cenarios = [c for c in ("espacial", "temporal_espacial", "temporal") if c in set(t.cenario)]
    modelos = [m for m in ("Logistica", "RandomForest", "GradientBoosting") if m in set(t.modelo)]
    cores = {"Logistica": AZUL, "RandomForest": LARANJA, "GradientBoosting": "#4daf4a"}
    fig, ax = plt.subplots(figsize=(10, 6))
    larg = 0.8 / len(modelos)
    for j, m in enumerate(modelos):
        xs, ys, es = [], [], []
        for i, c in enumerate(cenarios):
            r = t[(t.cenario == c) & (t.modelo == m)]
            if len(r):
                xs.append(i + (j - (len(modelos) - 1) / 2) * larg)
                ys.append(float(r.AUC_media.iloc[0]))
                es.append(float(r.AUC_dp.iloc[0]) if pd.notna(r.AUC_dp.iloc[0]) else 0)
        ax.bar(xs, ys, larg * 0.92, yerr=es, capsize=4, color=cores[m], label=MODELO_ML[lang][m], zorder=3)
        for x, y_ in zip(xs, ys):
            ax.text(x, 0.505, num(y_, lang, 3), ha="center", va="bottom", fontsize=11, color="white", fontweight="bold", zorder=4)
    ax.set_xticks(range(len(cenarios)))
    ax.set_xticklabels([CENARIO[lang][c] for c in cenarios], fontsize=12)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUC" + (" (média ± desvio-padrão)" if pt else " (mean ± SD)"), fontsize=13)
    ax.yaxis.set_major_formatter(formatador(lang))
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=12)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    fig.tight_layout()
    nome = "Figura_7_comparacao_modelos.png" if pt else "Figure_7_model_comparison.png"
    fig.savefig(os.path.join(pasta, nome), dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ tabelas
MOD = {"pt": {"M1_biofisico": "M1 Biofísico", "M2_mais_acessibilidade": "M2 + Acessibilidade", "M3_mais_provincia": "M3 + Província"},
       "en": {"M1_biofisico": "M1 Biophysical", "M2_mais_acessibilidade": "M2 + Accessibility", "M3_mais_provincia": "M3 + Province"}}
VARIANTE = {"pt": {"A_base": "A. Base (limiar 50%)", "B_limiar25": "B. Limiar 25%", "C_limiar75": "C. Limiar 75%",
                   "D_ausente_2011": "D. Ausência também em 2011", "E_so_2019": "E. Evento só com 2019",
                   "F_com_abastecimento": "F. Com distância a abastecimento"},
            "en": {"A_base": "A. Base (50% threshold)", "B_limiar25": "B. 25% threshold", "C_limiar75": "C. 75% threshold",
                   "D_ausente_2011": "D. Also absent in 2011", "E_so_2019": "E. Event defined with 2019 only",
                   "F_com_abastecimento": "F. With distance to water supply"}}
CLASSES = {"pt": ["1. Muito baixa (< 0,5%)", "2. Baixa (0,5–1%)", "3. Média (1–2%)", "4. Alta (2–4%)", "5. Muito alta (≥ 4%)"],
           "en": ["1. Very low (< 0.5%)", "2. Low (0.5–1%)", "3. Medium (1–2%)", "4. High (2–4%)", "5. Very high (≥ 4%)"]}


def tabelas(lang, pasta):
    pt = lang == "pt"
    caminho = os.path.join(pasta, "Tabelas_artigo.xlsx" if pt else "Tables_article.xlsx")
    folhas = {}
    # Tabela 2
    if existe(ENTRADA, "comparacao_modelos.csv"):
        c = ler(ENTRADA, "comparacao_modelos.csv")
        cab = (["Modelo", "Parâmetros", "AIC", "Pseudo-R² (McFadden)", "AUC (ajuste)", "AUC (blocos, média ± dp)", "Brier"] if pt else
               ["Model", "Parameters", "AIC", "McFadden pseudo-R²", "AUC (fit)", "AUC (blocks, mean ± SD)", "Brier"])
        linhas = []
        for _, r in c.iterrows():
            linhas.append([MOD[lang].get(r.modelo, r.modelo), int(r.parametros), f"{r.AIC:,.0f}".replace(",", " " if pt else ","),
                           num(r.pseudoR2_McFadden, lang, 3), num(r.AUC_treino, lang, 3),
                           f"{num(r.AUC_blocos_media, lang, 3)} ± {num(r.AUC_blocos_dp, lang, 3)}", num(r.Brier, lang, 5)])
        folhas["Tabela 2" if pt else "Table 2"] = pd.DataFrame(linhas, columns=cab)
    # Tabela 3
    if existe(ENTRADA, "coeficientes_M3_mais_provincia.csv"):
        t = ler(ENTRADA, "coeficientes_M3_mais_provincia.csv")
        t = t[t.variavel != "(intercepto)"].copy()
        t["g"] = [ordem_grupo(v) for v in t.variavel]
        t = t.sort_values("g", kind="stable")
        cab = ["Grupo", "Variável", "OR (IC 95%)", "p"] if pt else ["Group", "Variable", "OR (95% CI)", "p"]
        linhas = [[GRUPO_NOME[lang][r.g], legivel(r.variavel, lang), f"{num(r.OR, lang)} ({num(r.IC95_inf, lang)}–{num(r.IC95_sup, lang)})",
                   p_txt(r.p_robusto, lang)] for r in t.itertuples()]
        folhas["Tabela 3" if pt else "Table 3"] = pd.DataFrame(linhas, columns=cab)
    # Tabela 4
    if existe(SENS, "sensibilidade_resumo.csv"):
        s = ler(SENS, "sensibilidade_resumo.csv")
        cab = (["Variante", "Pixels", "Conversões", "Taxa (%)", "AUC (blocos)"] if pt else
               ["Variant", "Pixels", "Conversions", "Rate (%)", "AUC (blocks)"])
        milhar = " " if pt else ","
        linhas = [[VARIANTE[lang].get(r.variante, r.variante), f"{int(r.pixels):,}".replace(",", milhar),
                   f"{int(r.conversoes):,}".replace(",", milhar), num(float(tx), lang, 2), num(r.AUC_blocos_media, lang, 3)]
                  for r, tx in zip(s.itertuples(index=False), s["taxa_%"])]
        folhas["Tabela 4" if pt else "Table 4"] = pd.DataFrame(linhas, columns=cab)
    # Tabela 5 e 6
    if existe(MAPA, "resumo_mapa_classes.csv"):
        m = ler(MAPA, "resumo_mapa_classes.csv")
        cab = (["Classe de risco", "Área (M ha)", "Área (%)", "Prob. prevista (%)", "Conversão observada (%)", "Pixels convertidos"] if pt else
               ["Risk class", "Area (M ha)", "Area (%)", "Predicted prob. (%)", "Observed conversion (%)", "Converted pixels"])
        linhas = []
        for i, r in enumerate(m.itertuples(index=False)):
            linhas.append([CLASSES[lang][i], num(r[1] / 1e6, lang, 2), num(r[2], lang, 1), num(r[3], lang, 2), num(r[4], lang, 2),
                           f"{int(round(r[5])):,}".replace(",", " " if pt else ",")])
        folhas["Tabela 5" if pt else "Table 5"] = pd.DataFrame(linhas, columns=cab)
    if existe(MAPA, "resumo_mapa_provincias.csv"):
        m = ler(MAPA, "resumo_mapa_provincias.csv")
        cab = (["Província", "Área em risco (M ha)", "Prob. prevista (%)", "Conversão observada (%)"] if pt else
               ["Province", "At-risk area (M ha)", "Predicted prob. (%)", "Observed conversion (%)"])
        linhas = [[(GRUPOS.get(norm(r[0]), (str(r[0]),) * 2))[0 if pt else 1], num(r[1] / 1e6, lang, 2), num(r[2], lang, 2), num(r[3], lang, 2)]
                  for r in m.itertuples(index=False)]
        folhas["Tabela S1" if pt else "Table S1"] = pd.DataFrame(linhas, columns=cab)
    # Tabela 7 (algoritmos)
    if existe(ML, "ml_resumo.csv"):
        m = ler(ML, "ml_resumo.csv")
        cab = (["Cenário", "Modelo", "AUC (média ± dp)", "Brier", "Eventos no top 10% (%)", "Eventos no top 20% (%)", "Pixels de teste", "Eventos de teste"] if pt else
               ["Scenario", "Model", "AUC (mean ± SD)", "Brier", "Events in top 10% (%)", "Events in top 20% (%)", "Test pixels", "Test events"])
        nomes_c = {"espacial": ("Espacial (blocos de 50 km)", "Spatial (50 km blocks)"),
                   "temporal_espacial": ("Temporal + espacial", "Temporal + spatial"), "temporal": ("Temporal", "Temporal")}
        linhas = []
        for r in m.itertuples(index=False):
            dp = f" ± {num(r.AUC_dp, lang, 3)}" if pd.notna(r.AUC_dp) else ""
            linhas.append([nomes_c.get(r.cenario, (r.cenario,) * 2)[0 if pt else 1], MODELO_ML[lang].get(r.modelo, r.modelo),
                           f"{num(r.AUC_media, lang, 3)}{dp}", num(r.Brier, lang, 5), num(100 * r.captura_top10, lang, 1),
                           num(100 * r.captura_top20, lang, 1), f"{int(r.n_teste):,}".replace(",", " " if pt else ","),
                           f"{int(r.eventos_teste):,}".replace(",", " " if pt else ",")])
        folhas["Tabela 6" if pt else "Table 6"] = pd.DataFrame(linhas, columns=cab)
    if not folhas:
        return
    with pd.ExcelWriter(caminho, engine="openpyxl") as w:
        for nome, df in folhas.items():
            df.to_excel(w, sheet_name=nome, index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(52, max(12, max(len(str(c.value or "")) for c in col) + 2))
    # também em CSV, para quem preferir
    for nome, df in folhas.items():
        df.to_csv(os.path.join(pasta, nome.replace(" ", "_") + ".csv"), index=False, encoding="utf-8-sig", sep=";")


# ------------------------------------------------------------------ legendas
LEG_PT = """LEGENDAS DAS FIGURAS E TABELAS (português)

Figura 1. Mapa de localização e divisão provincial de Moçambique, com os principais portos e vias de comunicação.
Figura 2. Conversão agrícola observada entre 2003–2007 e 2015–2019, expressa como proporção de pixels convertidos em células de 5 km, a partir de pixels de 100 m da população em risco (GLAD; Potapov et al., 2022).
Figura 3. Painel de preditores utilizados nos modelos: (a) declividade (graus), (b) altitude (m), (c) distância a estradas (km) e (d) precipitação (mm). [ajustar à seleção final]
Figura 4. Odds ratios do modelo completo (M3) com intervalos de confiança de 95% e erros-padrão robustos agrupados em blocos espaciais de 50 km. As variáveis contínuas estão padronizadas (OR por 1 desvio-padrão) e as categorias são comparadas com a de referência (temperatura T6; Luvissolos e Lixissolos; gnaisses e granitoides; província de Niassa). Azul: p < 0,05; cinzento: não significativo. Escala logarítmica.
Figura 5. Efeito de cada variável contínua nas odds de conversão agrícola, relativamente ao valor médio da amostra, mantendo as restantes variáveis constantes (modelo M3). A linha tracejada indica ausência de efeito (OR = 1) e a linha pontilhada a média da amostra.
Figura 6. Mapa de probabilidade de conversão agrícola em Moçambique (modelo M3, resolução de 100 m), classificado em cinco classes de risco: muito baixa (< 0,5%), baixa (0,5–1%), média (1–2%), alta (2–4%) e muito alta (≥ 4%).
Figura 7. Comparação do desempenho (AUC) entre a regressão logística (M3), a Random Forest e o gradient boosting, em validação espacial por blocos de 50 km, em validação temporal (treino com conversões até 2011; teste em conversões de 2015–2019) e na combinação das duas. As barras de erro indicam o desvio-padrão entre as dobras; o eixo começa em 0,5 (desempenho ao acaso).
Figura S1. Calibração do modelo M3 por decis de probabilidade prevista, com previsões fora dos blocos usados no ajuste. A linha tracejada representa a calibração perfeita. Escalas logarítmicas.

Tabela 1. Variáveis preditoras, fontes e tratamento nos modelos logísticos.
Tabela 2. Desempenho e ajuste dos modelos logísticos encaixados (n = 743 970 pixels; 11 357 conversões; 392 blocos de 50 km). AUC em blocos: média e desvio-padrão de cinco dobras espaciais.
Tabela 3. Odds ratios do modelo M3 com intervalos de confiança de 95% e erros-padrão robustos agrupados em blocos de 50 km. As variáveis contínuas estão padronizadas.
Tabela 4. Análises de sensibilidade do modelo M3. Cada variante usa uma amostra nova de 1% da população em risco, pelo que a variante A difere ligeiramente do modelo principal.
Tabela 5. Distribuição das classes de probabilidade de conversão agrícola (modelo M3) na população em risco (74,35 milhões de ha).
Tabela S1. Probabilidade média prevista e conversão observada por província. Nota: o ajuste usa os mesmos pixels, pelo que esta tabela não constitui validação independente.
Tabela 6. Desempenho dos algoritmos em validação espacial e temporal: AUC, índice de Brier e percentagem de conversões observadas nos 10% e 20% de pixels com maior probabilidade prevista.

TEXTOS PARA OS MAPAS FEITOS NO QGIS (títulos e legendas, em português)
Figura 1: título "Moçambique: divisão provincial"; legenda "Limite provincial", "Capital provincial", "Porto".
Figura 2: título "Conversão agrícola observada (2003–2007 → 2015–2019)"; legenda "Proporção de pixels convertidos (%)": 0–0,5; 0,5–1; 1–2; 2–5; 5–10; > 10 [conforme as suas classes].
Figura 3: um título por painel: "Declividade (graus)", "Altitude (m)", "Distância a estradas (km)", "Precipitação (mm)".
Figura 6: título "Probabilidade de conversão agrícola (modelo M3)"; legenda "Classe de risco": Muito baixa (< 0,5%), Baixa (0,5–1%), Média (1–2%), Alta (2–4%), Muito alta (≥ 4%); "Áreas sem risco (já agrícolas em 2003 ou 2007)".
"""

LEG_EN = """FIGURE AND TABLE CAPTIONS (English)

Figure 1. Location map and provincial division of Mozambique, with the main ports and transport routes.
Figure 2. Observed cropland conversion between 2003–2007 and 2015–2019, expressed as the proportion of converted pixels in 5 km cells, from the 100 m at-risk pixels (GLAD; Potapov et al., 2022).
Figure 3. Panel of predictors used in the models: (a) slope (degrees), (b) elevation (m), (c) distance to roads (km) and (d) precipitation (mm). [adjust to the final selection]
Figure 4. Odds ratios of the full model (M3) with 95% confidence intervals and cluster-robust standard errors grouped by 50 km spatial blocks. Continuous variables are standardised (OR per 1 standard deviation); categories are compared with the reference category (temperature T6; Luvisols and Lixisols; gneisses and granitoids; Niassa province). Blue: p < 0.05; grey: not significant. Logarithmic scale.
Figure 5. Effect of each continuous variable on the odds of cropland conversion, relative to the sample mean, holding all other variables constant (model M3). The dashed line indicates no effect (OR = 1) and the dotted line the sample mean.
Figure 6. Cropland conversion probability map for Mozambique (model M3, 100 m resolution), classified into five risk classes: very low (< 0.5%), low (0.5–1%), medium (1–2%), high (2–4%) and very high (≥ 4%).
Figure 7. Performance (AUC) of logistic regression (M3), Random Forest and gradient boosting under spatial 50 km block validation, temporal validation (training on conversions up to 2011; testing on 2015–2019 conversions) and both combined. Error bars show the standard deviation across folds; the axis starts at 0.5 (chance level).
Figure S1. Calibration of model M3 by deciles of predicted probability, using predictions for blocks not used in the fit. The dashed line is perfect calibration. Logarithmic scales.

Table 1. Predictor variables, sources and treatment in the logistic models.
Table 2. Performance and fit of the nested logistic models (n = 743,970 pixels; 11,357 conversions; 392 blocks of 50 km). Block AUC: mean and standard deviation across five spatial folds.
Table 3. Odds ratios of model M3 with 95% confidence intervals and cluster-robust standard errors by 50 km blocks. Continuous variables are standardised.
Table 4. Sensitivity analyses of model M3. Each variant uses a new 1% sample of the at-risk population, so variant A differs slightly from the main model.
Table 5. Distribution of the cropland conversion probability classes (model M3) over the at-risk population (74.35 million ha).
Table S1. Mean predicted probability and observed conversion by province. Note: the fit uses the same pixels, so this table is not an independent validation.
Table 6. Algorithm performance under spatial and temporal validation: AUC, Brier score and the share of observed conversions falling in the top 10% and top 20% of pixels by predicted probability.

TEXT FOR THE QGIS MAPS (titles and legends, in English)
Figure 1: title "Mozambique: provincial division"; legend "Provincial boundary", "Provincial capital", "Port".
Figure 2: title "Observed cropland conversion (2003–2007 → 2015–2019)"; legend "Proportion of converted pixels (%)": 0–0.5; 0.5–1; 1–2; 2–5; 5–10; > 10 [according to your classes].
Figure 3: one title per panel: "Slope (degrees)", "Elevation (m)", "Distance to roads (km)", "Precipitation (mm)".
Figure 6: title "Cropland conversion probability (model M3)"; legend "Risk class": Very low (< 0.5%), Low (0.5–1%), Medium (1–2%), High (2–4%), Very high (≥ 4%); "Areas not at risk (already cropland in 2003 or 2007)".
"""

LEIAME = {"pt": """CONTEÚDO DESTA PASTA (português)
figuras\\   Figuras do artigo a 300 dpi (4 floresta, 5 curvas de efeito, 7 comparação de modelos, S1 calibração). As figuras 1, 2, 3 e 6 são mapas do QGIS.
tabelas\\   Tabelas 2 a 6 e S1 em Excel (Tabelas_artigo.xlsx, uma folha por tabela) e em CSV.
legendas_PT.txt   Legendas de todas as figuras e tabelas e textos sugeridos para os mapas do QGIS.
Código (comum às duas línguas, na pasta python_artigo_2): modelo_logistico.py, figuras_tabelas.py, sensibilidade.py,
mapa_probabilidade.py, comparacao_ml_temporal.py e figuras_bilingues.py. Para voltar a gerar estas pastas: py figuras_bilingues.py
""", "en": """CONTENTS OF THIS FOLDER (English)
figures\\   Article figures at 300 dpi (4 forest plot, 5 effect curves, 7 model comparison, S1 calibration). Figures 1, 2, 3 and 6 are QGIS maps.
tables\\    Tables 2 to 6 and S1 in Excel (Tables_article.xlsx, one sheet per table) and as CSV.
captions_EN.txt   Captions for all figures and tables and suggested texts for the QGIS maps.
Code (shared by both languages, in the python_artigo_2 folder): modelo_logistico.py, figuras_tabelas.py, sensibilidade.py,
mapa_probabilidade.py, comparacao_ml_temporal.py and figuras_bilingues.py. To regenerate these folders: py figuras_bilingues.py
"""}


def principal():
    if not existe(ENTRADA, "coeficientes_M3_mais_provincia.csv"):
        raise SystemExit("Não encontro 'resultados_modelo'. Corra este script na pasta python_artigo_2.")
    for lang in LANGS:
        raiz, pf, pt_ = PASTAS[lang]
        for sub in (pf, pt_):
            os.makedirs(os.path.join(raiz, sub), exist_ok=True)
        fig_floresta(lang, os.path.join(raiz, pf))
        fig_curvas(lang, os.path.join(raiz, pf))
        fig_calibracao(lang, os.path.join(raiz, pf))
        fig_ml(lang, os.path.join(raiz, pf))
        tabelas(lang, os.path.join(raiz, pt_))
        with open(os.path.join(raiz, "legendas_PT.txt" if lang == "pt" else "captions_EN.txt"), "w", encoding="utf-8-sig") as f:
            f.write(LEG_PT if lang == "pt" else LEG_EN)
        with open(os.path.join(raiz, "LEIAME_PT.txt" if lang == "pt" else "README_EN.txt"), "w", encoding="utf-8-sig") as f:
            f.write(LEIAME[lang])
        print("Pasta pronta:", os.path.abspath(raiz))
    if AVISOS:
        print("Aviso: grupos sem tradução (ficaram com o nome original):", sorted(AVISOS))
    if not existe(ML, "ml_resumo.csv"):
        print("Nota: 'resultados_ml' ainda não existe; a Figura 7 e a Tabela 6 serão geradas depois de correr comparacao_ml_temporal.py.")


if __name__ == "__main__":
    principal()
