"""ann_lib.py - Biblioteca do Trabalho 3 de RNA (2026/27).

Contem todas as funcoes do estudo: dados, rede, algoritmos de treino,
metricas, experiencias e graficos. So imports, constantes e funcoes.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn import metrics as skm      # usado so para comparar

SEED = 42           # semente fixa pedida no enunciado
FIG_DIR = "figures" # onde se guardam as figuras

# =====================================================================
#  1. DADOS - BANK MARKETING (Joao)
# =====================================================================

BANK_NUM = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
BANK_CAT = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome"]


def load_bank(path):
    """Le o bank.csv (separador ';') e separa entradas e alvo.

    Devolve um dicionario com:
      X        DataFrame (n x 16) com as entradas originais (inclui duration)
      y        vetor numpy (n,) com 1 = subscreveu ('yes'), 0 = nao ('no')
      num_cols lista das 7 variaveis numericas
      cat_cols lista das 9 variaveis categoricas
    """
    df = pd.read_csv(path, sep=";")
    esperadas = BANK_NUM + BANK_CAT + ["y"]
    em_falta = set(esperadas) - set(df.columns)
    if em_falta:
        raise ValueError(f"Colunas em falta no ficheiro: {sorted(em_falta)}")
    X = df[BANK_NUM + BANK_CAT].copy()
    y = (df["y"] == "yes").astype(int).to_numpy()
    return {"X": X, "y": y, "num_cols": list(BANK_NUM), "cat_cols": list(BANK_CAT)}


def describe_banco(B):
    """Inspecao inicial do Bank. Imprime e devolve um resumo."""
    X, y = B["X"], B["y"]
    n = len(X)
    print(f"Observacoes: {n} | entradas: {X.shape[1]}")

    nan_total = int(X.isna().sum().sum())
    dup_total = int(X.assign(y=y).duplicated().sum())
    print(f"Valores NaN: {nan_total} | linhas duplicadas: {dup_total}")

    print("\nNumericas (min, max, media):")
    for c in B["num_cols"]:
        print(f"  {c:9s} {X[c].min():>8} {X[c].max():>8} {X[c].mean():>10.1f}")

    unknown = {c: int((X[c] == "unknown").sum()) for c in B["cat_cols"]}
    print("\nCategoricas (n.o de categorias | 'unknown'):") # numero de unknowns
    for c in B["cat_cols"]:
        u = unknown[c]
        print(f"  {c:9s} {X[c].nunique():3d} | {u:5d} ({100*u/n:.1f}%)")

    nunca = X["pdays"] == -1
    print(f"\npdays = -1 (nunca contactado): {nunca.sum()} ({100*nunca.mean():.1f}%)")
    print(f"previous = 0: {(X['previous'] == 0).sum()}")
    mesmos = (nunca == (X["poutcome"] == "unknown")).all()
    print(f"poutcome 'unknown' sao os mesmos clientes: {mesmos}")
    print(f"day dentro de 1..31: {X['day'].between(1, 31).all()}")

    return {"n": n, "nan": nan_total, "duplicates": dup_total, "unknown": unknown, "pdays_neg": int(nunca.sum())}

def plot_target_bank(B, guardar=True):
    """Grafico de barras do alvo do Bank, com contagens e %."""
    y = B["y"]
    contagens = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    fig, ax = plt.subplots(figsize=(5, 4))
    barras = ax.bar(["no", "yes"], contagens, color=["0.6", "C3"])
    for b, c in zip(barras, contagens):
        ax.text(b.get_x() + b.get_width() / 2, c,
                f"{c} ({100*c/len(y):.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Numero de clientes")
    ax.set_title("Bank: subscreveu o deposito?")
    fig.tight_layout()
    if guardar:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, "bank_alvo.png"), dpi=150)
    plt.show()

def plot_hist_bank(B, guardar=True):
    """Histogramas das numericas do Bank, por classe."""
    X, y = B["X"], B["y"]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6))
    axs = axs.ravel()
    for ax, c in zip(axs, B["num_cols"]):
        v = X[c].to_numpy()
        bins = np.linspace(v.min(), v.max(), 31)
        ax.hist(v[y == 0], bins=bins, density=True, alpha=0.5, color="0.5", label="no")
        ax.hist(v[y == 1], bins=bins, density=True, alpha=0.5, color="C3", label="yes")
        ax.set_title(c)
    axs[0].legend()
    axs[-1].axis("off")
    fig.tight_layout()
    if guardar:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, "bank_hist.png"), dpi=150)
    plt.show()

def plot_cat_bank(B, guardar=True):
    """Taxa de subscricao (%) por categoria, para cada categorica."""
    X, y = B["X"], B["y"]
    fig, axs = plt.subplots(3, 3, figsize=(15, 11))
    for ax, c in zip(axs.ravel(), B["cat_cols"]):
        taxa = pd.Series(y).groupby(X[c].to_numpy()).mean().sort_values()
        ax.barh(taxa.index.astype(str), 100 * taxa.to_numpy(), color="C3")
        ax.axvline(100 * y.mean(), color="k", ls="--", lw=1)
        ax.set_title(c)
        ax.set_xlabel("% subscreveu")
    fig.tight_layout()
    if guardar:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, "bank_categoricas.png"), dpi=150)
    plt.show()

def plot_corr_bank(B, guardar=True):
    """Matriz de correlacao de Pearson: numericas + alvo."""
    X, y = B["X"], B["y"]
    nomes = B["num_cols"] + ["y"]
    M = np.column_stack([X[B["num_cols"]].to_numpy(dtype=float), y])
    R = np.corrcoef(M, rowvar=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(nomes)), nomes, rotation=45, ha="right")
    ax.set_yticks(range(len(nomes)), nomes)
    for i in range(len(nomes)):
        for j in range(len(nomes)):
            cor = "w" if abs(R[i, j]) > 0.6 else "k"
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color=cor)
    fig.colorbar(im, ax=ax, label="correlacao de Pearson")
    ax.set_title("Bank: correlacoes (numericas e alvo)")
    fig.tight_layout()
    if guardar:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, "bank_corr.png"), dpi=150)
    plt.show()
    return R

def outliers_bank(B):
    """Conta outliers de cada numerica com a regra do IQR."""
    X = B["X"]
    n = len(X)
    print(f"{'variavel':9s} {'Q1':>7} {'Q3':>7} {'lim_inf':>9} {'lim_sup':>9}  outliers")
    res = {}
    for c in B["num_cols"]:
        v = X[c].to_numpy(dtype=float)
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        k = int(np.sum((v < lo) | (v > hi)))
        res[c] = k
        print(f"{c:9s} {q1:7.0f} {q3:7.0f} {lo:9.1f} {hi:9.1f} {k:5d} ({100*k/n:.1f}%)")
    return res

def clean_bank(B):
    """Tira duration e trata pdays = -1. Devolve um DataFrame novo."""
    X = B["X"].drop(columns=["duration"])
    X["contactado"] = (X["pdays"] != -1).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != -1, 0)
    return X
# =====================================================================
#  2. DADOS - CARDIOTOCOGRAPHY (Pedro)
# =====================================================================

# As 21 entradas permitidas, pela ordem do enunciado: nome -> (unidade, descricao)
CTG_INFO = {
    "LB":       ("bpm",   "linha de base da FHR (SisPorto)"),
    "AC":       ("1/s",   "aceleracoes por segundo"),
    "FM":       ("1/s",   "movimentos fetais por segundo"),
    "UC":       ("1/s",   "contracoes uterinas por segundo"),
    "DL":       ("1/s",   "desaceleracoes ligeiras por segundo"),
    "DS":       ("1/s",   "desaceleracoes severas por segundo"),
    "DP":       ("1/s",   "desaceleracoes prolongadas por segundo"),
    "ASTV":     ("%",     "tempo com variabilidade de curto prazo anormal"),
    "MSTV":     ("bpm",   "media da variabilidade de curto prazo"),
    "ALTV":     ("%",     "tempo com variabilidade de longo prazo anormal"),
    "MLTV":     ("bpm",   "media da variabilidade de longo prazo"),
    "Width":    ("bpm",   "largura do histograma da FHR (Max - Min)"),
    "Min":      ("bpm",   "minimo do histograma"),
    "Max":      ("bpm",   "maximo do histograma"),
    "Nmax":     ("n.o",   "numero de picos do histograma"),
    "Nzeros":   ("n.o",   "numero de zeros do histograma"),
    "Mode":     ("bpm",   "moda do histograma"),
    "Mean":     ("bpm",   "media do histograma"),
    "Median":   ("bpm",   "mediana do histograma"),
    "Variance": ("bpm^2", "variancia do histograma"),
    "Tendency": ("-",     "assimetria do histograma: -1 esq., 0 simetrico, 1 dir."),
}
CTG_VARS = list(CTG_INFO)
CTG_CLASSES = ["normal", "suspeito", "patologico"]    # NSP = 1, 2, 3
CTG_EVENTOS = ["AC", "FM", "UC", "DL", "DS", "DP"]    # contagens e taxas na folha
CTG_CORES = ["#2a78d6", "#eda100", "#d03b3b"]         # uma cor fixa por classe
CTG_MARCAS = ["o", "^", "s"]                          # e um simbolo por classe
# entradas >= 0 e assimetricas a direita (assimetria > 1): levam raiz quadrada
CTG_RAIZ = ["AC", "FM", "DL", "DS", "DP", "MSTV", "ALTV", "MLTV", "Nzeros", "Variance"]


def load_ctg(path):
    """Le o CTG.xls (precisa do pacote xlrd) e separa entradas e alvo.

    Na folha 'Data' as variaveis de CTG_EVENTOS aparecem duas vezes: primeiro
    em contagens ('AC') e depois em taxas por segundo, a que o pandas chama
    'AC.1'. Usamos as taxas, porque os exames tem duracoes diferentes.
    O nome da gravacao (FileName) so existe na folha 'Raw Data'.

    Devolve um dicionario com:
      X         DataFrame (n x 21) com as entradas (sem identificadores nem CLASS)
      y         vetor numpy (n,) com 0 = normal, 1 = suspeito, 2 = patologico
      gravacao  vetor numpy (n,) com o FileName de cada linha (nao e entrada)
      inicio    vetor numpy (n,) com o instante inicial do segmento (nao e entrada)
      fim       vetor numpy (n,) com o instante final do segmento (nao e entrada)
      n_vazias  numero de linhas sem alvo retiradas da folha 'Data'
    """
    # 'Data': a 1.a linha so tem numeros; os nomes das colunas estao na 2.a
    dados = pd.read_excel(path, sheet_name="Data", header=1)
    bruto = pd.read_excel(path, sheet_name="Raw Data", header=0)
    n_lidas = len(dados)
    # as linhas sem NSP sao vazias ou resumos no fim da folha
    dados = dados[dados["NSP"].notna()].reset_index(drop=True)
    bruto = bruto[bruto["NSP"].notna()].reset_index(drop=True)
    if len(dados) != len(bruto) or not (dados[["b", "e", "NSP"]]
                                        == bruto[["b", "e", "NSP"]]).all().all():
        raise ValueError("As folhas 'Data' e 'Raw Data' nao estao alinhadas")

    colunas = [c + ".1" if c in CTG_EVENTOS else c for c in CTG_VARS]
    X = dados[colunas].astype(float)
    X.columns = CTG_VARS
    y = dados["NSP"].astype(int).to_numpy() - 1
    return {"X": X, "y": y, "gravacao": bruto["FileName"].to_numpy(),
            "inicio": dados["b"].to_numpy(), "fim": dados["e"].to_numpy(),
            "n_vazias": n_lidas - len(dados)}


def describe_ctg(C):
    """Inspecao inicial do CTG. Imprime e devolve um resumo."""
    X, y = C["X"], C["y"]
    n = len(X)
    nan_total = int(X.isna().sum().sum())
    print(f"Observacoes: {n} | entradas: {X.shape[1]}")
    print(f"Linhas sem alvo retiradas: {C['n_vazias']} | valores NaN: {nan_total}")

    print("\nClasses (NSP):")
    contagens = np.bincount(y, minlength=len(CTG_CLASSES))
    for k, nome in enumerate(CTG_CLASSES):
        print(f"  {k + 1} {nome:10s} {contagens[k]:5d} ({100*contagens[k]/n:.1f}%)")

    print(f"\n{'variavel':9s} {'unidade':7s} {'min':>8} {'mediana':>8} {'max':>8}  descricao")
    for c, (unidade, texto) in CTG_INFO.items():
        v = X[c]
        print(f"{c:9s} {unidade:7s} {v.min():8.4g} {v.median():8.4g} {v.max():8.4g}  {texto}")

    # coerencia com a descricao da UCI
    perc_ok = bool(X[["ASTV", "ALTV"]].stack().between(0, 100).all())
    width_ok = bool((X["Width"] == X["Max"] - X["Min"]).all())
    tend_ok = bool(X["Tendency"].isin([-1, 0, 1]).all())
    print(f"\nASTV e ALTV em 0..100: {perc_ok} | Width = Max - Min: {width_ok}"
          f" | Tendency em -1, 0, 1: {tend_ok}")

    # duplicados: mesmas 21 entradas, com o mesmo alvo ou com alvos diferentes
    dup_total = int(X.assign(y=y).duplicated().sum())
    n_alvos = pd.Series(y).groupby([X[c] for c in CTG_VARS]).nunique()
    conflitos = int((n_alvos > 1).sum())
    print(f"Linhas duplicadas (entradas e alvo): {dup_total}"
          f" | entradas iguais com alvos diferentes: {conflitos}")

    return {"n": n, "nan": nan_total, "classes": contagens,
            "duplicates": dup_total, "conflicts": conflitos}


def recordings_ctg(C):
    """Verifica se ha varias linhas da mesma gravacao (risco de fuga de informacao)."""
    t = pd.DataFrame({"g": C["gravacao"], "ini": C["inicio"],
                      "fim": C["fim"], "y": C["y"]}).sort_values(["g", "ini"])
    n = len(t)
    linhas = t.groupby("g").size()
    varias = linhas[linhas > 1]
    # um segmento sobrepoe-se se comecar antes do fim de um anterior da mesma gravacao
    fim_anterior = t.groupby("g")["fim"].transform(lambda f: f.cummax().shift())
    sobrepostos = int((t["ini"] < fim_anterior).sum())
    mistas = int((t.groupby("g")["y"].nunique() > 1).sum())
    print(f"Gravacoes diferentes: {len(linhas)} | linhas por gravacao:"
          f" mediana {linhas.median():.0f}, maximo {linhas.max()}")
    print(f"Gravacoes com varias linhas: {len(varias)}"
          f" ({varias.sum()} linhas, {100*varias.sum()/n:.1f}%)")
    print(f"Segmentos sobrepostos a um anterior da mesma gravacao:"
          f" {sobrepostos} ({100*sobrepostos/n:.1f}%)")
    print(f"Gravacoes com mais de uma classe: {mistas}")
    return {"recordings": len(linhas), "repeated": len(varias),
            "rows_repeated": int(varias.sum()), "overlaps": sobrepostos, "mixed": mistas}



def save_fig(fig, nome):
    """Guarda a figura em FIG_DIR/nome (cria a pasta se for preciso)."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, nome), dpi=150)


def plot_target_ctg(C, guardar=True):
    """Grafico de barras do alvo do CTG, com contagens e %."""
    contagens = np.bincount(C["y"], minlength=len(CTG_CLASSES))
    fig, ax = plt.subplots(figsize=(5, 4))
    barras = ax.bar(CTG_CLASSES, contagens, width=0.6, color=CTG_CORES)
    for b, c in zip(barras, contagens):
        ax.text(b.get_x() + b.get_width() / 2, c,
                f"{c} ({100*c/contagens.sum():.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Numero de observacoes")
    ax.set_ylim(0, 1.1 * contagens.max())
    ax.set_title("CTG: estado fetal (NSP)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if guardar:
        save_fig(fig, "ctg_alvo.png")
    plt.show()


def plot_hist_ctg(C, guardar=True):
    """Histograma de cada entrada do CTG.

    Quando uma so barra tem 75% ou mais dos valores, as contagens usam escala
    logaritmica, senao as outras barras nao se viam.
    """
    X = C["X"]
    fig, axs = plt.subplots(5, 5, figsize=(15, 13))
    axs = axs.ravel()
    for ax, c in zip(axs, CTG_VARS):
        v = X[c].to_numpy()
        if c in ("Nmax", "Nzeros", "Tendency"):          # inteiros: 1 barra por valor
            bins = np.arange(v.min() - 0.5, v.max() + 1)
        else:
            bins = np.linspace(v.min(), v.max(), 31)
        log = np.histogram(v, bins=bins)[0].max() >= 0.75 * len(v)
        ax.hist(v, bins=bins, color="0.45", edgecolor="w", linewidth=0.5, log=log)
        ax.set_title(c + (" (contagens em log)" if log else ""), fontsize=10)
        ax.set_xlabel(CTG_INFO[c][0], fontsize=8)
        ax.locator_params(axis="x", nbins=5)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[len(CTG_VARS):]:
        ax.axis("off")
    fig.tight_layout()
    if guardar:
        save_fig(fig, "ctg_hist.png")
    plt.show()


def plot_box_ctg(C, guardar=True):
    """Box plots de cada entrada do CTG por classe (com o nosso draw_boxplot)."""
    X, y = C["X"], C["y"]
    fig, axs = plt.subplots(5, 5, figsize=(15, 14))
    axs = axs.ravel()
    for ax, c in zip(axs, CTG_VARS):
        v = X[c].to_numpy()
        draw_boxplot(ax, [v[y == k] for k in range(len(CTG_CLASSES))],
                     CTG_CLASSES, CTG_CORES)
        ax.set_title(f"{c} ({CTG_INFO[c][0]})", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axs[len(CTG_VARS):]:
        ax.axis("off")
    fig.tight_layout()
    if guardar:
        save_fig(fig, "ctg_box.png")
    plt.show()


def plot_corr_ctg(C, limite=0.6, guardar=True):
    """Matriz de correlacao de Pearson das 21 entradas do CTG.

    Imprime os pares com |r| >= limite, do mais forte para o mais fraco.
    O alvo fica de fora: as medianas por classe nao sao monotonas (LB, por
    exemplo, e maior nos suspeitos), e r so mede relacoes lineares.
    """
    R = np.corrcoef(C["X"].to_numpy(), rowvar=False)
    d = len(CTG_VARS)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(d), CTG_VARS, rotation=45, ha="right")
    ax.set_yticks(range(d), CTG_VARS)
    for i in range(d):
        for j in range(d):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="w" if abs(R[i, j]) > 0.6 else "k")
    fig.colorbar(im, ax=ax, label="correlacao de Pearson", shrink=0.8)
    ax.set_title("CTG: correlacoes entre as entradas")
    fig.tight_layout()
    if guardar:
        save_fig(fig, "ctg_corr.png")
    plt.show()

    pares = [(R[i, j], CTG_VARS[i], CTG_VARS[j])
             for i in range(d) for j in range(i + 1, d) if abs(R[i, j]) >= limite]
    print(f"Pares com |r| >= {limite}:")
    for r, a, b in sorted(pares, key=lambda t: -abs(t[0])):
        print(f"  {a:8s} - {b:8s} {r:6.2f}")
    return R


def plot_pairs_ctg(C, variaveis=("ASTV", "ALTV", "AC", "DP", "Mean"), guardar=True):
    """Graficos de dispersao entre pares de variaveis, coloridos por classe.

    Na diagonal fica a distribuicao de cada variavel por classe (densidade).
    As classes menores sao desenhadas por cima, para nao ficarem tapadas.
    """
    X, y = C["X"], C["y"]
    d = len(variaveis)
    fig, axs = plt.subplots(d, d, figsize=(13, 13), sharex="col")
    for i, vy in enumerate(variaveis):
        for j, vx in enumerate(variaveis):
            ax = axs[i, j]
            a, b = X[vx].to_numpy(), X[vy].to_numpy()
            for k, nome in enumerate(CTG_CLASSES):
                if i == j:
                    ax.hist(a[y == k], bins=np.linspace(a.min(), a.max(), 26),
                            density=True, histtype="step", lw=2, color=CTG_CORES[k])
                else:
                    ax.scatter(a[y == k], b[y == k], s=10, alpha=0.5, lw=0,
                               color=CTG_CORES[k], marker=CTG_MARCAS[k], label=nome)
            if i == j:
                ax.set_yticks([])
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == d - 1:
                ax.set_xlabel(f"{vx} ({CTG_INFO[vx][0]})")
            if j == 0:
                ax.set_ylabel(f"{vy} ({CTG_INFO[vy][0]})")
    marcas, nomes = axs[0, 1].get_legend_handles_labels()
    leg = fig.legend(marcas, nomes, loc="upper center", ncol=3, frameon=False,
                     markerscale=2.5)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    if guardar:
        save_fig(fig, "ctg_pares.png")
    plt.show()


def outliers_ctg(C):
    """Conta outliers de cada entrada (regra 1.5*IQR), no total e por classe."""
    X, y = C["X"], C["y"]
    print(f"{'variavel':9s} {'lim_inf':>9} {'lim_sup':>9} {'outliers':>15}"
          + "".join(f" {'% ' + nome:>13}" for nome in CTG_CLASSES))
    res = {}
    algum = np.zeros(len(y), dtype=bool)
    for c in CTG_VARS:
        v = X[c].to_numpy()
        q1, q3 = np.percentile(v, [25, 75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        fora = (v < lo) | (v > hi)
        algum |= fora
        res[c] = int(fora.sum())
        print(f"{c:9s} {lo:9.4g} {hi:9.4g} {res[c]:6d} ({100*fora.mean():5.1f}%)"
              + "".join(f" {100*fora[y == k].mean():13.1f}" for k in range(len(CTG_CLASSES))))
    print("\nLinhas com pelo menos um outlier: "
          f"{algum.sum()} ({100*algum.mean():.1f}%); por classe: "
          + ", ".join(f"{nome} {100*algum[y == k].mean():.1f}%"
                      for k, nome in enumerate(CTG_CLASSES)))
    return res


def clean_ctg(C):
    """Remove as linhas duplicadas (mesmas 21 entradas e mesmo alvo).

    Fica a primeira de cada grupo. As linhas com entradas iguais mas alvos
    diferentes sao mantidas. Devolve um dicionario novo, igual ao de load_ctg.
    """
    fica = ~C["X"].assign(y=C["y"]).duplicated().to_numpy()
    print(f"Linhas: {len(fica)} -> {fica.sum()} ({(~fica).sum()} duplicadas removidas)")
    return {"X": C["X"][fica].reset_index(drop=True), "y": C["y"][fica],
            "gravacao": C["gravacao"][fica], "inicio": C["inicio"][fica],
            "fim": C["fim"][fica], "n_vazias": C["n_vazias"]}


def transform_ctg(X):
    """Aplica a raiz quadrada as entradas de CTG_RAIZ. Devolve um DataFrame novo.

    Nao usa estatisticas dos dados, por isso pode ser feita antes da divisao.
    O log(1 + x) nao serve aqui: as taxas sao da ordem de 0.001 e, para x
    pequeno, log(1 + x) e quase igual a x.
    """
    Z = X.copy()
    Z[CTG_RAIZ] = np.sqrt(Z[CTG_RAIZ])
    return Z


def split_stratified(y, seed=SEED, f_tr=0.70, f_va=0.15):
    """Divisao aleatoria estratificada em treino, validacao e teste.

    y       vetor (n,) com as classes
    f_tr    fracao de treino; f_va fracao de validacao; o resto e teste
    Divide cada classe em separado, para manter as proporcoes nos tres
    subconjuntos. Devolve (itr, iva, ite), indices ordenados.
    """
    rng = np.random.default_rng(seed)
    partes = ([], [], [])
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        n_tr = round(f_tr * len(idx))
        n_va = round(f_va * len(idx))
        for parte, i in zip(partes, np.split(idx, [n_tr, n_tr + n_va])):
            parte.append(i)
    return tuple(np.sort(np.concatenate(parte)) for parte in partes)


def fit_scaler(X):
    """Media e desvio-padrao de cada coluna de X (n x d). Usar SO com o treino."""
    sigma = X.std(axis=0)
    return {"mu": X.mean(axis=0), "sigma": np.where(sigma == 0, 1.0, sigma)}


def apply_scaler(X, S):
    """Normaliza X (n x d) com as estatisticas do treino guardadas em S."""
    return (X - S["mu"]) / S["sigma"]


def one_hot(y, K):
    """Passa as classes y (n,), inteiros de 0 a K-1, para uma matriz (n x K) de 0 e 1."""
    return np.eye(K)[y]


def build_ctg(C, seed=SEED):
    """Prepara o CTG para a rede: transforma, divide 70/15/15 e normaliza.

    Recebe o dicionario de clean_ctg. Devolve um dicionario com, para cada
    subconjunto s em {tr, va, te}:
      X<s>  entradas normalizadas (n_s x 21), float64
      Y<s>  alvo em one-hot (n_s x 3);  y<s>  alvo em inteiros (n_s,)
      i<s>  indices das linhas em C
    e ainda: X (n x 21) transformada mas NAO normalizada (a validacao cruzada
    recalcula a normalizacao em cada fold), y (n,), scaler, d e K.
    """
    X = transform_ctg(C["X"]).to_numpy(dtype=float)
    y, K = C["y"], len(CTG_CLASSES)
    itr, iva, ite = split_stratified(y, seed)
    scaler = fit_scaler(X[itr])                 # estatisticas so do treino
    D = {"X": X, "y": y, "scaler": scaler, "d": X.shape[1], "K": K}
    for s, idx in (("tr", itr), ("va", iva), ("te", ite)):
        D["i" + s] = idx
        D["X" + s] = apply_scaler(X[idx], scaler)
        D["y" + s] = y[idx]
        D["Y" + s] = one_hot(y[idx], K)
    return D


def describe_skew_ctg(C, D):
    """Assimetria no treino, antes e depois da raiz quadrada, e maior |z| do treino."""
    antes = C["X"].iloc[D["itr"]]
    depois = transform_ctg(antes)
    z = lambda t: ((t - t.mean()) / t.std()).abs().max()
    T = pd.DataFrame({"assimetria antes": antes.skew(), "assimetria depois": depois.skew(),
                      "max |z| antes": z(antes), "max |z| depois": z(depois)})
    return T.loc[CTG_RAIZ].round(2)


def describe_split_ctg(D):
    """Tabela com as observacoes de cada classe em cada subconjunto.

    A ultima coluna diz quanto muda o recall de teste da classe (em pontos
    percentuais) quando se erra mais um caso.
    """
    nomes = {"tr": "treino", "va": "validacao", "te": "teste"}
    T = pd.DataFrame({nome: np.bincount(D["y" + s], minlength=D["K"])
                      for s, nome in nomes.items()}, index=CTG_CLASSES)
    for nome in nomes.values():
        T[nome + " %"] = (100 * T[nome] / T[nome].sum()).round(1)
    T["1 erro no teste (p.p.)"] = (100 / T["teste"]).round(1)
    return T


def leakage_ctg(C, D):
    """Mede a fuga de informacao da divisao aleatoria entre gravacoes.

    Para a validacao e o teste, conta as linhas cuja gravacao tambem esta no
    treino e as que se sobrepoem no tempo a um segmento de treino.
    """
    g, ini, fim = C["gravacao"], C["inicio"], C["fim"]
    itr = D["itr"]
    res = {}
    for s, nome in (("va", "validacao"), ("te", "teste")):
        i = D["i" + s][:, None]                 # (n_s, 1) contra (1, n_tr)
        mesma = g[i] == g[itr][None, :]
        sobre = mesma & (ini[i] < fim[itr]) & (ini[itr] < fim[i])
        res[nome] = {"n": len(i),
                     "gravacao no treino %": round(100 * mesma.any(axis=1).mean(), 1),
                     "sobreposta no tempo %": round(100 * sobre.any(axis=1).mean(), 1)}
    return pd.DataFrame(res).T

# =====================================================================
#  3. REDE: inicializacao, forward, perdas, backprop (Joao)
# =====================================================================

# =====================================================================
#  4. ALGORITMOS DE TREINO: GD, Adam, BFGS (Pedro)
# =====================================================================

# =====================================================================
#  5. METRICAS (Joao: binarias | Pedro: multiclasse)
# =====================================================================

def confusion_matrix(y, y_pred, K):
    """Matriz de confusao (K x K): linhas = classe real, colunas = classe prevista.

    y, y_pred  vetores (n,) com classes inteiras de 0 a K-1
    """
    # cada par (real, prevista) corresponde a um numero unico entre 0 e K*K-1
    return np.bincount(K * np.asarray(y) + np.asarray(y_pred),
                       minlength=K * K).reshape(K, K)


def safe_div(a, b):
    """Divisao a / b elemento a elemento, com resultado 0 onde b = 0."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.zeros(a.shape), where=b != 0)


def metrics_from_cm(cm):
    """Calcula as metricas de classificacao a partir da matriz de confusao.

    Para cada classe c: TP = cm[c, c], FP = previstos c que nao sao c,
    FN = casos de c previstos como outra classe.
      precision = TP / (TP + FP), recall = TP / (TP + FN),
      f1 = 2 TP / (2 TP + FP + FN)
    Uma classe nunca prevista tem precision 0 (igual a zero_division=0 no sklearn).

    Medias:
      macro     media simples das classes (todas contam o mesmo)
      micro     soma primeiro TP, FP e FN de todas as classes
      weighted  media das classes pesada pelo numero de casos de cada uma
      balanced_accuracy  media do recall das classes que existem em y

    Devolve um dicionario: precision, recall e f1 sao vetores (K,); as outras
    entradas sao numeros.
    """
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    reais, previstos = cm.sum(axis=1), cm.sum(axis=0)   # TP + FN, TP + FP
    n = cm.sum()
    M = {"accuracy": float(tp.sum() / n),
         "precision": safe_div(tp, previstos),
         "recall": safe_div(tp, reais),
         "f1": safe_div(2 * tp, previstos + reais)}
    M["balanced_accuracy"] = float(M["recall"][reais > 0].mean())
    for nome in ("precision", "recall", "f1"):
        M["macro_" + nome] = float(M[nome].mean())
        M["weighted_" + nome] = float(np.sum(M[nome] * reais) / n)
    # somando todas as classes, cada erro e um FP (da prevista) e um FN (da real)
    M["micro_precision"] = float(safe_div(tp.sum(), previstos.sum()))
    M["micro_recall"] = float(safe_div(tp.sum(), reais.sum()))
    M["micro_f1"] = float(safe_div(2 * tp.sum(), previstos.sum() + reais.sum()))
    return M


def metrics_table(M, classes):
    """Mostra as metricas de metrics_from_cm em duas tabelas: por classe e globais."""
    por_classe = pd.DataFrame({c: M[c] for c in ("precision", "recall", "f1")}, index=classes)
    medias = pd.DataFrame({c: [M[m + "_" + c] for m in ("macro", "micro", "weighted")]
                           for c in ("precision", "recall", "f1")},
                          index=["macro", "micro", "weighted"])
    print(f"accuracy = {M['accuracy']:.4f} | balanced accuracy = {M['balanced_accuracy']:.4f}\n")
    print(por_classe.round(4).to_string(), "\n")
    print(medias.round(4).to_string())


def compare_sklearn(y, y_pred, K):
    """Compara as nossas metricas com as do scikit-learn numa execucao.

    Imprime a diferenca absoluta maxima de cada metrica e devolve a maior de todas.
    """
    cm = confusion_matrix(y, y_pred, K)
    M = metrics_from_cm(cm)
    classes = list(range(K))
    dif = {"confusion_matrix": np.abs(cm - skm.confusion_matrix(y, y_pred, labels=classes)).max(),
           "accuracy": abs(M["accuracy"] - skm.accuracy_score(y, y_pred)),
           "balanced_accuracy": abs(M["balanced_accuracy"]
                                    - skm.balanced_accuracy_score(y, y_pred))}
    for media in (None, "macro", "micro", "weighted"):
        ref = skm.precision_recall_fscore_support(y, y_pred, labels=classes,
                                                  average=media, zero_division=0)
        for nome, r in zip(("precision", "recall", "f1"), ref):
            chave = nome if media is None else media + "_" + nome
            dif[chave] = np.max(np.abs(M[chave] - r))
    for nome, d in dif.items():
        print(f"  {nome:20s} {d:.1e}")
    maximo = float(max(dif.values()))
    print(f"Diferenca maxima: {maximo:.1e}")
    return maximo


def predict_majority(y_tr, n):
    """Classificador da classe maioritaria: preve n vezes a classe mais frequente do treino."""
    return np.full(n, np.bincount(y_tr).argmax())


# =====================================================================
#  6. EXPERIENCIAS: afinacao, validacao cruzada, 30 seeds (Pedro)
# =====================================================================

# =====================================================================
#  7. GRAFICOS
# =====================================================================

def draw_boxplot(ax, grupos, nomes, cores=None):
    """Desenha caixas de bigodes (regra 1.5*IQR) sem usar plt.boxplot.

    ax     eixo onde desenhar
    grupos lista de vetores, uma caixa por vetor
    nomes  lista com o nome de cada caixa (eixo x)
    cores  lista opcional com a cor de cada caixa
    """
    for i, v in enumerate(grupos):
        v = np.asarray(v, dtype=float)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        dentro = v[(v >= lo) & (v <= hi)]
        fora = v[(v < lo) | (v > hi)]
        cor = cores[i] if cores else "C0"
        x = i + 1
        ax.add_patch(plt.Rectangle((x - 0.3, q1), 0.6, q3 - q1,
                                   facecolor=cor, alpha=0.4, edgecolor="k"))
        ax.plot([x - 0.3, x + 0.3], [med, med], color="k", lw=2)
        ax.plot([x, x], [dentro.min(), q1], color="k")
        ax.plot([x, x], [q3, dentro.max()], color="k")
        ax.plot([x - 0.15, x + 0.15], [dentro.min()] * 2, color="k")
        ax.plot([x - 0.15, x + 0.15], [dentro.max()] * 2, color="k")
        ax.plot(np.full(len(fora), x), fora, "o", ms=3, mfc="none", mec="0.4")
    ax.set_xticks(range(1, len(grupos) + 1), nomes)
    ax.set_xlim(0.4, len(grupos) + 0.6)