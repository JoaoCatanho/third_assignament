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
from sklearn.linear_model import LogisticRegression  # so modelo de referencia

SEED = 42           # semente fixa pedida no enunciado
FIG_DIR = "figures" # onde se guardam as figuras

# =====================================================================
#  1. DADOS - BANK MARKETING (Joao)
# =====================================================================

BANK_NUM = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
BANK_CAT = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome"]

BANK_LOG = ["balance", "campaign", "pdays", "previous"]  # as variaveis assimetricas
BANK_BIN = ["default", "housing", "loan"] # yes/no
BANK_MULTI = ["job", "marital", "education", "contact", "month", "poutcome"]  # one-hot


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

def transform_bank(X):
    """Log com sinal, sign(x)*log(1+|x|), nas colunas de BANK_LOG.

    Nao usa estatisticas dos dados, por isso pode ser feita antes da divisao.
    """
    Z = X.copy()
    Z[BANK_LOG] = np.sign(Z[BANK_LOG]) * np.log1p(np.abs(Z[BANK_LOG]))
    return Z

def plot_transform_bank(Xc, Xt, guardar=True):
    """Histogramas antes/depois da transformacao log com sinal."""
    fig, axs = plt.subplots(2, len(BANK_LOG), figsize=(14, 6))
    for j, c in enumerate(BANK_LOG):
        for i, (T, nome) in enumerate([(Xc, "antes"), (Xt, "depois")]):
            ax = axs[i, j]
            ax.hist(T[c], bins=40, color="0.5" if i == 0 else "C3")
            ax.set_title(f"{c} ({nome}) | assimetria {T[c].skew():.2f}",
                         fontsize=10)
    axs[0, 0].set_ylabel("original")
    axs[1, 0].set_ylabel("sign(x)·log(1+|x|)")
    fig.tight_layout()
    if guardar:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(os.path.join(FIG_DIR, "bank_transformacao.png"), dpi=150)
    plt.show()

def encode_bank(X):
    """ yes/no -> 0/1 e one-hot das restantes categoricas.

    O 'unknown' fica como categoria propria. Devolve um DataFrame so com numeros.
    """
    Z = X.copy()
    for c in BANK_BIN:
        Z[c] = (Z[c] == "yes").astype(int)
    Z = pd.get_dummies(Z, columns=BANK_MULTI, dtype=int)
    return Z

def build_bank(B, seed=SEED):
    """Prepara o Bank para a rede: passo 3 completo, divisao 70/15/15 e normalizacao.

    Recebe o dicionario de load_bank. Devolve um dicionario igual ao de
    build_ctg, para s em {tr, va, te}:
      X<s>  entradas normalizadas (n_s x 48);  Y<s> alvo (n_s x 1) com 0/1
      y<s>  alvo (n_s,);  i<s> indices das linhas em B
    e ainda: X (n x 48) NAO normalizada, y, names, scaler, d e K = 1.
    """
    Xe = encode_bank(transform_bank(clean_bank(B)))
    X, y = Xe.to_numpy(dtype=float), B["y"]
    itr, iva, ite = split_stratified(y, seed)
    scaler = fit_scaler(X[itr])                 # estatisticas so do treino
    D = {"X": X, "y": y, "names": list(Xe.columns), "scaler": scaler,
         "d": X.shape[1], "K": 1}
    for s, idx in (("tr", itr), ("va", iva), ("te", ite)):
        D["i" + s] = idx
        D["X" + s] = apply_scaler(X[idx], scaler)
        D["y" + s] = y[idx]
        D["Y" + s] = y[idx][:, None].astype(float)
    return D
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

# pesos iniciais de Glorot
def init_params(sizes, seed):
    """Inicializacao de Glorot (uniforme). Biases a zero.

    sizes  lista [d, h1, ..., K]: entradas, camadas escondidas, saidas
    seed   semente do gerador (mesma seed = mesmos pesos iniciais)
    Devolve theta (vetor 1D com todos os W e b, camada a camada) e net
    (dicionario com sizes, tipo de saida e numero de parametros).
    """
    rng = np.random.default_rng(seed)
    partes = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        lim = np.sqrt(6.0 / (a + b))
        partes.append(rng.uniform(-lim, lim, size=(a, b)).ravel())
        partes.append(np.zeros(b))
    theta = np.concatenate(partes)
    net = {"sizes": list(sizes),
           "out": "sigmoid" if sizes[-1] == 1 else "softmax",
           "n_params": theta.size}
    return theta, net

# mete em Matrizes
def unpack_params(theta, net):
    """Desfaz o theta: devolve a lista [(W1, b1), (W2, b2), ...]."""
    camadas, i = [], 0
    for a, b in zip(net["sizes"][:-1], net["sizes"][1:]):
        W = theta[i:i + a * b].reshape(a, b)
        i += a * b
        bb = theta[i:i + b]
        i += b
        camadas.append((W, bb))
    return camadas

def forward(theta, net, X):
    """Propagacao para a frente. tanh nas escondidas, saida linear (logits).

    X  matriz (n x d), uma linha por exemplo
    Devolve Z (n x K), a saida ANTES do sigmoid/softmax, e a lista A com as
    ativacoes de cada camada [X, A1, A2, ...] (o backprop precisa delas).
    """
    camadas = unpack_params(theta, net)
    A = [X]
    for W, b in camadas[:-1]:
        A.append(np.tanh(A[-1] @ W + b))
    W, b = camadas[-1]
    Z = A[-1] @ W + b
    return Z, A

def predict_proba(theta, net, X):
    """Probabilidades previstas: sigmoid (n x 1) ou softmax (n x K)."""
    Z, _ = forward(theta, net, X)
    if net["out"] == "sigmoid":
        return 1.0 / (1.0 + np.exp(-Z))
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)

def loss_from_logits(Z, Y, net, s=None):
    """Perda media e o seu gradiente em relacao a Z, calculados a partir dos logits.

    Binario: entropia cruzada binaria (BCE). Multiclasse: entropia cruzada (CE).
    Y   (n x 1) com 0/1, ou (n x K) em one-hot
    s   pesos por exemplo (n,), opcional (passo 8); por defeito todos 1
    Devolve L (numero) e dZ (n x K), que o backprop usa.
    """
    n = Z.shape[0]
    s = np.ones(n) if s is None else s
    if net["out"] == "sigmoid":
        z, y = Z[:, 0], Y[:, 0]
        l = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
        P = 1.0 / (1.0 + np.exp(-Z))
    else:
        m = Z.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(Z - m).sum(axis=1))
        l = lse - (Z * Y).sum(axis=1)
        P = np.exp(Z - lse[:, None])
    L = np.sum(s * l) / n
    dZ = (P - Y) * s[:, None] / n
    return L, dZ

def loss_grad(theta, net, X, Y, s=None):
    """Perda media e gradiente em relacao a theta (backpropagation).

    Devolve L (numero) e g (vetor do mesmo tamanho que theta).
    E a funcao que os algoritmos de treino (GD, Adam, BFGS) chamam.
    """
    camadas = unpack_params(theta, net)
    Z, A = forward(theta, net, X)
    L, dZ = loss_from_logits(Z, Y, net, s)
    grads = []
    for k in range(len(camadas) - 1, -1, -1):
        W, b = camadas[k]
        grads.append((A[k].T @ dZ, dZ.sum(axis=0)))
        if k > 0:
            dZ = (dZ @ W.T) * (1.0 - A[k] ** 2)
    g = np.concatenate([np.concatenate([dW.ravel(), db])
                        for dW, db in reversed(grads)])
    return L, g

def grad_check(net, X, Y, seed=1, eps=1e-6, s=None):
    """Verifica o gradiente do backprop com diferencas finitas centradas.

    Devolve o erro relativo ||g - g_num|| / (||g|| + ||g_num||).
    Valores ~1e-7 ou menores indicam que o backprop esta correto.
    """
    theta, _ = init_params(net["sizes"], seed)
    _, g = loss_grad(theta, net, X, Y, s)
    g_num = np.zeros_like(theta)
    for i in range(theta.size):
        e = np.zeros_like(theta)
        e[i] = eps
        L_mais, _ = loss_grad(theta + e, net, X, Y, s)
        L_menos, _ = loss_grad(theta - e, net, X, Y, s)
        g_num[i] = (L_mais - L_menos) / (2 * eps)
    return np.linalg.norm(g - g_num) / (np.linalg.norm(g) + np.linalg.norm(g_num))

# =====================================================================
#  4. ALGORITMOS DE TREINO: GD, Adam, BFGS (Pedro)
# =====================================================================
# Regras comuns aos 3 algoritmos:
#   - recebem os mesmos pesos iniciais theta0 (comparacao emparelhada);
#   - tem o mesmo orcamento opts["epochs"], em equivalentes de epoca:
#     1 passagem pelo treino em mini-lotes = 1 gradiente com o treino completo;
#   - devolvem os parametros com a MENOR perda de validacao vista no treino.
#
# Usam estas funcoes da rede (seccao 3):
#   init_params(sizes, seed)      -> (theta0, net)
#   forward(theta, net, X)        -> (logits Z, ativacoes)
#   loss_from_logits(Z, Y, net, s) -> (perda, gradiente em relacao a Z)
#   loss_grad(theta, net, X, Y, s) -> (perda, gradiente em relacao a theta)
# net diz os tamanhos das camadas e a saida (sigmoid ou softmax), e s (n,) sao
# pesos por observacao, ou None para pesos iguais.
#
# opts (dicionario):
#   epochs  orcamento em equivalentes de epoca
#   lr      taxa de aprendizagem (so GD e Adam)
#   seed    ordem dos mini-lotes (so GD e Adam)
#   w_tr, w_va  pesos por observacao no treino e na validacao (opcional)
#
# hist (dicionario devolvido pelos 3):
#   train_loss, val_loss, val_f1, time_s  vetores (epochs + 1,); a posicao e
#       e o estado apos e equivalentes de epoca, e a posicao 0 os pesos iniciais
#   best_val_loss, best_epoch   menor perda de validacao e quando aconteceu
#   n_grad_evals   gradientes completos gastos;  stop_epoch  ultima posicao real
#   elapsed_s      segundos de treino, sem o tempo gasto a medir as curvas
#   diverged       a perda deixou de ser finita ou passou DIVERGE vezes a inicial
#   stop_reason    "orcamento", "gradiente", "pesquisa linear" ou "divergiu"

BATCH_SIZE = 32                                  # igual no GD e no Adam
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8         # Adam (valores do enunciado)
GRAD_TOL = 1e-6                                  # BFGS: para se max|gradiente| < tol
ARMIJO_C1 = 1e-4                                 # BFGS: condicao de Armijo
BACKTRACK = 0.5                                  # BFGS: o passo e reduzido para metade
MAX_LINE_SEARCH = 20                             # BFGS: tentativas por pesquisa linear
DIVERGE = 10.0                                   # perda > 10 x a inicial = divergiu


def predict_class(Z):
    """Passa os logits Z (n x K) a classes (n,): sinal se K = 1, maximo se K > 1."""
    return (Z[:, 0] > 0).astype(int) if Z.shape[1] == 1 else Z.argmax(axis=1)


def new_history(epochs):
    """Cria o historico vazio de um treino (ver a descricao de hist acima)."""
    hist = {c: np.full(epochs + 1, np.nan)
            for c in ("train_loss", "val_loss", "val_f1", "time_s")}
    hist.update(best_val_loss=np.inf, best_epoch=0, n_grad_evals=0, stop_epoch=0,
                elapsed_s=0.0, diverged=False, stop_reason="orcamento")
    return hist


def record_state(hist, pos, theta, theta_best, train_loss, elapsed, net, Xva, Yva, opts):
    """Regista o estado atual nas posicoes pos (slice) do historico.

    Avalia a validacao, deteta divergencia e atualiza o melhor modelo.
    Devolve theta_best: uma copia de theta se a perda de validacao melhorou.
    """
    Z, _ = forward(theta, net, Xva)
    val_loss, _ = loss_from_logits(Z, Yva, net, opts.get("w_va"))
    y_va = Yva[:, 0].astype(int) if Yva.shape[1] == 1 else Yva.argmax(axis=1)
    cm = confusion_matrix(y_va, predict_class(Z), max(2, Yva.shape[1]))
    hist["train_loss"][pos] = train_loss
    hist["val_loss"][pos] = val_loss
    hist["val_f1"][pos] = metrics_from_cm(cm)["macro_f1"]
    hist["time_s"][pos] = elapsed
    hist["elapsed_s"] = elapsed
    hist["stop_epoch"] = pos.stop - 1
    limite = DIVERGE * hist["train_loss"][0]
    # escrito com "not" para tambem apanhar NaN
    if not (np.isfinite(val_loss) and train_loss <= limite):
        hist["diverged"] = True
        hist["stop_reason"] = "divergiu"
        return theta_best
    if val_loss < hist["best_val_loss"]:
        hist["best_val_loss"] = float(val_loss)
        hist["best_epoch"] = pos.stop - 1
        return theta.copy()
    return theta_best


def close_history(hist):
    """Preenche o resto do historico quando o treino parou antes do orcamento.

    Se parou por convergencia, repete o ultimo valor (o modelo ja nao muda).
    Se divergiu, as perdas ficam a infinito.
    """
    e = hist["stop_epoch"]
    for c in ("train_loss", "val_loss", "val_f1", "time_s"):
        hist[c][e + 1:] = hist[c][e]
    if hist["diverged"]:
        hist["train_loss"][e:] = np.inf
        hist["val_loss"][e:] = np.inf
    return hist


def minibatches(n, rng):
    """Baralha os indices 0..n-1 e divide-os em mini-lotes de BATCH_SIZE."""
    ordem = rng.permutation(n)
    return [ordem[i:i + BATCH_SIZE] for i in range(0, n, BATCH_SIZE)]


def train_minibatch(theta0, net, Xtr, Ytr, Xva, Yva, opts, step):
    """Ciclo de treino em mini-lotes, comum ao GD e ao Adam.

    step(theta, grad) devolve os parametros novos; e a unica diferenca entre
    os dois algoritmos. Devolve (theta_best, hist).
    """
    w = opts.get("w_tr")
    # [seed, 1]: sequencia diferente da usada para inicializar os pesos com seed
    rng = np.random.default_rng([opts["seed"], 1])
    hist = new_history(opts["epochs"])
    theta = theta0.copy()

    def full_loss(t):
        Z, _ = forward(t, net, Xtr)
        return loss_from_logits(Z, Ytr, net, w)[0]

    theta_best = record_state(hist, slice(0, 1), theta, theta, full_loss(theta),
                              0.0, net, Xva, Yva, opts)
    elapsed = 0.0
    for epoch in range(1, opts["epochs"] + 1):
        start = time.perf_counter()
        for b in minibatches(len(Xtr), rng):
            _, grad = loss_grad(theta, net, Xtr[b], Ytr[b],
                                None if w is None else w[b])
            theta = step(theta, grad)
        elapsed += time.perf_counter() - start
        hist["n_grad_evals"] = epoch
        theta_best = record_state(hist, slice(epoch, epoch + 1), theta, theta_best,
                                  full_loss(theta), elapsed, net, Xva, Yva, opts)
        if hist["diverged"]:
            break
    return theta_best, close_history(hist)


def train_gd(theta0, net, Xtr, Ytr, Xva, Yva, opts):
    """Gradiente descendente em mini-lote: theta <- theta - lr * grad(mini-lote).

    Devolve (theta_best, hist).
    """
    return train_minibatch(theta0, net, Xtr, Ytr, Xva, Yva, opts,
                           lambda theta, grad: theta - opts["lr"] * grad)


def train_adam(theta0, net, Xtr, Ytr, Xva, Yva, opts):
    """Adam: medias moveis do gradiente (m) e do seu quadrado (v), corrigidas do vies.

    Devolve (theta_best, hist).
    """
    m, v, t = np.zeros_like(theta0), np.zeros_like(theta0), 0

    def step(theta, grad):
        nonlocal m, v, t
        t += 1
        m = BETA1 * m + (1 - BETA1) * grad
        v = BETA2 * v + (1 - BETA2) * grad ** 2
        m_hat = m / (1 - BETA1 ** t)             # m e v comecam em zero:
        v_hat = v / (1 - BETA2 ** t)             # sem isto seriam pequenos de mais
        return theta - opts["lr"] * m_hat / (np.sqrt(v_hat) + EPSILON)

    return train_minibatch(theta0, net, Xtr, Ytr, Xva, Yva, opts, step)


def line_search(theta, loss, slope, direction, max_evals, net, Xtr, Ytr, opts):
    """Pesquisa linear por backtracking com a condicao de Armijo.

    Comeca com passo 1 e divide-o ao meio ate a perda descer o suficiente:
      loss(theta + a * direction) <= loss + ARMIJO_C1 * a * slope
    max_evals limita as tentativas (o que resta do orcamento).
    Devolve (aceite, theta_novo, loss_nova, grad_novo, n_avaliacoes).
    """
    passo = 1.0
    n = min(MAX_LINE_SEARCH, max_evals)
    for k in range(1, n + 1):
        novo = theta + passo * direction
        loss_novo, grad_novo = loss_grad(novo, net, Xtr, Ytr, opts.get("w_tr"))
        if np.isfinite(loss_novo) and loss_novo <= loss + ARMIJO_C1 * passo * slope:
            return True, novo, loss_novo, grad_novo, k
        passo *= BACKTRACK
    return False, theta, loss, None, n


def update_inverse_hessian(H, s, yk):
    """Atualizacao BFGS da aproximacao H da INVERSA da Hessiana (altera H).

    s = variacao dos parametros, yk = variacao do gradiente, r = 1 / (s'yk):
      H <- (I - r s yk') H (I - r yk s') + r s s'
    Desenvolvendo, H <- H + s u' + u s', com
      u = (r^2 yk'H yk + r) / 2 * s - r H yk
    que evita produtos entre matrizes (custo n_params^2 em vez de n_params^3).
    """
    r = 1.0 / (s @ yk)
    Hy = H @ yk
    u = 0.5 * (r ** 2 * (yk @ Hy) + r) * s - r * Hy
    H += np.outer(s, u)
    H += np.outer(u, s)
    return H


def train_bfgs(theta0, net, Xtr, Ytr, Xva, Yva, opts):
    """BFGS (quasi-Newton) com o conjunto de treino completo.

    Em cada iteracao: direcao = -H grad, pesquisa linear e atualizacao de H.
      - H comeca na identidade e, antes da primeira atualizacao, e escalada por
        (s'y) / (y'y);
      - H so e atualizada se s'y > 0, para continuar definida positiva;
      - se a pesquisa linear falhar, tenta outra vez a partir de H = I (descida
        mais ingreme); se tambem ai falhar, para.
    Cada avaliacao do gradiente, incluindo as da pesquisa linear, gasta 1
    equivalente de epoca. Nao usa opts["lr"] nem opts["seed"].
    Devolve (theta_best, hist).
    """
    epochs, p = opts["epochs"], len(theta0)
    hist = new_history(epochs)
    theta = theta0.copy()
    start = time.perf_counter()
    loss, grad = loss_grad(theta, net, Xtr, Ytr, opts.get("w_tr"))
    H, H_nova = np.eye(p), True                  # H_nova: ainda e a identidade
    elapsed = time.perf_counter() - start
    n_evals = 1
    # a 1.a avaliacao gasta 1 equivalente, mas o modelo ainda e o inicial
    theta_best = record_state(hist, slice(0, 2), theta, theta, loss, elapsed,
                              net, Xva, Yva, opts)
    hist["time_s"][0] = 0.0
    hist["best_epoch"] = 0
    while n_evals < epochs and not hist["diverged"]:
        if np.abs(grad).max() < GRAD_TOL:
            hist["stop_reason"] = "gradiente"
            break
        start = time.perf_counter()
        direction = -(H @ grad)
        slope = grad @ direction                 # derivada na direcao: tem de ser < 0
        if slope >= 0:
            H, H_nova = np.eye(p), True
            direction, slope = -grad, -(grad @ grad)
        aceite, novo, loss_novo, grad_novo, k = line_search(
            theta, loss, slope, direction, epochs - n_evals, net, Xtr, Ytr, opts)
        antes = n_evals
        n_evals += k
        parar = False
        if aceite:
            s, yk = novo - theta, grad_novo - grad
            if s @ yk > 1e-10 * np.linalg.norm(s) * np.linalg.norm(yk):
                if H_nova:
                    H *= (s @ yk) / (yk @ yk)
                    H_nova = False
                H = update_inverse_hessian(H, s, yk)
            theta, loss, grad = novo, loss_novo, grad_novo
        elif k < MAX_LINE_SEARCH:
            pass                                 # o orcamento acabou a meio da pesquisa
        elif H_nova:
            hist["stop_reason"] = "pesquisa linear"
            parar = True
        else:
            H, H_nova = np.eye(p), True
        elapsed += time.perf_counter() - start
        theta_best = record_state(hist, slice(antes + 1, n_evals + 1), theta, theta_best,
                                  loss, elapsed, net, Xva, Yva, opts)
        if parar:
            break
    hist["n_grad_evals"] = n_evals
    return theta_best, close_history(hist)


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

def roc_curve(y, score):
    """Curva ROC. Devolve (fpr, tpr, limiares).

    Ordena os exemplos do score mais alto para o mais baixo e, em cada
    limiar distinto, conta os verdadeiros e os falsos positivos acumulados.
    """
    ordem = np.argsort(-score, kind="mergesort")
    y, s = np.asarray(y)[ordem], np.asarray(score)[ordem]
    fim = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # ultimo de cada score igual
    tp = np.cumsum(y)[fim]
    fp = (fim + 1) - tp
    fpr = np.r_[0.0, fp / fp[-1]]
    tpr = np.r_[0.0, tp / tp[-1]]
    return fpr, tpr, np.r_[np.inf, s[fim]]

def roc_auc(y, score):
    """Area debaixo da curva ROC, pela regra dos trapezios."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))

def pr_curve(y, score):
    """Curva precision-recall feita a mao. Devolve (precision, recall, limiares)."""
    ordem = np.argsort(-score, kind="mergesort")
    y, s = np.asarray(y)[ordem], np.asarray(score)[ordem]
    fim = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[fim]
    fp = (fim + 1) - tp
    return tp / (tp + fp), tp / tp[-1], s[fim]

def average_precision(y, score):
    """AP = soma de (R_k - R_{k-1}) * P_k, a mesma definicao do scikit-learn."""
    precision, recall, _ = pr_curve(y, score)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

def best_threshold(y, score):
    """Limiar que maximiza o F1 da classe positiva. Usar SO com a validacao.

    Percorre os limiares da curva PR e calcula F1 = 2PR / (P + R) em cada um.
    Devolve (limiar, F1 nesse limiar). Preve-se "sim" quando score >= limiar.
    """
    precision, recall, limiares = pr_curve(y, score)
    f1 = safe_div(2 * precision * recall, precision + recall)
    i = int(np.argmax(f1))
    return float(limiares[i]), float(f1[i])

def apply_threshold(R, D):
    """Problema binario: refaz as metricas de teste com o limiar escolhido na validacao.

    Para cada execucao, escolhe o limiar que maximiza o F1 da classe positiva
    nos logits de VALIDACAO (Zva) e aplica-o sem mudancas ao teste (Zte).
    Junta tambem a ROC-AUC e a AP de teste, que nao dependem do limiar.
    Devolve um R novo com as mesmas chaves (cm, accuracy, f1, ...), agora com
    o limiar, mais auc, ap e limiar (em probabilidade). O R original nao muda.
    """
    R2 = {}
    for chave, E in R.items():
        runs = []
        for Zva, Zte in zip(E["Zva"], E["Zte"]):
            lim, _ = best_threshold(D["yva"], Zva[:, 0])
            cm = confusion_matrix(D["yte"], (Zte[:, 0] >= lim).astype(int), 2)
            runs.append({**metrics_from_cm(cm), "cm": cm,
                         "auc": roc_auc(D["yte"], Zte[:, 0]),
                         "ap": average_precision(D["yte"], Zte[:, 0]),
                         "limiar": 1.0 / (1.0 + np.exp(-lim))})
        novo = {c: np.array([r[c] for r in runs]) for c in runs[0]}
        novo.update(f1_05=E["f1"][:, 1], precision_05=E["precision"][:, 1],
            recall_05=E["recall"][:, 1], bal_acc_05=E["balanced_accuracy"])
        R2[chave] = {**E, **novo}
    return R2

def binary_table(R2):
    """Tabela do Bank: metricas de teste (media ± desvio) com o limiar da validacao."""
    linhas = {}
    for (arch, alg), E in R2.items():
        linhas[arch, ALG_NOMES[alg]] = {
            "ROC-AUC": mean_std(E["auc"]), "AP": mean_std(E["ap"]),
            "F1 yes (0,5)": mean_std(E["f1_05"]),
            "recall yes (0,5)": mean_std(E["recall_05"]),
            "F1 yes": mean_std(E["f1"][:, 1]),
            "precision yes": mean_std(E["precision"][:, 1]),
            "recall yes": mean_std(E["recall"][:, 1]),
            "balanced acc.": mean_std(E["balanced_accuracy"]),
            "limiar": mean_std(E["limiar"]),
            "tempo medio (s)": f"{E['elapsed_s'].mean():.2f}"}
    return pd.DataFrame(linhas).T.rename_axis(["rede", "algoritmo"])

def plot_box_metric(R2, metrica, titulo, nome, guardar=True):
    """Caixas de bigodes (feitas a mao) de uma metrica de teste nas 30 execucoes.

    metrica: "auc", "ap" ou "f1" (F1 da classe positiva).
    """
    cores = {"gd": "0.6", "adam": "C0", "bfgs": "C3"}
    chaves = list(R2)
    valores = [R2[k][metrica][:, 1] if metrica == "f1" else R2[k][metrica] for k in chaves]
    nomes = [f"{a}\n{ALG_NOMES[alg]}" for a, alg in chaves]
    fig, ax = plt.subplots(figsize=(1.2 * len(chaves) + 1, 4.5))
    draw_boxplot(ax, valores, nomes, cores=[cores[alg] for _, alg in chaves])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel({"auc": "ROC-AUC", "ap": "AP", "f1": "F1 (yes)", "macro_f1": "macro-F1"}[metrica])
    ax.set_title(titulo)
    clean_axis(ax)
    fig.tight_layout()
    if guardar:
        save_fig(fig, nome)
    plt.show()

def plot_roc_pr(R2, D, titulo, nome, guardar=True):
    """Curvas ROC e PR de teste (feitas a mao), uma por rede.

    Em cada rede usa o algoritmo com menor mediana da perda de validacao e,
    dentro dele, a execucao com a perda de validacao mediana.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for arch in dict.fromkeys(a for a, _ in R2):
        alg = best_algorithm(R2, arch)
        E = R2[arch, alg]
        k = int(np.argsort(E["best_val_loss"])[len(E["best_val_loss"]) // 2])
        s = E["Zte"][k][:, 0]
        fpr, tpr, _ = roc_curve(D["yte"], s)
        prec, rec, _ = pr_curve(D["yte"], s)
        rotulo = f"Rede {arch}, {ALG_NOMES[alg]}"
        a1.plot(fpr, tpr, label=f"{rotulo} (AUC {E['auc'][k]:.3f})")
        a2.step(rec, prec, where="post", label=f"{rotulo} (AP {E['ap'][k]:.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=1, label="aleatorio")
    a2.axhline(D["yte"].mean(), color="k", ls="--", lw=1, label="aleatorio")
    a1.set(xlabel="FPR", ylabel="TPR (recall)", title="ROC (teste)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (teste)")
    for ax in (a1, a2):
        ax.legend(fontsize=8)
        clean_axis(ax)
    fig.suptitle(titulo)
    fig.tight_layout()
    if guardar:
        save_fig(fig, nome)
    plt.show()
# =====================================================================
#  6. EXPERIENCIAS: afinacao, validacao cruzada, 30 seeds (Pedro)
# =====================================================================

# D e o dicionario de um dataset (ver build_ctg): X<s>, Y<s>, y<s> para s em
# {tr, va, te}, mais X (n x d) antes de normalizar, y, itr, iva, d e K. K e o
# numero de saidas da rede: 1 no problema binario, com Y<s> de forma (n x 1).
#
# T (resultado de uma afinacao): lrs (n_lr,); val_loss, best_epoch e diverged
#   (n_lr x n_folds); median, q25 e q75 (n_lr,); i_best; best_lr; na_ponta.
#
# R (resultado das experiencias finais): R[(rede, algoritmo)] e um dicionario
# em que a 1.a dimensao de cada vetor e a execucao:
#   seeds, lr, sizes, n_params
#   train_loss, val_loss, val_f1, time_s   (n_runs x epochs + 1), ver hist
#   best_val_loss, best_epoch, n_grad_evals, elapsed_s, diverged, stop_reason
#   cm (n_runs x classes x classes)   matriz de confusao no teste
#   Zva, Zte (n_runs x n x K)         logits na validacao e no teste
#   test_loss                         entropia cruzada no teste, SEM pesos
#   accuracy, macro_f1, ... (n_runs,); precision, recall, f1 (n_runs x classes)

ARCHS = {"A": [10], "B": [100], "C": [10] * 10}  # camadas escondidas do enunciado
TRAINERS = {"gd": train_gd, "adam": train_adam, "bfgs": train_bfgs}
ALG_NOMES = {"gd": "GD mini-lote", "adam": "Adam", "bfgs": "BFGS"}
EPOCHS = 500                                     # orcamento em equivalentes de epoca
SEEDS = range(1, 31)                             # 30 execucoes finais
SEEDS_TUNE = range(101, 106)                     # afinacao: 1 seed por fold, fora de 1..30
LR_GRIDS = {"gd": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
            "adam": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]}


def layer_sizes(D, arch):
    """Tamanhos das camadas [d, escondidas..., K] da rede arch ("A", "B" ou "C")."""
    return [D["d"]] + ARCHS[arch] + [D["K"]]


def make_targets(y, K):
    """Alvo no formato da rede: (n x 1) com 0/1 se K = 1, one-hot (n x K) se K > 1."""
    return y[:, None].astype(float) if K == 1 else one_hot(y, K)


def class_weights(y_tr):
    """Peso de cada classe, w_c = n / (K * n_c), calculado so com o treino.

    As classes raras pesam mais, e a media dos pesos no treino e 1.
    """
    n_c = np.bincount(y_tr)
    return len(y_tr) / (len(n_c) * n_c)


def stratified_folds(y, k, seed=SEED):
    """Divide os indices 0..n-1 em k folds com as proporcoes das classes de y.

    Baralha cada classe e distribui-a a vez pelos folds. Cada classe comeca
    onde a anterior acabou, para os folds ficarem do mesmo tamanho (+- 1).
    Devolve uma lista de k vetores de indices, sem repeticoes entre eles.
    """
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    inicio = 0
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = (inicio + np.arange(len(idx))) % k
        inicio += len(idx)
    return [np.flatnonzero(fold == j) for j in range(k)]


def build_folds(D, k=len(SEEDS_TUNE), seed=SEED):
    """Prepara a validacao cruzada estratificada com o treino + validacao de D.

    O teste nunca entra. Em cada fold, a normalizacao e recalculada so com as
    linhas usadas para treinar. Devolve uma lista de k dicionarios com Xtr,
    Ytr, ytr, Xva, Yva, yva, d e K (o fold j e a validacao do dicionario j).
    """
    base = np.concatenate([D["itr"], D["iva"]])
    folds = []
    for va in stratified_folds(D["y"][base], k, seed):
        iva, itr = base[va], np.delete(base, va)
        S = fit_scaler(D["X"][itr])
        F = {"d": D["d"], "K": D["K"]}
        for s, idx in (("tr", itr), ("va", iva)):
            F["X" + s] = apply_scaler(D["X"][idx], S)
            F["y" + s] = D["y"][idx]
            F["Y" + s] = make_targets(D["y"][idx], D["K"])
        folds.append(F)
    return folds


def tune_learning_rate(folds, arch, alg, lrs, epochs=EPOCHS):
    """Afina a taxa de aprendizagem de um algoritmo numa rede.

    Treina uma vez em cada fold por cada valor de lrs (o fold j usa a seed
    SEEDS_TUNE[j]) e escolhe o valor com a MENOR MEDIANA da melhor perda de
    validacao. A mediana nao e arrastada por uma repeticao que falhe.
    Devolve T (descrito no inicio da seccao).
    """
    lrs = np.sort(np.asarray(lrs, dtype=float))
    forma = (len(lrs), len(folds))
    T = {"arch": arch, "alg": alg, "lrs": lrs, "val_loss": np.empty(forma),
         "best_epoch": np.empty(forma, dtype=int), "diverged": np.empty(forma, dtype=bool)}
    for j, (F, seed) in enumerate(zip(folds, SEEDS_TUNE, strict=True)):
        theta0, net = init_params(layer_sizes(F, arch), seed)
        for i, lr in enumerate(lrs):
            _, h = TRAINERS[alg](theta0, net, F["Xtr"], F["Ytr"], F["Xva"], F["Yva"],
                                 {"epochs": epochs, "lr": lr, "seed": seed})
            T["val_loss"][i, j] = h["best_val_loss"]
            T["best_epoch"][i, j] = h["best_epoch"]
            T["diverged"][i, j] = h["diverged"]
    T["q25"], T["median"], T["q75"] = np.percentile(T["val_loss"], [25, 50, 75], axis=1)
    T["i_best"] = int(T["median"].argmin())
    T["best_lr"] = float(lrs[T["i_best"]])
    # numa ponta da grelha, o minimo verdadeiro pode estar fora dela
    T["na_ponta"] = T["i_best"] in (0, len(lrs) - 1)
    return T


def tune_all(D, grids=LR_GRIDS, epochs=EPOCHS):
    """Afina o GD e o Adam nas 3 redes, com validacao cruzada estratificada.

    Devolve TUNE[(rede, algoritmo)] = T e avisa se algum valor escolhido ficou
    numa ponta da grelha (nesse caso, convem alargar a grelha).
    """
    folds, TUNE = build_folds(D), {}
    for arch in ARCHS:
        for alg, lrs in grids.items():
            start = time.perf_counter()
            T = TUNE[arch, alg] = tune_learning_rate(folds, arch, alg, lrs, epochs)
            print(f"rede {arch} {ALG_NOMES[alg]:13s} lr = {T['best_lr']:<7g} "
                  f"CE mediana {T['median'][T['i_best']]:.4f} | "
                  f"{time.perf_counter() - start:.0f} s"
                  + ("  <- NA PONTA DA GRELHA" if T["na_ponta"] else ""))
    return TUNE


def tuning_table(TUNE):
    """Todas as repeticoes da afinacao: melhor CE de validacao por valor e fold."""
    linhas = []
    for (arch, alg), T in TUNE.items():
        for i, lr in enumerate(T["lrs"]):
            linhas.append({"rede": arch, "algoritmo": ALG_NOMES[alg], "lr": lr,
                           **{f"fold {j + 1}": v for j, v in enumerate(T["val_loss"][i])},
                           "mediana": T["median"][i],
                           "epoca mediana": np.median(T["best_epoch"][i]),
                           "divergiram": T["diverged"][i].sum(),
                           "escolhido": "<--" if i == T["i_best"] else ""})
    return pd.DataFrame(linhas).set_index(["rede", "algoritmo", "lr"]).round(4)


def run_experiments(D, TUNE, algs=tuple(TRAINERS), seeds=SEEDS, epochs=EPOCHS, weighted=False):
    """Experiencias finais: treina cada rede com cada algoritmo, uma vez por seed.

    TUNE      resultado de tune_all, de onde vem a taxa de cada combinacao
    weighted  True = perda ponderada por classe (estudo do desequilibrio)
    Na execucao k, todos os algoritmos partem dos MESMOS pesos iniciais, e o GD
    e o Adam veem os mini-lotes pela mesma ordem. Com weighted, os pesos do
    treino aplicam-se tambem a perda de validacao, para escolher o modelo pela
    mesma perda que se minimiza. O teste so e avaliado no modelo devolvido.
    Devolve R (descrito no inicio da seccao).
    """
    R = {}
    w = class_weights(D["ytr"])
    n_classes = len(w)
    for arch in ARCHS:
        start = time.perf_counter()
        runs = {alg: [] for alg in algs}
        for seed in seeds:
            theta0, net = init_params(layer_sizes(D, arch), seed)
            for alg in algs:
                opts = {"epochs": epochs, "seed": seed}
                if alg != "bfgs":
                    opts["lr"] = TUNE[arch, alg]["best_lr"]
                if weighted:
                    opts.update(w_tr=w[D["ytr"]], w_va=w[D["yva"]])
                theta, h = TRAINERS[alg](theta0, net, D["Xtr"], D["Ytr"],
                                         D["Xva"], D["Yva"], opts)
                Zte, _ = forward(theta, net, D["Xte"])
                cm = confusion_matrix(D["yte"], predict_class(Zte), n_classes)
                runs[alg].append({**h, **metrics_from_cm(cm), "cm": cm, "Zte": Zte,
                                  "Zva": forward(theta, net, D["Xva"])[0],
                                  "test_loss": loss_from_logits(Zte, D["Yte"], net)[0]})
        for alg in algs:
            E = {c: np.array([r[c] for r in runs[alg]]) for c in runs[alg][0]}
            E.update(seeds=np.array(seeds), sizes=net["sizes"], n_params=net["n_params"],
                     lr=np.nan if alg == "bfgs" else TUNE[arch, alg]["best_lr"])
            R[arch, alg] = E
        print(f"rede {arch}: {len(seeds)} execucoes x {len(algs)} algoritmo(s) em "
              f"{time.perf_counter() - start:.0f} s")
    return R


def best_algorithm(R, arch):
    """Algoritmo com a menor mediana da perda de VALIDACAO na rede arch (nao usa o teste)."""
    algs = [alg for a, alg in R if a == arch]
    return min(algs, key=lambda alg: np.median(R[arch, alg]["best_val_loss"]))


def runs_table(R):
    """Uma linha por execucao: perdas, metricas de teste, custo e forma como parou.

    "epoca F1" e a epoca com maior macro-F1 de validacao, para comparar com a
    escolhida pela perda ("best_epoch"). "sem prever" conta as classes que o
    modelo nunca previu no teste (2 no CTG = so preve uma classe).
    """
    numeros = ["best_val_loss", "test_loss", "accuracy", "balanced_accuracy", "macro_precision",
               "macro_recall", "macro_f1", "micro_f1", "weighted_f1", "best_epoch",
               "n_grad_evals", "elapsed_s", "diverged", "stop_reason"]
    partes = []
    for (arch, alg), E in R.items():
        T = pd.DataFrame({c: E[c] for c in numeros})
        T.insert(0, "seed", E["seeds"])
        T["epoca F1"] = E["val_f1"].argmax(axis=1)
        T["sem prever"] = (E["cm"].sum(axis=1) == 0).sum(axis=1)
        for nome in ("precision", "recall", "f1"):
            for c in range(E[nome].shape[1]):
                T[f"{nome}_{c}"] = E[nome][:, c]
        T.insert(0, "algoritmo", ALG_NOMES[alg])
        T.insert(0, "rede", arch)
        partes.append(T)
    return pd.concat(partes).set_index(["rede", "algoritmo", "seed"]).round(4)


def history_table(R, qual="val_loss", passo=50):
    """Perda (ou val_f1) de cada execucao, de passo em passo equivalentes de epoca."""
    partes = []
    for (arch, alg), E in R.items():
        pos = np.arange(0, E[qual].shape[1], passo)
        T = pd.DataFrame(E[qual][:, pos], columns=pos)
        T.insert(0, "seed", E["seeds"])
        T.insert(0, "algoritmo", ALG_NOMES[alg])
        T.insert(0, "rede", arch)
        partes.append(T)
    return pd.concat(partes).set_index(["rede", "algoritmo", "seed"]).round(4)


def mean_std(v):
    """Texto "media ± desvio-padrao" (amostral) de um vetor de execucoes."""
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def summary_table(R):
    """Tabela principal: accuracy e macro-F1 de teste e tempo, por rede e algoritmo."""
    linhas = {}
    for (arch, alg), E in R.items():
        f = E["macro_f1"]
        linhas[arch, ALG_NOMES[alg]] = {
            "accuracy": mean_std(E["accuracy"]), "macro-F1": mean_std(f),
            "mediana": f"{np.median(f):.3f}", "melhor": f"{f.max():.3f}",
            "pior": f"{f.min():.3f}", "tempo medio (s)": f"{E['elapsed_s'].mean():.2f}"}
    return pd.DataFrame(linhas).T.rename_axis(["rede", "algoritmo"])


def metrics_summary(R, classes):
    """Segunda tabela: as restantes metricas de teste, em media ± desvio-padrao."""
    linhas = {}
    for (arch, alg), E in R.items():
        L = {"CE teste": mean_std(E["test_loss"])}
        for m in ("balanced_accuracy", "macro_precision", "macro_recall", "micro_precision",
                  "micro_recall", "micro_f1", "weighted_f1"):
            L[m] = mean_std(E[m])
        for nome in ("precision", "recall", "f1"):
            for c, classe in enumerate(classes):
                L[f"{nome} {classe}"] = mean_std(E[nome][:, c])
        L["aval. gradiente"] = f"{E['n_grad_evals'].mean():.0f}"
        L["divergiram"] = str(E["diverged"].sum())
        linhas[arch, ALG_NOMES[alg]] = L
    return pd.DataFrame(linhas)


def imbalance_table(R, Rw, classes):
    """Compara as execucoes sem pesos (R) com as execucoes com pesos de classe (Rw).

    So entram as combinacoes que existem em Rw. Mostra tambem a precisao e o
    recall das classes minoritarias (todas menos a mais frequente no teste).
    """
    linhas = {}
    for (arch, alg) in Rw:
        for nome, E in (("sem pesos", R[arch, alg]), ("com pesos", Rw[arch, alg])):
            maior = E["cm"][0].sum(axis=1).argmax()
            L = {m: mean_std(E[m]) for m in ("accuracy", "balanced_accuracy", "macro_f1")}
            for c, classe in enumerate(classes):
                if c != maior:
                    L["precision " + classe] = mean_std(E["precision"][:, c])
                    L["recall " + classe] = mean_std(E["recall"][:, c])
            linhas[arch, ALG_NOMES[alg], nome] = L
    return pd.DataFrame(linhas).T.rename_axis(["rede", "algoritmo", "perda"])


def reference_models(D, classes):
    """Modelos de referencia no teste: classe maioritaria e regressao logistica.

    A regressao logistica (binaria ou multinomial) e a do scikit-learn, sem
    regularizacao na pratica (penalizacao 1e-10), como as redes, e com as mesmas
    entradas. Aparece com e sem pesos de classe (os mesmos de class_weights).
    Devolve (tabela, REF), com REF[nome] = metricas de metrics_from_cm.
    """
    # no scikit-learn 1.10, C passou a chamar-se alpha = 1 / C
    reg = {"alpha": 1e-10} if "alpha" in LogisticRegression().get_params() else {"C": 1e10}
    prev = {"classe maioritaria": predict_majority(D["ytr"], len(D["yte"]))}
    for nome, pesos in (("regressao logistica", None),
                        ("regressao logistica c/ pesos", "balanced")):
        modelo = LogisticRegression(class_weight=pesos, max_iter=10000, **reg)
        prev[nome] = modelo.fit(D["Xtr"], D["ytr"]).predict(D["Xte"])
    REF = {nome: metrics_from_cm(confusion_matrix(D["yte"], p, len(classes)))
           for nome, p in prev.items()}
    T = pd.DataFrame({nome: {**{m: M[m] for m in ("accuracy", "balanced_accuracy", "macro_f1")},
                             **{f"{m} {c}": M[m][i] for m in ("precision", "recall")
                                for i, c in enumerate(classes)}}
                      for nome, M in REF.items()}).T
    return T.round(3), REF

# =====================================================================
#  7. GRAFICOS
# =====================================================================

ALG_CORES = {"gd": "#257de0", "adam": "#f47230", "bfgs": "#00b894"}
ARCH_CORES = {"A": "#6a4ce2", "B": "#ee7fac", "C": "#008a17"}
ARCH_MARCAS = {"A": "o", "B": "s", "C": "^"}


def clean_axis(ax):
    """Tira as linhas de cima e da direita do eixo e poe uma grelha leve atras."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color="0.9", lw=0.8)
    ax.set_axisbelow(True)


def log_ticks(ax, lo, hi):
    """Limites [lo, hi] e marcas com numero num eixo vertical logaritmico.

    Sem isto, quando o eixo cabe dentro de uma decada quase nao ha numeros.
    """
    marcas = np.array([m * 10.0 ** e for e in range(-8, 4) for m in (1, 2, 3, 5, 7)])
    marcas = marcas[(marcas >= lo) & (marcas <= hi)]
    if len(marcas) > 7:                          # muitas decadas: so 1, 10, 100...
        marcas = marcas[np.isclose(np.log10(marcas) % 1, 0)]
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_yticks(marcas, [f"{m:g}" for m in marcas])
    ax.minorticks_off()


def plot_tuning(TUNE, titulo, nome, guardar=True):
    """Afinacao: mediana e quartis da CE de validacao contra a taxa de aprendizagem.

    Um grafico por algoritmo e uma linha por rede; o circulo grande marca o
    valor escolhido. Os valores acima do grafico ficam encostados ao topo.
    """
    algs = list(dict.fromkeys(alg for _, alg in TUNE))
    lo = 0.93 * min(T["q25"].min() for T in TUNE.values())
    hi = 5 * min(T["median"].min() for T in TUNE.values())
    fig, axs = plt.subplots(1, len(algs), figsize=(5.5 * len(algs), 4.2),
                            sharey=True, squeeze=False)
    for ax, alg in zip(axs[0], algs):
        for k, arch in enumerate(ARCHS):
            T, cor = TUNE[arch, alg], ARCH_CORES[arch]
            x = T["lrs"] * 1.06 ** (k - 1)       # pequeno desvio: barras lado a lado
            med = np.minimum(T["median"], hi)
            ax.plot(x, med, marker=ARCH_MARCAS[arch], color=cor, lw=2, ms=6,
                    label=f"rede {arch} (lr = {T['best_lr']:g})")
            ax.vlines(x, T["q25"], np.minimum(T["q75"], hi), color=cor, lw=1.5, alpha=0.6)
            ax.plot(x[T["i_best"]], med[T["i_best"]], "o", ms=15, mfc="none", mec=cor, mew=2)
        clean_axis(ax)
        ax.set_xscale("log")
        log_ticks(ax, lo, hi)
        ax.set_xlabel("Taxa de aprendizagem")
        ax.set_title(f"{titulo}: {ALG_NOMES[alg]}")
        ax.legend(frameon=False, fontsize=9)
    axs[0, 0].set_ylabel("CE de validacao (mediana dos folds)")
    fig.tight_layout()
    if guardar:
        save_fig(fig, nome)
    plt.show()


def plot_training_curves(R, arch, titulo, nome, eixo="epocas", guardar=True):
    """Perda de treino e de validacao dos algoritmos na rede arch.

    Linha = mediana das execucoes; faixa = intervalo interquartil.
    eixo "epocas" usa equivalentes de epoca (igual custo) e "tempo" usa segundos
    (mediana das execucoes). A bola marca a mediana da epoca do modelo devolvido.
    """
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    lo, hi = np.inf, 0.0
    for ax, qual, parte in zip(axs, ("train_loss", "val_loss"), ("treino", "validacao")):
        for alg, cor in ALG_CORES.items():
            if (arch, alg) not in R:
                continue
            E = R[arch, alg]
            # interpolar entre dois infinitos (execucoes divergidas) da NaN: volta a infinito
            with np.errstate(invalid="ignore"):
                Q = np.percentile(E[qual], [25, 50, 75], axis=0)
            q1, med, q3 = np.where(np.isnan(Q), np.inf, Q)
            x = (np.median(E["time_s"], axis=0) if eixo == "tempo"
                 else np.arange(E[qual].shape[1]))
            ax.fill_between(x, q1, q3, color=cor, alpha=0.2, lw=0)
            ax.plot(x, med, color=cor, lw=1.5, label=ALG_NOMES[alg])
            i = int(np.median(E["best_epoch"]))
            ax.plot(x[i], med[i], "o", color=cor, ms=8, mec="w", mew=1.5, zorder=3)
            lo = min(lo, q1[q1 > 0].min())
            hi = max(hi, q3[np.isfinite(q3)].max())
        ax.set_title(f"{titulo}, rede {arch}: {parte}")
        ax.set_xlabel("Tempo de treino (s)" if eixo == "tempo" else "Equivalentes de epoca")
        clean_axis(ax)
    lo = max(lo, 1e-6)                           # treino quase perfeito: nao esmagar o resto
    for ax in axs:
        log_ticks(ax, 0.85 * lo, 1.15 * hi)
    axs[0].set_ylabel("Entropia cruzada (mediana e IQR)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if guardar:
        save_fig(fig, nome)
    plt.show()


def plot_confusion(R, classes, titulo, nome, guardar=True):
    """Matrizes de confusao no teste, normalizadas por linha (media das execucoes).

    Uma linha por rede e uma coluna por algoritmo. A diagonal e o recall.
    """
    archs = list(dict.fromkeys(a for a, _ in R))
    algs = list(dict.fromkeys(alg for _, alg in R))
    fig, axs = plt.subplots(len(archs), len(algs), squeeze=False,
                            figsize=(3.6 * len(algs) + 0.6, 3.3 * len(archs) + 0.5))
    for i, arch in enumerate(archs):
        for j, alg in enumerate(algs):
            ax, cm = axs[i, j], R[arch, alg]["cm"]
            P = safe_div(cm, cm.sum(axis=2, keepdims=True)).mean(axis=0)
            ax.imshow(P, cmap="Blues", vmin=0, vmax=1)
            for r in range(len(classes)):
                for c in range(len(classes)):
                    ax.text(c, r, f"{100 * P[r, c]:.1f}%", ha="center", va="center",
                            color="w" if P[r, c] > 0.55 else "k")
            ax.set_xticks(range(len(classes)), classes, fontsize=8)
            ax.set_yticks(range(len(classes)), classes if j == 0 else [""] * len(classes),
                          fontsize=8)
            ax.set_title(f"Rede {arch}, {ALG_NOMES[alg]}", fontsize=10)
            if j == 0:
                ax.set_ylabel("Classe real")
            if i == len(archs) - 1:
                ax.set_xlabel("Classe prevista")
    fig.suptitle(titulo)
    fig.tight_layout()
    if guardar:
        save_fig(fig, nome)
    plt.show()


def plot_class_bars(R, classes, titulo, nome, guardar=True):
    """Precisao, recall e F1 de cada classe no teste (media e desvio das execucoes).

    Cada rede aparece com o seu melhor algoritmo, escolhido na validacao.
    """
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    x = np.arange(len(classes))
    for ax, metrica, texto in zip(axs, ("precision", "recall", "f1"), ("Precisao", "Recall", "F1")):
        for k, arch in enumerate(ARCHS):
            alg = best_algorithm(R, arch)
            v = R[arch, alg][metrica]
            pos = x + 0.27 * (k - 1)
            ax.bar(pos, v.mean(axis=0), 0.25, color=ARCH_CORES[arch],
                   label=f"rede {arch}, {ALG_NOMES[alg]}")
            ax.errorbar(pos, v.mean(axis=0), v.std(axis=0, ddof=1), fmt="none",
                        ecolor="0.25", lw=1, capsize=2)
            for p, m in zip(pos, v.mean(axis=0)):
                ax.text(p, 0.02, f"{m:.2f}", ha="center", va="bottom", rotation=90,
                        fontsize=8, color="k" if arch == "B" else "w")
        clean_axis(ax)
        ax.set_xticks(x, classes)
        ax.set_ylim(0, 1.05)
        ax.set_title(texto)
    axs[0].set_ylabel("Teste (media das execucoes)")
    fig.suptitle(titulo)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if guardar:
        save_fig(fig, nome)
    plt.show()


def plot_imbalance(R, Rw, classes, titulo, nome, guardar=True):
    """Metricas de teste sem pesos (R) e com pesos de classe (Rw), um grafico por rede.

    Barras = media das execucoes; tracos = desvio-padrao. Se Rw tiver varios
    algoritmos, mostra o melhor de cada rede na validacao, sem pesos.
    """
    archs = list(dict.fromkeys(a for a, _ in Rw))
    fig, axs = plt.subplots(1, len(archs), figsize=(4.8 * len(archs), 4.8),
                            sharey=True, squeeze=False)
    nomes = (["accuracy", "balanced\naccuracy", "macro-F1"]
             + [f"{m}\n{c}" for c in classes for m in ("precisao", "recall")])
    x = np.arange(len(nomes))
    for ax, arch in zip(axs[0], archs):
        alg = best_algorithm({k: R[k] for k in Rw}, arch)
        for k, (texto, E, cor) in enumerate((("sem pesos", R[arch, alg], "0.7"),
                                             ("com pesos", Rw[arch, alg], "#257de0"))):
            v = np.column_stack([E["accuracy"], E["balanced_accuracy"], E["macro_f1"]]
                                + [E[m][:, c] for c in range(len(classes))
                                   for m in ("precision", "recall")])
            pos = x + 0.41 * (k - 0.5)
            ax.bar(pos, v.mean(axis=0), 0.38, color=cor, label=texto)
            ax.errorbar(pos, v.mean(axis=0), v.std(axis=0, ddof=1), fmt="none",
                        ecolor="0.25", lw=1, capsize=2)
        clean_axis(ax)
        ax.set_xticks(x, nomes, rotation=90, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Rede {arch}, {ALG_NOMES[alg]}")
    axs[0, 0].set_ylabel("Teste (media das execucoes)")
    fig.suptitle(titulo)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if guardar:
        save_fig(fig, nome)
    plt.show()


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