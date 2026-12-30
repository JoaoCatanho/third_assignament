"""ann_lib.py - Biblioteca do Trabalho 3 de RNA (2026/27).

Contem todas as funcoes do estudo: dados, rede, algoritmos de treino,
metricas, experiencias e graficos. So imports, constantes e funcoes.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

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
# =====================================================================
#  2. DADOS - CARDIOTOCOGRAPHY (Pedro)
# =====================================================================

# =====================================================================
#  3. REDE: inicializacao, forward, perdas, backprop (Joao)
# =====================================================================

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

# =====================================================================
#  5. METRICAS (Joao: binarias | Pedro: multiclasse)
# =====================================================================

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