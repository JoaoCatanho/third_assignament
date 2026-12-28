"""ann_lib.py - Biblioteca do Trabalho 3 de RNA (2026/27).

Contem todas as funcoes do estudo: dados, rede, algoritmos de treino,
metricas, experiencias e graficos. So imports, constantes e funcoes.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    """Inspecao inicial do Bank (passo 1). Imprime e devolve um resumo."""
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

# =====================================================================
#  2. DADOS - CARDIOTOCOGRAPHY (Pedro)
# =====================================================================

# =====================================================================
#  3. REDE: inicializacao, forward, perdas, backprop (Joao)
# =====================================================================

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