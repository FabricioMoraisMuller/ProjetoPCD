#!/usr/bin/env python3
"""
Lê os CSVs do benchmark (OpenMP e MPI), consolida e gera tabelas e gráficos.

Uso:
    python3 plotar_resultados.py [pasta] [--padrao "resultados_benchmark*.csv"] [--mostrar]

Exemplo (na raiz do projeto):
    python3 plotar_resultados.py benchmark_multimatrizes_orig

Regras de leitura:
  - Arquivos cujo nome contém "MPI" (sem diferenciar maiúsculas) são tratados como MPI;
    os demais, como OpenMP.
  - O nº de threads/processos vem da coluna 'threads' do próprio CSV.

Saída (em <pasta>/graficos/): PNGs, resultados_consolidados.csv e resumo_melhor_kc.csv
Dependências: pip install pandas matplotlib
"""
import argparse
import glob
import os
import sys

import pandas as pd
import matplotlib

ap = argparse.ArgumentParser(description="Gráficos do benchmark GEMM (OpenMP vs MPI)")
ap.add_argument("pasta", nargs="?", default=".", help="pasta com os CSVs (padrão: atual)")
ap.add_argument("--padrao", default="resultados_benchmark*.csv", help="padrão dos nomes dos CSVs")
ap.add_argument("--mostrar", action="store_true", help="abre as janelas dos gráficos (precisa de interface gráfica)")
args = ap.parse_args()

if not args.mostrar:
    matplotlib.use("Agg")          # sem interface gráfica (ex.: WSL)
import matplotlib.pyplot as plt

COR = {"OpenMP": "tab:blue", "MPI": "tab:orange"}
SAIDA = os.path.join(args.pasta, "graficos")
os.makedirs(SAIDA, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. Leitura e consolidação
# ----------------------------------------------------------------------------
def carregar(pasta, padrao):
    arquivos = sorted(glob.glob(os.path.join(pasta, padrao)))
    if not arquivos:
        sys.exit(f"Nenhum arquivo '{padrao}' encontrado em '{pasta}'.")
    frames = []
    for f in arquivos:
        nome = os.path.basename(f)
        try:
            d = pd.read_csv(f)
        except Exception as e:
            print(f"[aviso] não foi possível ler {nome}: {e}")
            continue
        if d.empty or "tempo_paralelo_s" not in d.columns:
            print(f"[aviso] {nome} ignorado (vazio ou sem as colunas esperadas)")
            continue
        d["impl"] = "MPI" if "mpi" in nome.lower() else "OpenMP"
        d["P"] = d["threads"].astype(int)
        d["arquivo"] = nome
        frames.append(d)
        print(f"  lido: {nome:60s} -> {d['impl'].iloc[0]:6s} P={[int(x) for x in sorted(d['P'].unique())]}  ({len(d)} linhas)")
    if not frames:
        sys.exit("Nenhum CSV válido.")
    return pd.concat(frames, ignore_index=True)


print("Arquivos encontrados:")
df = carregar(args.pasta, args.padrao)
df.to_csv(os.path.join(SAIDA, "resultados_consolidados.csv"), index=False)

erros = (df["status"] != "OK").sum()
print(f"\nValidação: {len(df) - erros} OK, {erros} com ERRO")
if erros:
    print(df[df["status"] != "OK"][["impl", "P", "tipo_dado", "dimensao", "k_c"]].to_string(index=False))

# ----------------------------------------------------------------------------
# 2. Melhor k_c por configuração e métricas derivadas
# ----------------------------------------------------------------------------
chave = ["impl", "tipo_dado", "dimensao", "P"]
best = df.loc[df.groupby(chave)["tempo_paralelo_s"].idxmin()].copy()

pmin = best.groupby("impl")["P"].min()
base = (best[best.apply(lambda r: r.P == pmin[r.impl], axis=1)]
        .set_index(["impl", "tipo_dado", "dimensao"])["tempo_paralelo_s"])
best["speedup_rel"] = [base.get((r.impl, r.tipo_dado, r.dimensao), float("nan")) / r.tempo_paralelo_s
                       for r in best.itertuples()]
best["eficiencia_rel_%"] = [100 * r.speedup_rel / (r.P / pmin[r.impl]) for r in best.itertuples()]
best["pct_do_cblas_%"] = 100 * best["gflops"] / best["gflops_cblas"]

colunas = ["tipo_dado", "dimensao", "impl", "P", "k_c", "tempo_paralelo_s", "gflops",
           "speedup", "eficiencia", "speedup_rel", "eficiencia_rel_%",
           "tempo_cblas_s", "gflops_cblas", "pct_do_cblas_%"]
resumo = best[colunas].sort_values(["tipo_dado", "dimensao", "impl", "P"])
resumo.round(4).to_csv(os.path.join(SAIDA, "resumo_melhor_kc.csv"), index=False)

print("\n=== Melhor k_c por configuração ===")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print(resumo.round(3).to_string(index=False))

if best["impl"].nunique() == 2:
    pv = best.pivot_table(index=["tipo_dado", "dimensao", "P"], columns="impl", values="tempo_paralelo_s")
    if {"OpenMP", "MPI"} <= set(pv.columns):
        pv = pv.dropna()
        pv["MPI/OpenMP"] = pv["MPI"] / pv["OpenMP"]
        print("\n=== Tempo: MPI vs OpenMP (mesmo nº de threads/processos) ===")
        print(pv.round(4).to_string())

# ----------------------------------------------------------------------------
# 3. Gráficos
# ----------------------------------------------------------------------------
tipos = sorted(best.tipo_dado.unique(), reverse=True)     # float, double
dims = sorted(best.dimensao.unique())
Ps = sorted(best.P.unique())


def grade(metrica, ylabel, titulo, arquivo, ideal=False, cblas=None):
    fig, axs = plt.subplots(len(tipos), len(dims), figsize=(4.8 * len(dims), 3.8 * len(tipos)),
                            squeeze=False)
    for i, tp in enumerate(tipos):
        for j, dm in enumerate(dims):
            ax = axs[i][j]
            sub = best[(best.tipo_dado == tp) & (best.dimensao == dm)]
            for impl in ["OpenMP", "MPI"]:
                s = sub[sub.impl == impl].sort_values("P")
                if s.empty:
                    continue
                ax.plot(s.P, s[metrica], "o-", color=COR[impl], label=impl)
                if cblas:
                    ax.plot(s.P, s[cblas], ":", color=COR[impl], alpha=0.7, label=f"CBLAS ({impl})")
            if ideal:
                p0 = min(Ps)
                ax.plot(Ps, [p / p0 for p in Ps], "k--", label="ideal")
            ax.set_title(f"{tp} - {dm}x{dm}")
            ax.set_xlabel("threads (OpenMP) / processos (MPI)")
            ax.set_ylabel(ylabel)
            ax.set_xticks(Ps)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle(titulo, fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(SAIDA, arquivo), dpi=130)
    print("  salvo:", os.path.join(SAIDA, arquivo))


print("\nGerando gráficos...")
grade("tempo_paralelo_s", "tempo (s)", "Tempo de execução (melhor k_c)",
      "01_tempo.png", cblas="tempo_cblas_s")
grade("gflops", "GFLOPS", "Desempenho (melhor k_c)", "02_gflops.png", cblas="gflops_cblas")
grade("pct_do_cblas_%", "% do CBLAS", "Desempenho em relação ao CBLAS (melhor k_c)", "03_pct_cblas.png")
grade("speedup_rel", "speedup", "Speedup relativo ao menor P da própria implementação",
      "04_speedup.png", ideal=True)
grade("eficiencia_rel_%", "eficiência (%)", "Eficiência relativa ao menor P da própria implementação",
      "05_eficiencia.png")

# Sensibilidade ao k_c (maior dimensão)
dm = max(dims)
fig, axs = plt.subplots(1, len(tipos), figsize=(6.5 * len(tipos), 4.2), squeeze=False)
for i, tp in enumerate(tipos):
    ax = axs[0][i]
    for impl, ls in [("OpenMP", "-"), ("MPI", "--")]:
        for P in Ps:
            s = df[(df.impl == impl) & (df.P == P) & (df.tipo_dado == tp) &
                   (df.dimensao == dm)].sort_values("k_c")
            if not s.empty:
                ax.plot(s.k_c, s.tempo_paralelo_s, "o" + ls, label=f"{impl} P={P}")
    ax.set_title(f"Sensibilidade ao k_c - {tp} - {dm}x{dm}")
    ax.set_xlabel("k_c"); ax.set_ylabel("tempo (s)")
    ax.set_xscale("log", base=2); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(SAIDA, "06_sensibilidade_kc.png"), dpi=130)
print("  salvo:", os.path.join(SAIDA, "06_sensibilidade_kc.png"))

# Razão de tempo MPI / OpenMP
if best["impl"].nunique() == 2:
    pv = best.pivot_table(index=["tipo_dado", "dimensao", "P"], columns="impl",
                          values="tempo_paralelo_s").dropna()
    if {"OpenMP", "MPI"} <= set(pv.columns):
        pv["razao"] = pv["MPI"] / pv["OpenMP"]
        fig, axs = plt.subplots(1, len(tipos), figsize=(6 * len(tipos), 4), squeeze=False)
        for i, tp in enumerate(tipos):
            ax = axs[0][i]
            for dm_ in dims:
                try:
                    s = pv.loc[(tp, dm_)].sort_index()
                except KeyError:
                    continue
                ax.plot(s.index, s["razao"], "o-", label=f"{dm_}x{dm_}")
            ax.axhline(1.0, color="k", ls="--", lw=1)
            ax.set_title(f"Tempo MPI / OpenMP - {tp}  (>1: MPI mais lento)")
            ax.set_xlabel("threads / processos"); ax.set_ylabel("razão de tempo")
            ax.set_xticks(Ps); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(SAIDA, "07_razao_mpi_openmp.png"), dpi=130)
        print("  salvo:", os.path.join(SAIDA, "07_razao_mpi_openmp.png"))

print(f"\nPronto. Arquivos em: {os.path.abspath(SAIDA)}")
if args.mostrar:
    plt.show()