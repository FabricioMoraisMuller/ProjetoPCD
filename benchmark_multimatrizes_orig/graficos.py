#!/usr/bin/env python3
"""
Análise dos benchmarks GEMM: threads (OpenMP) x processos (MPI) x híbrido (MPI+OpenMP).

Responde, com gráficos e tabelas:
  1) Qual o custo/desempenho de usar várias THREADS?            (categoria OpenMP)
  2) E se, em vez de threads, eu usar PROCESSOS?                (categoria MPI)
  3) E uma COMBINAÇÃO entre os dois?                            (categoria Híbrido)

Uso:
    python3 plotar_resultados.py [pasta] [--padrao "resultados_benchmark*.csv"] [--mostrar]

Como as configurações são identificadas:
  - CSV do programa híbrido (colunas 'processos' e 'threads_por_processo'): usa essas colunas.
  - CSV não híbrido: vale o NOME do arquivo, ex. "..._2processos.csv" (2 processos MPI) ou
    "..._4threads.csv" (4 threads OpenMP). A coluna 'threads' só é usada se o nome não tiver número,
    e o script avisa se ela divergir do nome.
  Categoria: 1x1 = base | só threads = OpenMP | só processos = MPI | ambos = Híbrido.

Definições (por tipo de dado e tamanho, usando o melhor k_c de cada configuração):
  W            = processos x threads (unidades de execução)
  T_base       = melhor tempo sequencial medido (1 unidade)
  speedup      = T_base / tempo
  eficiência   = speedup / W
  custo        = W x tempo  (núcleo·segundo; o ideal é igual a T_base)

Saída em <pasta>/graficos/. Dependências: pip install pandas matplotlib numpy
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

ap = argparse.ArgumentParser(description="Análise GEMM: threads x processos x híbrido")
ap.add_argument("pasta", nargs="?", default=".", help="pasta com os CSVs (padrão: atual)")
ap.add_argument("--padrao", default="resultados_benchmark*.csv", help="padrão dos nomes dos CSVs")
ap.add_argument("--mostrar", action="store_true", help="abre as janelas (precisa de interface gráfica)")
args = ap.parse_args()

if not args.mostrar:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, ScalarFormatter

CATS = ["OpenMP", "MPI", "Híbrido"]
ORD = {"Base": 0, "OpenMP": 1, "MPI": 2, "Híbrido": 3}
COR = {"Base": "tab:gray", "OpenMP": "tab:blue", "MPI": "tab:orange", "Híbrido": "tab:green"}
MARC = {"Base": "s", "OpenMP": "o", "MPI": "^", "Híbrido": "D"}
SAIDA = os.path.join(args.pasta, "graficos")
os.makedirs(SAIDA, exist_ok=True)


def salvar(fig, nome):
    caminho = os.path.join(SAIDA, nome)
    fig.savefig(caminho, dpi=130, bbox_inches="tight")
    print("  salvo:", caminho)


# ----------------------------------------------------------------------------
# 1. Leitura
# ----------------------------------------------------------------------------
def categoria(p, t):
    if p == 1 and t == 1:
        return "Base"
    if t == 1:
        return "MPI"
    if p == 1:
        return "OpenMP"
    return "Híbrido"


def rotulo(p, t):
    c = categoria(p, t)
    return {"Base": "1 (seq.)", "OpenMP": f"OpenMP {t}t", "MPI": f"MPI {p}p",
            "Híbrido": f"Híbrido {p}p×{t}t"}[c]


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
        low = nome.lower()
        m = re.search(r"(\d+)\s*_?\s*(thread|proc)", low)
        if {"processos", "threads_por_processo"} <= set(d.columns):
            # CSV do programa híbrido: as colunas são a fonte da informação
            d["proc"] = d["processos"].astype(int)
            d["thr"] = d["threads_por_processo"].astype(int)
        elif m:
            # CSV não híbrido: vale o NOME do arquivo (ex.: ..._2processos.csv, ..._4threads.csv)
            n = int(m.group(1))
            if m.group(2) == "thread":
                d["proc"], d["thr"] = 1, n
            else:
                d["proc"], d["thr"] = n, 1
            col = [int(x) for x in sorted(d["threads"].astype(int).unique())]
            if col != [n]:
                print(f"  [aviso] {nome}: o nome indica {n}, mas a coluna 'threads' do CSV tem {col}. "
                      f"Usando {n} (nome). Se for MPI, isso costuma indicar que o mpirun não reconheceu "
                      f"o -np (cada processo rodou sozinho): refaça a execução, os tempos não refletem paralelismo.")
        else:
            d["proc"] = 1
            d["thr"] = d["threads"].astype(int)
        d["arquivo"] = nome
        frames.append(d)
        cfg = sorted({(int(p), int(t)) for p, t in zip(d.proc, d.thr)})
        print(f"  lido: {nome:58s} configs (proc,thr)={cfg}  ({len(d)} linhas)")
    if not frames:
        sys.exit("Nenhum CSV válido.")
    return pd.concat(frames, ignore_index=True)


print("Arquivos encontrados:")
df = carregar(args.pasta, args.padrao)
df["W"] = df["proc"] * df["thr"]
df["cat"] = [categoria(p, t) for p, t in zip(df.proc, df.thr)]
df["config"] = [rotulo(p, t) for p, t in zip(df.proc, df.thr)]
df.to_csv(os.path.join(SAIDA, "resultados_consolidados.csv"), index=False)

erros = (df["status"] != "OK").sum()
print(f"\nValidação: {len(df) - erros} OK, {erros} com ERRO")
if erros:
    print(df[df["status"] != "OK"][["config", "tipo_dado", "dimensao", "k_c"]].to_string(index=False))

ncpu = os.cpu_count() or 1
if df["W"].max() > ncpu:
    print(f"\n[atenção] há configurações com W={df['W'].max()} > {ncpu} CPUs desta máquina: "
          "oversubscription, resultados nesses pontos não mostram escalabilidade real.")

# ----------------------------------------------------------------------------
# 2. Melhor k_c por configuração e métricas
# ----------------------------------------------------------------------------
chave = ["tipo_dado", "dimensao", "proc", "thr"]
best = df.loc[df.groupby(chave)["tempo_paralelo_s"].idxmin()].copy()

base_t = {}
for (tp, dm), g in df.groupby(["tipo_dado", "dimensao"]):
    cand = [g["tempo_seq_s"].min()]
    if (g["W"] == 1).any():
        cand.append(g.loc[g["W"] == 1, "tempo_paralelo_s"].min())
    base_t[(tp, dm)] = float(np.nanmin(cand))
best["T_base"] = [base_t[(r.tipo_dado, r.dimensao)] for r in best.itertuples()]
best["speedup_abs"] = best["T_base"] / best["tempo_paralelo_s"]
best["eficiencia_%"] = 100 * best["speedup_abs"] / best["W"]
best["custo_nucleo_s"] = best["W"] * best["tempo_paralelo_s"]
best["custo_rel"] = best["custo_nucleo_s"] / best["T_base"]
best["gflops_por_unidade"] = best["gflops"] / best["W"]
best["_o"] = best["cat"].map(ORD)
best = best.sort_values(["tipo_dado", "dimensao", "W", "_o", "proc"]).reset_index(drop=True)

colunas = ["tipo_dado", "dimensao", "cat", "config", "proc", "thr", "W", "k_c", "tempo_paralelo_s",
           "gflops", "speedup_abs", "eficiencia_%", "custo_nucleo_s", "custo_rel",
           "gflops_por_unidade", "tempo_cblas_s", "gflops_cblas"]
best[colunas].round(4).to_csv(os.path.join(SAIDA, "resumo_melhor_kc.csv"), index=False)

# Resumo: melhor configuração de cada categoria
linhas = []
for (tp, dm), g in best.groupby(["tipo_dado", "dimensao"]):
    for c in CATS:
        s = g[g["cat"] == c]
        if s.empty:
            continue
        r = s.loc[s["speedup_abs"].idxmax()]
        linhas.append({"tipo": tp, "dimensao": dm, "categoria": c, "melhor_config": r["config"],
                       "tempo_s": r["tempo_paralelo_s"], "speedup": r["speedup_abs"],
                       "eficiencia_%": r["eficiencia_%"], "custo_rel": r["custo_rel"]})
resumo_cat = pd.DataFrame(linhas)
resumo_cat.round(3).to_csv(os.path.join(SAIDA, "resumo_por_categoria.csv"), index=False)
pd.set_option("display.width", 200)
print("\n=== Melhor configuração de cada categoria (por tipo e tamanho) ===")
print(resumo_cat.round(2).to_string(index=False))

tipos = sorted(best.tipo_dado.unique(), reverse=True)
dims = sorted(best.dimensao.unique())
Ws = sorted(best.W.unique())
base_rows = best[best["cat"] == "Base"]


def serie(tp, dm, cat):
    """Linha de uma categoria, começando pelo ponto base (1 unidade)."""
    s = best[(best.tipo_dado == tp) & (best.dimensao == dm) & (best.cat == cat)]
    b = base_rows[(base_rows.tipo_dado == tp) & (base_rows.dimensao == dm)]
    return pd.concat([b, s]).sort_values("W")


def fmt_x(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ws)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("unidades de execução W (processos × threads)")
    ax.grid(alpha=0.3)


def grade(metrica, ylabel, titulo, arquivo, ideal=None, ref=None):
    fig, axs = plt.subplots(len(tipos), len(dims), figsize=(4.6 * len(dims), 3.7 * len(tipos)),
                            squeeze=False)
    for i, tp in enumerate(tipos):
        for j, dm in enumerate(dims):
            ax = axs[i][j]
            for c in CATS:
                s = serie(tp, dm, c)
                if len(s) < 2 and c != "Híbrido":
                    continue
                if len(s) == 0:
                    continue
                ax.plot(s.W, s[metrica], marker=MARC[c], ls="-" if c != "Híbrido" else "none",
                        color=COR[c], label=c, ms=7)
                if c == "Híbrido":
                    for _, r in s[s.cat == "Híbrido"].iterrows():
                        ax.annotate(f"{int(r['proc'])}p×{int(r['thr'])}t", (r["W"], r[metrica]),
                                    textcoords="offset points", xytext=(4, 5), fontsize=7, color=COR[c])
            if ideal == "linear":
                ax.plot(Ws, Ws, "k--", lw=1, label="ideal")
            elif ideal == "cem":
                ax.axhline(100, color="k", ls="--", lw=1, label="ideal")
            if ref:
                v = base_rows[(base_rows.tipo_dado == tp) & (base_rows.dimensao == dm)][ref]
                if len(v):
                    ax.axhline(v.min(), color="gray", ls="-.", lw=1, label="CBLAS (1 unidade)")
            ax.set_title(f"{tp} - {dm}x{dm}")
            ax.set_ylabel(ylabel)
            fmt_x(ax)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(
                [h for h, l in zip(handles, labels) if l != "Híbrido"],
                [l for l in labels if l != "Híbrido"],
                fontsize=7
            )
    fig.suptitle(titulo, fontsize=14)
    fig.tight_layout()
    salvar(fig, arquivo)


print("\nGerando gráficos...")
grade("speedup_abs", "speedup (× o sequencial)", "Quanto mais unidades de execução, mais rápido? (speedup)",
      "01_speedup.png", ideal="linear")
grade("eficiencia_%", "eficiência (%)", "Quanto do ganho ideal se aproveita? (eficiência = speedup / W)",
      "02_eficiencia.png", ideal="cem")
grade("gflops", "GFLOPS", "Desempenho absoluto (GFLOPS) - linha cinza: CBLAS com 1 unidade",
      "03_gflops.png", ref="gflops_cblas")

# ----------------------------------------------------------------------------
# 3. Mapa de calor: todas as configurações x tamanhos
# ----------------------------------------------------------------------------
fig, axs = plt.subplots(1, len(tipos), figsize=(1.9 * len(dims) + 4.5, 0.55 * max(
    best.groupby("tipo_dado")[["proc", "thr"]].apply(lambda x: len(x.drop_duplicates())).max(), 4) + 2.5),
    squeeze=False, constrained_layout=True)
for i, tp in enumerate(tipos):
    ax = axs[0][i]
    sub = best[best.tipo_dado == tp]
    cfgs = (sub[["config", "cat", "W", "proc"]].drop_duplicates()
            .assign(_o=lambda x: x.cat.map(ORD)).sort_values(["W", "_o", "proc"]))
    M = np.full((len(cfgs), len(dims)), np.nan)
    S = np.full_like(M, np.nan)
    for a, c in enumerate(cfgs.config):
        for b, dm in enumerate(dims):
            r = sub[(sub.config == c) & (sub.dimensao == dm)]
            if len(r):
                M[a, b] = r["eficiencia_%"].iloc[0]
                S[a, b] = r["speedup_abs"].iloc[0]
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([f"{d}x{d}" for d in dims])
    ax.set_yticks(range(len(cfgs)))
    ax.set_yticklabels(cfgs.config)
    for lbl, c in zip(ax.get_yticklabels(), cfgs["cat"]):
        lbl.set_color(COR[c])
    for a in range(len(cfgs)):
        for b in range(len(dims)):
            if not np.isnan(S[a, b]):
                ax.text(b, a, f"{S[a, b]:.1f}×\n{M[a, b]:.0f}%", ha="center", va="center", fontsize=8)
    ax.set_title(f"{tp}: speedup (texto) e eficiência (cor)")
fig.colorbar(im, ax=axs.ravel().tolist(), label="eficiência (%)", shrink=0.8)
fig.suptitle("Todas as configurações: qual vale a pena?", fontsize=13)
salvar(fig, "04_mapa_configuracoes.png")

# ----------------------------------------------------------------------------
# 4. Custo x desempenho (barras), um gráfico por tamanho
# ----------------------------------------------------------------------------
for dm in dims:
    fig, axs = plt.subplots(len(tipos), 2, figsize=(14, 4.3 * len(tipos)), squeeze=False)
    for i, tp in enumerate(tipos):
        sub = best[(best.tipo_dado == tp) & (best.dimensao == dm)].sort_values(["W", "_o", "proc"])
        if sub.empty:
            continue
        x = np.arange(len(sub))
        cores = [COR[c] for c in sub["cat"]]
        # --- tempo (desempenho)
        ax = axs[i][0]
        ax.bar(x, sub["tempo_paralelo_s"], color=cores)
        for xi, (t, sp) in enumerate(zip(sub["tempo_paralelo_s"], sub["speedup_abs"])):
            ax.text(xi, t, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8)
        cb = base_rows[(base_rows.tipo_dado == tp) & (base_rows.dimensao == dm)]["tempo_cblas_s"]
        if len(cb):
            ax.axhline(cb.min(), color="gray", ls="-.", lw=1)
            ax.text(len(sub) - 0.5, cb.min(), " CBLAS 1 unid.", fontsize=7, color="gray", va="bottom", ha="right")
        ax.set_ylabel("tempo (s)  [menor é melhor]")
        ax.set_title(f"{tp} {dm}x{dm} - DESEMPENHO (número = speedup)")
        # --- custo
        ax2 = axs[i][1]
        ax2.bar(x, sub["custo_nucleo_s"], color=cores)
        for xi, (c_, e) in enumerate(zip(sub["custo_nucleo_s"], sub["eficiencia_%"])):
            ax2.text(xi, c_, f"{e:.0f}%", ha="center", va="bottom", fontsize=8)
        ax2.axhline(sub["T_base"].iloc[0], color="k", ls="--", lw=1)
        ax2.text(len(sub) - 0.5, sub["T_base"].iloc[0], " custo ideal (= T sequencial)", fontsize=7,
                 va="bottom", ha="right")
        ax2.set_ylabel("custo = W × tempo (núcleo·s)  [menor é melhor]")
        ax2.set_title(f"{tp} {dm}x{dm} - CUSTO (número = eficiência)")
        ws = sub["W"].tolist()
        for a_ in (ax, ax2):
            a_.set_xticks(x)
            a_.set_xticklabels(sub["config"], rotation=35, ha="right", fontsize=8)
            for k in range(1, len(ws)):
                if ws[k] != ws[k - 1]:
                    a_.axvline(k - 0.5, color="gray", ls=":", lw=0.8)
            a_.grid(axis="y", alpha=0.3)
    handles = [
    Patch(color=COR[c], label=c if c != "Base" else "Base (1 unidade)")
    for c in COR if c != "Híbrido"
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(f"Custo x desempenho - matriz {dm}x{dm} (linhas pontilhadas separam o mesmo W)", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    salvar(fig, f"05_custo_desempenho_{dm}.png")

# ----------------------------------------------------------------------------
# 5. Sensibilidade ao k_c (maior tamanho)
# ----------------------------------------------------------------------------
dm = max(dims)
fig, axs = plt.subplots(1, len(tipos), figsize=(6.5 * len(tipos), 4.6), squeeze=False)
for i, tp in enumerate(tipos):
    ax = axs[0][i]
    sub = df[(df.tipo_dado == tp) & (df.dimensao == dm)]
    for (p, t), g in sub.groupby(["proc", "thr"]):
        g = g.sort_values("k_c")
        c = categoria(p, t)
        ax.plot(g.k_c, g.tempo_paralelo_s, marker=MARC[c], color=COR[c], alpha=0.35 + 0.65 * (g.W.iloc[0] / sub.W.max()),
                label=rotulo(p, t), ms=5)
    ax.set_title(f"Sensibilidade ao k_c - {tp} - {dm}x{dm}")
    ax.set_xlabel("k_c"); ax.set_ylabel("tempo (s)")
    ax.set_xscale("log", base=2); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
salvar(fig, "06_sensibilidade_kc.png")

print(f"\nPronto. Arquivos em: {os.path.abspath(SAIDA)}")
if args.mostrar:
    plt.show()