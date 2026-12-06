"""Slide-sized, dark-theme figures for the results deck (Plaid palette).

Run:  python -m plaid_study.deck_figs      -> results/deck/*.png
Reads the same sweep as analysis.py; no new modelling.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import analysis as an
from .models import MODELS, MODEL_LABELS
from .hardware import GPU_COUNTS

OUT = os.path.join(an.RES, "deck")

BG = "#1b1c2a"         # surface-panel (figures sit on a panel on bg-page)
INK = "#d5dbe6"
INK_SUB = "#9093a4"
GRIDC = "#2c2d3a"
COL = {"A": "#7a8094", "B": "#4f7fc4", "C": "#a493e6", "D": "#cfe3fe"}
MK = {"A": "o", "B": "s", "C": "^", "D": "D"}
LS = {"A": "-", "B": "--", "C": "-.", "D": "-"}
LW = {"A": 2.2, "B": 2.2, "C": 2.2, "D": 3.0}
LAB = {"A": "A  Standard Rubin", "B": "B  2× HBM", "C": "C  Plaid package links", "D": "D  Full Plaid"}
BRIEF = ["llama3.1-70b", "llama3.1-405b", "deepseek-v3", "qwen3-235b-a22b"]
SHORT1 = {k: v.replace("\n", " ") for k, v in an.SHORT.items()}

plt.rcParams.update({
    "font.family": "Inter", "font.size": 18, "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.labelsize": 18, "axes.axisbelow": True, "text.color": INK,
    "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": INK_SUB, "axes.labelcolor": INK, "xtick.color": INK_SUB, "ytick.color": INK_SUB,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "medium", "axes.titlesize": 21, "axes.titlecolor": INK,
    "legend.frameon": False, "lines.markersize": 6, "savefig.dpi": 320,
})


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _legend(fig, keys="ABCD", y=-0.02):
    h = [plt.Line2D([], [], color=COL[k], marker=MK[k], ls=LS[k], lw=LW[k], label=LAB[k]) for k in keys]
    fig.legend(handles=h, loc="upper center", ncol=len(keys), bbox_to_anchor=(0.5, y), fontsize=18)


def _logfmt(ax, axis="y"):
    f = plt.FuncFormatter(lambda v, _: (f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}K" if v >= 1e3 else f"{v:g}"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_formatter(plt.NullFormatter())


def heat_tiers(df):
    """D vs A best-throughput multiple at each interactivity tier, all models."""
    imp = an.improvement_table(df)
    n = len(an.SLO_TIERS)
    cols = [(b, s) for b in ("bf16", "fp8") for s in an.SLO_TIERS]
    row = lambda mk, b: imp[(imp.model == mk) & (imp.bits == b)].iloc[0]
    M = np.array([[row(mk, b)[f"D_best_x_at_{s:.0f}"] for b, s in cols] for mk in MODELS])
    Dok = np.array([[np.isfinite(row(mk, b)[f"D_best_tok_s_at_{s:.0f}"]) for b, s in cols] for mk in MODELS])
    cmap = LinearSegmentedColormap.from_list("plaid", ["#213149", "#2f4f80", "#56769e", "#95b4df", "#cfe3fe"])
    fig, ax = plt.subplots(figsize=(3.4 + 2.0 * len(cols), 0.6 + 0.67 * len(MODELS)))
    shown = np.log(np.clip(np.nan_to_num(M, nan=1.0), 1, 16))
    shown[~np.isfinite(M) & Dok] = np.log(16)        # A cannot reach it: brightest
    ax.imshow(shown, cmap=cmap, aspect="auto", vmin=0, vmax=np.log(16))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                txt, dark = (f"{v:.1f}×" if v < 10 else f"{v:.0f}×"), v >= 3.0
            elif Dok[i, j]:
                txt, dark = "A can't\nreach", True
            else:
                txt, dark = "Neither\nreaches", False
            ax.text(j, i, txt, ha="center", va="center", fontsize=19 if np.isfinite(v) else 13,
                    color="#0a0f1f" if dark else INK, fontweight="medium")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{s:.0f}" for b, s in cols], fontsize=17)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=17)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(n - 0.5, color=BG, lw=6)
    ax.xaxis.tick_top()
    ax.text((n - 1) / 2, -1.25, "BF16 · min tok/s per user", ha="center", fontsize=17, color=INK_SUB)
    ax.text(n + (n - 1) / 2, -1.25, "FP8 · min tok/s per user", ha="center", fontsize=17, color=INK_SUB)
    _save(fig, "f1_heat_tiers")


def pareto(df, bits="fp8", models=BRIEF):
    d = an.at_n(df[(df.bits == bits) & (df.input_len == an.CTX_MAIN) & df.fits], an.N_MAIN)
    fig, axes = plt.subplots(1, len(models), figsize=(16, 5.2))
    for ax, mk in zip(axes, models):
        for lo, hi in (an.INDUSTRY_RANGE,):
            ax.axvspan(lo, hi, color="#232537", zorder=0)
        for ck in "ABCD":
            s = d[(d.model == mk) & (d.config == ck)]
            fr = an.pareto(list(zip(s.tok_s_user, s.tok_s_system)))
            if fr:
                x, y = zip(*fr)
                ax.plot(x, y, color=COL[ck], marker=MK[ck], ls=LS[ck], lw=LW[ck], ms=4)
        ax.axvline(an.SLO_TOK_S_USER, color=INK_SUB, lw=1, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); _logfmt(ax, "y"); _logfmt(ax, "x")
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("Output tok/s per user")
    axes[0].set_ylabel("Output tok/s, 72-GPU rack")
    _legend(fig, y=-0.03)
    fig.tight_layout()
    _save(fig, f"f2_pareto_{bits}")


def advantage(df, bits="fp8", models=BRIEF):
    d = an.at_n(df[(df.bits == bits) & (df.input_len == an.CTX_MAIN) & df.fits], an.N_MAIN)
    G = an.INTERACTIVITY_GRID
    fig, axes = plt.subplots(1, len(models), figsize=(16, 5.0))
    for ax, mk in zip(axes, models):
        m = d[d.model == mk]
        best = {ck: np.array([m[(m.config == ck) & (m.tok_s_user >= g)].tok_s_system.max() for g in G])
                for ck in "ABCD"}
        ax.axvspan(*an.INDUSTRY_RANGE, color="#232537", zorder=0)
        for ck in "BCD":
            r = best[ck] / best["A"]
            ok = np.isfinite(r)
            ax.plot(G[ok], r[ok], color=COL[ck], marker=MK[ck], ls=LS[ck], lw=LW[ck], ms=4)
        ax.axhline(1, color=INK_SUB, lw=1)
        ax.axvline(an.SLO_TOK_S_USER, color=INK_SUB, lw=1, ls=":")
        ax.set_xscale("log")
        last = G[np.isfinite(best["A"])].max()
        ticks = [t for t in (25, 50, 100, 200, 400, 800) if t <= last * 1.01]
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("Minimum output tok/s per user")
    axes[0].set_ylabel("Best rack throughput vs A")
    _legend(fig, keys="BCD", y=-0.03)
    fig.tight_layout()
    _save(fig, f"f3_advantage_{bits}")


BAR_NAME = {"llama3.1-70b": "Llama\n70B", "llama3.1-405b": "Llama\n405B",
            "deepseek-v3": "DS-V3", "qwen3-235b-a22b": "Qwen3\n235B", "kimi-k2": "Kimi\nK2",
            "gpt-oss-120b": "gpt-oss\n120B", "glm-4.5": "GLM\n4.5",
            "qwen3-coder-480b": "Qwen3\nCoder", "llama4-maverick": "Mav-\nerick",
            "kimi-k3.1-pro": "Kimi\nK3.1"}


def speedup_bars(df, bits="fp8"):
    imp = an.improvement_table(df)
    sub = imp[imp.bits == bits]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.0), sharey=True)
    for ax, key, title in ((axes[0], "TPOT_speedup", "Time per output token (decode)"),
                           (axes[1], "TTFT_speedup", "Time to first token (prefill)")):
        x = np.arange(len(sub)); w = 0.27
        for i, ck in enumerate("BCD"):
            v = sub[f"{ck}_{key}"].values
            bars = ax.bar(x + (i - 1) * w, v, w * 0.9, color=COL[ck], label=LAB[ck])
        ax.axhline(1, color=INK_SUB, lw=1, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([BAR_NAME[m] for m in sub.model], fontsize=14)
        ax.set_ylim(0, 1.1 * max(sub[f"{c}_{k}"].max() for c in "BCD"
                                 for k in ("TPOT_speedup", "TTFT_speedup")))
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_title(title)
    axes[0].set_ylabel(f"Speed-up vs A ({bits.upper()}, geomean)")
    _legend(fig, keys="BCD", y=-0.02)
    fig.tight_layout()
    _save(fig, f"f4_speedups_{bits}")


PARTS = [("compute", "Compute-bound ops", "#3d5f8f"), ("memory", "Memory-bound ops", "#6f93c4"),
         ("comm_intra", "Comm: on-package", "#cfe3fe"), ("comm_inter", "Comm: NVLink", "#d9a35f"),
         ("comm_overhead", "Comm: fixed start-up", "#8a8fa0")]


def breakdown(df, phase, bits="fp8", models=("llama3.1-405b", "deepseek-v3", "qwen3-235b-a22b", "llama4-maverick")):
    B, L = (64, an.CTX_MAIN) if phase == "dec" else (1, 32768)
    d = df[(df.bits == bits) & (df.batch == B) & (df.input_len == L)]
    fig, axes = plt.subplots(1, len(models), figsize=(16, 5.0))
    for ax, mk in zip(axes, models):
        s = an.strat(d[d.model == mk], an.REF[mk])
        bottom = np.zeros(4)
        for key, lab, c in PARTS:
            v = np.array([s[s.config == ck].iloc[0][f"{phase}_{key}_ms"] for ck in "ABCD"])
            ax.bar(list("ABCD"), v, bottom=bottom, color=c, label=lab, width=0.64, edgecolor=BG, linewidth=1.2)
            bottom += v
        for i, t in enumerate(bottom):
            ax.text(i, t, f"{t:.1f}" if t < 100 else f"{t:.0f}", ha="center", va="bottom", fontsize=15, color=INK)
        ax.margins(y=0.1)
        t, e, pp = an.REF[mk]
        ax.set_title(f"{SHORT1[mk]}\n", fontsize=19)
        ax.text(0.5, 1.02, f"TP{t}·EP{e}·PP{pp}", transform=ax.transAxes, ha="center", fontsize=15, color=INK_SUB)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Decode step (ms)" if phase == "dec" else "Prefill, 32K prompt (ms)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.0), fontsize=16)
    fig.tight_layout()
    _save(fig, f"f5_breakdown_{phase}_{bits}")


def scaling(df, bits="fp8", models=BRIEF):
    base = df[(df.bits == bits) & (df.input_len == an.CTX_MAIN) & df.fits & (df.tok_s_user >= an.SLO_TOK_S_USER)]
    fig, axes = plt.subplots(1, len(models), figsize=(16, 5.0))
    for ax, mk in zip(axes, models):
        for ck in "ABCD":
            xs, ys = [], []
            for n in GPU_COUNTS:
                s = an.at_n(base[(base.model == mk) & (base.config == ck)], n)
                if len(s):
                    xs.append(n); ys.append(s.tok_s_system.max())
            ax.plot(xs, ys, color=COL[ck], marker=MK[ck], ls=LS[ck], lw=LW[ck])
        ax.set_xscale("log", base=2); ax.set_xticks(GPU_COUNTS); ax.set_xticklabels(GPU_COUNTS)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_yscale("log"); _logfmt(ax)
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("GPUs")
    axes[0].set_ylabel(f"Best tok/s at ≥{an.SLO_TOK_S_USER:.0f} tok/s/user")
    _legend(fig, y=-0.03)
    fig.tight_layout()
    _save(fig, f"f6_scaling_{bits}")


def main():
    df = an.load()
    heat_tiers(df)
    pareto(df)
    advantage(df)
    speedup_bars(df)
    breakdown(df, "pre")
    breakdown(df, "dec")
    scaling(df)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
