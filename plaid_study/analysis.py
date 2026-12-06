"""Turn the raw sweep into tables and plots.

Run:  python -m plaid_study.analysis
Outputs in plaid_study/results/{tables,plots}/.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .hardware import GPU_COUNTS, CONFIGS
from .models import MODELS, MODEL_LABELS

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables")
PLT = os.path.join(RES, "plots")

# Reference ("identical parallelism") strategies: TP confined to one Plaid
# package (TP=4); replica sizes divide 72 so the rack is fully used.
REF = {
    "llama3.1-70b": (4, 1, 1),
    "llama3.1-405b": (4, 1, 2),
    "deepseek-v3": (4, 2, 1),
    "qwen3-235b-a22b": (4, 2, 1),
    "kimi-k2": (4, 2, 3),            # 2 TB of BF16 weights: 24 GPUs leaves KV room on A
    "gpt-oss-120b": (4, 1, 1),
    "glm-4.5": (4, 2, 1),
    "qwen3-coder-480b": (4, 2, 1),
    "llama4-maverick": (4, 2, 1),
    "kimi-k3.1-pro": (4, 2, 3),      # 5.6 TB of BF16 weights: 24 GPUs (6.9 TB on A)
}
# TP spanning two packages, for the TP-placement comparison.
REF_TP8 = {
    "llama3.1-70b": (8, 1, 1),
    "llama3.1-405b": (8, 1, 1),
    "deepseek-v3": (8, 1, 1),
    "qwen3-235b-a22b": (8, 1, 1),
    "kimi-k2": (8, 1, 3),
    "gpt-oss-120b": (8, 1, 1),
    "glm-4.5": (8, 1, 1),
    "qwen3-coder-480b": (8, 1, 1),
    "llama4-maverick": (8, 1, 1),
    "kimi-k3.1-pro": (8, 1, 3),
}
N_MAIN = 72
CTX_MAIN = 8192
# Interactivity (output tok/s per user) targets, from current industry
# benchmarks (see README "Interactivity targets"):
#   50  - chat floor (InferenceMAX v1 headline point; ~2x MLPerf interactive)
#   100 - primary: reasoning / agentic serving (InferenceX GB300 frontier
#         points ~90-120; NVIDIA's 100 tok/s/user headline)
#   200 - premium agentic coding (Vera Rubin-era AgentX points 160-200+)
#   400 - stretch: beyond today's GPU serving norms (plain decode, no
#         speculative decoding); shows which systems can reach it at all
SLO_TIERS = (50.0, 100.0, 200.0, 400.0)
INDUSTRY_RANGE = (50.0, 200.0)   # shaded band in plots: current industry practice
SLO_TOK_S_USER = 100.0       # primary target for "best achievable" numbers

# Validated categorical palette (slots 1-4, fixed order) + secondary encoding.
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}
STYLES = {"A": "-", "B": "--", "C": "-.", "D": "-"}
LABELS = {k: c.label for k, c in CONFIGS.items()}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 160,
    "axes.titleweight": "bold", "axes.titlesize": 10,
})


def load():
    df = pd.read_csv(os.path.join(RES, "raw", os.environ.get("PLAID_SWEEP", "sweep_replica.csv.gz")))
    if "error" in df:
        df = df[df["error"].isna()].copy()
    return df


def at_n(df, n):
    """Scale replica rows to an n-GPU system (data-parallel replicas)."""
    d = df[df["replica_gpus"] <= n].copy()
    d["n_gpus"] = n
    d["dp"] = n // d["replica_gpus"]
    d["tok_s_system"] = d["dp"] * d["batch"] / (d["tpot_ms"] / 1e3)
    d["tok_s_gpu"] = d["tok_s_system"] / n
    d["prefill_tok_s_system"] = d["dp"] * d["batch"] * d["input_len"] / (d["ttft_ms"] / 1e3)
    return d


def strat(d, s):
    t, e, pp = s
    return d[(d.tp == t) & (d.ep == e) & (d.pp == pp)]


SHORT = {"llama3.1-70b": "Llama\n70B", "llama3.1-405b": "Llama\n405B",
         "deepseek-v3": "DeepSeek\nV3", "qwen3-235b-a22b": "Qwen3\n235B",
         "kimi-k2": "Kimi\nK2", "gpt-oss-120b": "gpt-oss\n120B", "glm-4.5": "GLM\n4.5",
         "qwen3-coder-480b": "Qwen3\nCoder", "llama4-maverick": "Llama4\nMaverick",
         "kimi-k3.1-pro": "Kimi\nK3.1 Pro"}


def _fmt_ctx(x):
    return f"{int(x/1024)}K"


def _direct_label(ax, x, y, ck):
    if len(x):
        dy = {"A": -5, "B": 5, "C": -5, "D": 5}[ck]
        dx = {"A": 4, "B": 4, "C": 13, "D": 13}[ck]
        ax.annotate(ck, (x[-1], y[-1]), xytext=(dx, dy), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center", fontweight="bold")


NCOL = 3
NROW = -(-len(MODELS) // NCOL)


def _grid_fig(title):
    fig, axes = plt.subplots(NROW, NCOL, figsize=(13.5, 3.5 * NROW + 0.6))
    fig.suptitle(title, fontsize=11, fontweight="bold", color=TEXT, x=0.01, ha="left")
    axes = axes.ravel()
    for ax in axes[len(MODELS):]:
        ax.set_visible(False)
    return fig, axes


def _legend(fig):
    h = [plt.Line2D([], [], color=COLORS[k], marker=MARKERS[k], ls=STYLES[k], label=LABELS[k])
         for k in "ABCD"]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))


def _save(fig, name):
    os.makedirs(PLT, exist_ok=True)
    fig.savefig(os.path.join(PLT, name + ".png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pareto(points):
    """Upper-right frontier of (x=tok/s/user, y=tok/s/system)."""
    pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    out, best = [], -1
    for x, y in pts:
        if y > best:
            out.append((x, y)); best = y
    return sorted(out)


# --------------------------------------------------------------------------
def fig_pareto(df, bits, tables):
    d = at_n(df[(df.bits == bits) & (df.input_len == CTX_MAIN) & df.fits], N_MAIN)
    fig, axes = _grid_fig(f"Aggregate throughput vs. per-user speed  ·  {N_MAIN} GPUs, "
                          f"{_fmt_ctx(CTX_MAIN)} in / 1K out, {bits.upper()}, best over all parallelism and batch")
    rows = []
    for ax, mk in zip(axes, MODELS):
        for ck in "ABCD":
            s = d[(d.model == mk) & (d.config == ck)]
            fr = pareto(list(zip(s.tok_s_user, s.tok_s_system)))
            if not fr:
                continue
            x, y = zip(*fr)
            ax.plot(x, y, color=COLORS[ck], marker=MARKERS[ck], ls=STYLES[ck], ms=3)
            _direct_label(ax, x, y, ck)
            for xi, yi in fr:
                rows.append(dict(model=mk, bits=bits, config=ck, tok_s_user=xi, tok_s_system=yi))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("Output tokens/s per user")
        ax.set_ylabel("Output tokens/s, whole system")
    _legend(fig); _save(fig, f"01_throughput_vs_user_speed_{bits}")
    tables[f"pareto_{bits}"] = pd.DataFrame(rows)


def _ref_line_fig(df, bits, xcol, ycol, fixed, title, xlabel, ylabel, name, tables,
                  logx=True, logy=False, n=N_MAIN, xfmt=None):
    d = at_n(df[df.bits == bits], n)
    fig, axes = _grid_fig(title)
    rows = []
    for ax, mk in zip(axes, MODELS):
        s0 = strat(d[d.model == mk], REF[mk])
        for k, v in fixed.items():
            s0 = s0[s0[k] == v]
        for ck in "ABCD":
            s = s0[(s0.config == ck) & s0.fits].sort_values(xcol)
            ax.plot(s[xcol], s[ycol], color=COLORS[ck], marker=MARKERS[ck], ls=STYLES[ck])
            _direct_label(ax, list(s[xcol]), list(s[ycol]), ck)
            for _, r in s0[s0.config == ck].iterrows():
                rows.append(dict(model=mk, bits=bits, config=ck, x=r[xcol],
                                 y=r[ycol] if r.fits else np.nan, fits=r.fits))
        t, e, pp = REF[mk]
        ax.set_title(f"{MODEL_LABELS[mk]}  (TP{t}·EP{e}·PP{pp})")
        if logx: ax.set_xscale("log", base=2)
        if logy: ax.set_yscale("log")
        if xfmt: ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: xfmt(v)))
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    _legend(fig); _save(fig, name)
    tables[name] = pd.DataFrame(rows).rename(columns={"x": xcol, "y": ycol})


def fig_gpu_scaling(df, bits, tables):
    fig, axes = _grid_fig(f"Best throughput per GPU count  ·  {_fmt_ctx(CTX_MAIN)} in / 1K out, "
                          f"{bits.upper()}, ≥{SLO_TOK_S_USER:.0f} tok/s/user, best parallelism & batch")
    rows = []
    base = df[(df.bits == bits) & (df.input_len == CTX_MAIN) & df.fits &
              (df.tok_s_user >= SLO_TOK_S_USER)]
    for ax, mk in zip(axes, MODELS):
        for ck in "ABCD":
            xs, ys = [], []
            for n in GPU_COUNTS:
                s = at_n(base[(base.model == mk) & (base.config == ck)], n)
                if len(s):
                    best = s.loc[s.tok_s_system.idxmax()]
                    xs.append(n); ys.append(best.tok_s_system)
                    rows.append(dict(model=mk, bits=bits, config=ck, n_gpus=n,
                                     tok_s_system=best.tok_s_system, tok_s_gpu=best.tok_s_gpu,
                                     tok_s_user=best.tok_s_user, batch=best.batch,
                                     tp=best.tp, ep=best.ep, pp=best.pp, dp=best.dp))
                else:
                    rows.append(dict(model=mk, bits=bits, config=ck, n_gpus=n, tok_s_system=np.nan))
            ax.plot(xs, ys, color=COLORS[ck], marker=MARKERS[ck], ls=STYLES[ck])
            _direct_label(ax, xs, ys, ck)
        ax.set_xscale("log", base=2); ax.set_xticks(GPU_COUNTS); ax.set_xticklabels(GPU_COUNTS)
        ax.set_yscale("log")
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("GPUs"); ax.set_ylabel("Output tokens/s, whole system")
    _legend(fig); _save(fig, f"06_scaling_vs_gpu_count_{bits}")
    tables[f"gpu_scaling_{bits}"] = pd.DataFrame(rows)


BREAKDOWN_PARTS = [("compute", "Compute-bound ops", "#6a4ce2"),
                   ("memory", "Memory-bound ops", "#00b894"),
                   ("comm_intra", "Comm: on-package", "#f2a600"),
                   ("comm_inter", "Comm: NVLink", "#257de0"),
                   ("comm_overhead", "Comm: fixed start-up", "#ec4647")]
BREAKDOWN_POINTS = {"dec": (64, CTX_MAIN, "decode step (batch 64, %s ctx)" % _fmt_ctx(CTX_MAIN),
                            "Decode step (ms)", "07a_runtime_breakdown_decode"),
                    "pre": (1, 32768, "prefill (batch 1, 32K prompt)",
                            "Prefill, one micro-batch (ms)", "07b_runtime_breakdown_prefill")}


def fig_breakdown(df, bits, tables):
    d = df[df.bits == bits]
    rows = []
    for phase, (B, L, what, ylab, fname) in BREAKDOWN_POINTS.items():
        fig, axes = plt.subplots(NROW, NCOL, figsize=(12, 3.1 * NROW + 0.6))
        fig.suptitle(f"Where the time goes  ·  {bits.upper()}, reference parallelism  ·  {what}",
                     fontsize=11, fontweight="bold", color=TEXT, x=0.01, ha="left")
        axes = axes.ravel()
        for ax in axes[len(MODELS):]:
            ax.set_visible(False)
        for i_m, (ax, mk) in enumerate(zip(axes, MODELS)):
            s = strat(d[(d.model == mk) & (d.batch == B) & (d.input_len == L)], REF[mk])
            bottom = np.zeros(4)
            for key, lab, colr in BREAKDOWN_PARTS:
                vals = []
                for ck in "ABCD":
                    r = s[s.config == ck].iloc[0]
                    v = r[f"{phase}_{key}_ms"]
                    vals.append(v)
                    rows.append(dict(model=mk, bits=bits, phase=phase, config=ck, part=key, ms=v,
                                     fits=r.fits))
                ax.bar(list("ABCD"), vals, bottom=bottom, color=colr, label=lab,
                       edgecolor="white", linewidth=1.2, width=0.62)
                bottom += np.array(vals)
            for i, tot in enumerate(bottom):
                ax.text(i, tot, f"{tot:.1f}" if tot < 100 else f"{tot:.0f}", ha="center",
                        va="bottom", fontsize=7.5, color=TEXT)
            t, e, pp = REF[mk]
            ax.set_title(f"{MODEL_LABELS[mk]}  (TP{t}·EP{e}·PP{pp})")
            ax.set_ylabel(ylab if i_m % NCOL == 0 else "")
            ax.grid(axis="x", visible=False)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.035, 1, 0.97))
        _save(fig, f"{fname}_{bits}")
    tables[f"breakdown_{bits}"] = pd.DataFrame(rows)


def improvement_table(df):
    """Geomean speed-ups vs A over reference-parallelism points that fit on A."""
    out = []
    for bits in sorted(df.bits.unique()):
        d = at_n(df[df.bits == bits], N_MAIN)
        for mk in MODELS:
            s = strat(d[d.model == mk], REF[mk])
            a = s[s.config == "A"].set_index(["batch", "input_len"])
            ok = a[a.fits].index
            row = dict(model=mk, bits=bits, points=len(ok))
            for ck in "BCD":
                c = s[s.config == ck].set_index(["batch", "input_len"]).loc[ok]
                row[f"{ck}_TPOT_speedup"] = float(np.exp(np.mean(np.log(a.loc[ok].tpot_ms / c.tpot_ms))))
                row[f"{ck}_TTFT_speedup"] = float(np.exp(np.mean(np.log(a.loc[ok].ttft_ms / c.ttft_ms))))
            # best achievable throughput at each interactivity target, any parallelism/batch
            for slo in SLO_TIERS:
                b = d[(d.model == mk) & (d.input_len == CTX_MAIN) & d.fits & (d.tok_s_user >= slo)]
                best = b.groupby("config").tok_s_system.max()
                for ck in "ABCD":
                    row[f"{ck}_best_tok_s_at_{slo:.0f}"] = float(best.get(ck, np.nan))
                for ck in "BCD":
                    a_ = row[f"A_best_tok_s_at_{slo:.0f}"]
                    row[f"{ck}_best_x_at_{slo:.0f}"] = (row[f"{ck}_best_tok_s_at_{slo:.0f}"] / a_
                                                       if a_ > 0 else np.nan)
            for ck in "BCD":
                row[f"{ck}_best_x"] = row[f"{ck}_best_x_at_{SLO_TOK_S_USER:.0f}"]
            # max per-user speed achievable (lowest TPOT), 8K ctx
            u = d[(d.model == mk) & (d.input_len == CTX_MAIN) & d.fits].groupby("config").tok_s_user.max()
            for ck in "ABCD":
                row[f"{ck}_max_tok_s_user"] = float(u.get(ck, np.nan))
            out.append(row)
    return pd.DataFrame(out)


def _fmt_x(v):
    return f"{v:.2f}×" if v < 10 else f"{v:.0f}×"


def fig_improvement(imp):
    fig, axes = plt.subplots(3, 2, figsize=(15, 10.5))
    fig.suptitle(f"Improvement over A (Standard Rubin), × faster / × more  ·  {N_MAIN} GPUs  ·  A = 1.0×",
                 fontsize=11, fontweight="bold", color=TEXT, x=0.01, ha="left")
    metrics = [("TPOT_speedup", "Time-per-output-token speed-up (geomean, ref. parallelism)"),
               ("TTFT_speedup", "Time-to-first-token speed-up (geomean, ref. parallelism)"),
               ("best_x", f"Best system throughput at ≥{SLO_TOK_S_USER:.0f} tok/s/user, "
                          f"{_fmt_ctx(CTX_MAIN)} ctx, any parallelism")]
    for r, bits in enumerate(["bf16", "fp8"]):
        sub = imp[imp.bits == bits]
        for c, (key, title) in enumerate(metrics):
            ax = axes[c, r]
            x = np.arange(len(sub))
            w = 0.26
            for i, ck in enumerate("BCD"):
                vals = list(sub[f"{ck}_{key}"])
                bars = ax.bar(x + (i - 1) * w, vals, w * 0.92, color=COLORS[ck], label=LABELS[ck])
                for b, v in zip(bars, vals):
                    if np.isfinite(v):
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}" if v < 3 else f"{v:.1f}",
                                ha="center", va="bottom", fontsize=5.8, color=TEXT)
                    else:
                        ax.text(b.get_x() + b.get_width() / 2, 0.02, "A n/a", rotation=90,
                                ha="center", va="bottom", fontsize=6, color=TEXT2)
            ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in sub.model], fontsize=7.5)
            ax.margins(y=0.12)
            ax.axhline(1.0, color=TEXT2, lw=0.9, ls=":")
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
            ax.set_ylabel("× vs A")
            ax.set_title(f"{title}\n{bits.upper()}", fontsize=8.5)
            ax.grid(axis="x", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _save(fig, "08_relative_improvement")


INTERACTIVITY_GRID = np.array([25, 35, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1100, 1600, 2200, 3200])


def ok_any(best):
    return np.isfinite(np.array(best["A"], dtype=float)) | np.isfinite(np.array(best["D"], dtype=float))


def fig_advantage_vs_interactivity(df, bits, tables):
    """B/C/D throughput advantage over A as the per-user speed target rises."""
    d = at_n(df[(df.bits == bits) & (df.input_len == CTX_MAIN) & df.fits], N_MAIN)
    fig, axes = _grid_fig(f"Throughput advantage over A vs. interactivity target  ·  {N_MAIN} GPUs, "
                          f"{_fmt_ctx(CTX_MAIN)} in / 1K out, {bits.upper()}, best parallelism & batch per target  ·  "
                          f"shaded: industry range {INDUSTRY_RANGE[0]:.0f}–{INDUSTRY_RANGE[1]:.0f} tok/s/user")
    rows = []
    for ax, mk in zip(axes, MODELS):
        m = d[d.model == mk]
        best = {ck: [m[(m.config == ck) & (m.tok_s_user >= g)].tok_s_system.max() for g in INTERACTIVITY_GRID]
                for ck in "ABCD"}
        for ck in "BCD":
            ratio = np.array(best[ck]) / np.array(best["A"])
            ok = np.isfinite(ratio)
            ax.plot(INTERACTIVITY_GRID[ok], ratio[ok], color=COLORS[ck], marker=MARKERS[ck], ls=STYLES[ck], ms=3)
            _direct_label(ax, INTERACTIVITY_GRID[ok], ratio[ok], ck)
        for i, g in enumerate(INTERACTIVITY_GRID):
            rows.append(dict(model=mk, bits=bits, min_tok_s_user=g,
                             **{f"{ck}_best_tok_s": best[ck][i] for ck in "ABCD"},
                             **{f"{ck}_x_vs_A": best[ck][i] / best["A"][i] for ck in "BCD"}))
        a_max = m[m.config == "A"].tok_s_user.max()
        ax.axvspan(*INDUSTRY_RANGE, color="#f0f0f0", zorder=0)
        ax.axvline(SLO_TOK_S_USER, color=TEXT2, lw=0.8, ls="--")
        ax.text(SLO_TOK_S_USER, 0.90, f" {SLO_TOK_S_USER:.0f}", transform=ax.get_xaxis_transform(),
                color=TEXT2, fontsize=7, va="bottom", ha="left")
        ax.axvline(a_max, color=COLORS["A"], lw=0.8, ls=":")
        ax.text(a_max, 0.12, "A max ", transform=ax.get_xaxis_transform(), color=TEXT2, fontsize=7,
                va="bottom", ha="right")
        ax.axhline(1.0, color=TEXT2, lw=0.8)
        ax.set_xscale("log")
        ticks = [t for t in (25, 50, 100, 200, 400, 800, 1600, 3200) if t <= INTERACTIVITY_GRID[ok_any(best)].max() * 1.01]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
        ax.set_title(MODEL_LABELS[mk]); ax.set_xlabel("Minimum output tokens/s per user")
        ax.set_ylabel("Best throughput, × vs A")
    _legend(fig); _save(fig, f"09_advantage_vs_interactivity_{bits}")
    tables[f"advantage_vs_interactivity_{bits}"] = pd.DataFrame(rows)


def slo_tier_table(df):
    """Best rack throughput and the configuration that achieves it at each interactivity tier."""
    rows = []
    for bits in sorted(df.bits.unique()):
        d = at_n(df[(df.bits == bits) & (df.input_len == CTX_MAIN) & df.fits], N_MAIN)
        for mk in MODELS:
            for slo in SLO_TIERS:
                a_best = None
                for ck in "ABCD":
                    s = d[(d.model == mk) & (d.config == ck) & (d.tok_s_user >= slo)]
                    if not len(s):
                        rows.append(dict(model=mk, bits=bits, min_tok_s_user=slo, config=ck,
                                         reachable=False))
                        continue
                    r = s.loc[s.tok_s_system.idxmax()]
                    if ck == "A":
                        a_best = r.tok_s_system
                    rows.append(dict(model=mk, bits=bits, min_tok_s_user=slo, config=ck, reachable=True,
                                     tok_s_system=r.tok_s_system, tok_s_gpu=r.tok_s_gpu,
                                     tok_s_user=r.tok_s_user, tp=r.tp, ep=r.ep, pp=r.pp, dp=r.dp,
                                     batch=r.batch, x_vs_A=(r.tok_s_system / a_best) if a_best else np.nan))
    return pd.DataFrame(rows)


def capacity_table(df):
    rows = []
    for bits in sorted(df.bits.unique()):
        for mk in MODELS:
            s = strat(df[(df.bits == bits) & (df.model == mk)], REF[mk])
            for ck in "ABCD":
                c = s[s.config == ck]
                r1 = c[(c.batch == 1) & (c.input_len == CTX_MAIN)].iloc[0]
                row = dict(model=mk, bits=bits, config=ck, tp=r1.tp, ep=r1.ep, pp=r1.pp,
                           weights_gb_per_gpu=r1.weights_gb,
                           max_context_batch1=r1.max_context)
                for L in (8192, 32768, 131072):
                    row[f"max_batch_{_fmt_ctx(L)}"] = int(c[(c.batch == 1) & (c.input_len == L)].iloc[0].max_batch)
                rows.append(row)
    return pd.DataFrame(rows)


def tp_placement_table(df):
    """TP confined to one package (TP4) vs. spanning two (TP8), same batch."""
    rows = []
    d = at_n(df[(df.input_len == CTX_MAIN)], N_MAIN)
    for bits in sorted(df.bits.unique()):
        for mk in MODELS:
            for name, s in (("TP4 (in package)", REF[mk]), ("TP8 (2 packages)", REF_TP8[mk])):
                x = strat(d[(d.bits == bits) & (d.model == mk) & (d.batch == 32)], s)
                for ck in "ABCD":
                    r = x[x.config == ck]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    rows.append(dict(model=mk, bits=bits, placement=name, tp=r.tp, ep=r.ep, pp=r.pp,
                                     config=ck, fits=r.fits, ttft_ms=r.ttft_ms, tpot_ms=r.tpot_ms,
                                     tok_s_user=r.tok_s_user, tok_s_system=r.tok_s_system,
                                     dec_comm_ms=r.dec_comm_ms, pre_comm_ms=r.pre_comm_ms))
    return pd.DataFrame(rows)


def representative_table(df):
    """Full metric set at a few representative points (reference parallelism, 72 GPUs)."""
    cols = ["model", "bits", "config", "tp", "ep", "pp", "dp", "batch", "input_len", "fits",
            "ttft_ms", "tpot_ms", "tok_s_user", "tok_s_system", "tok_s_gpu",
            "prefill_mfu", "decode_mfu", "prefill_hbm_util", "decode_hbm_util",
            "weights_gb", "kv_gb", "footprint_gb", "footprint_frac", "max_batch", "max_context",
            "dec_compute_ms", "dec_memory_ms", "dec_comm_ms", "dec_comm_intra_ms", "dec_comm_inter_ms",
            "dec_comm_overhead_ms", "dec_intra_MB", "dec_inter_MB",
            "pre_compute_ms", "pre_memory_ms", "pre_comm_ms", "pre_comm_intra_ms", "pre_comm_inter_ms",
            "pre_comm_overhead_ms", "pre_intra_MB", "pre_inter_MB"]
    d = at_n(df, N_MAIN)
    sel = []
    for mk in MODELS:
        s = strat(d[d.model == mk], REF[mk])
        sel.append(s[s.batch.isin([1, 32, 128]) & s.input_len.isin([4096, 32768, 131072])])
    t = pd.concat(sel)[cols].copy()
    base = t[t.config == "A"].set_index(["model", "bits", "batch", "input_len"])
    for m in ("ttft_ms", "tpot_ms"):
        t[f"{m.replace('_ms', '')}_speedup_x_vs_A"] = [
            base.loc[(r.model, r.bits, r.batch, r.input_len), m] / getattr(r, m)
            for r in t.itertuples()]
    t["tok_s_system_x_vs_A"] = [
        r.tok_s_system / base.loc[(r.model, r.bits, r.batch, r.input_len), "tok_s_system"]
        for r in t.itertuples()]
    return t


OVERHEAD_SCENARIOS = (            # (label, package us, switch us); None = GenZ uniform 5 us
    ("GenZ uniform 5 us (previous)", None, None),
    ("baseline 1/5 us", 1.0, 5.0),
    ("tuned 1/1 us", 1.0, 1.0),
    ("zero", 0.0, 0.0),
)


def sensitivity_table():
    """Re-evaluate reference points under other collective start-up costs."""
    from . import hardware as hw
    from .engine import evaluate
    orig = hw.PKG_COLLECTIVE_OVERHEAD_US, hw.SWITCH_COLLECTIVE_OVERHEAD_US
    rows = []
    try:
        for label, o_pk, o_sw in OVERHEAD_SCENARIOS:
            hw.COLLECTIVE_OVERHEAD_UNIFORM = o_pk is None
            if o_pk is not None:
                hw.PKG_COLLECTIVE_OVERHEAD_US, hw.SWITCH_COLLECTIVE_OVERHEAD_US = o_pk, o_sw
            for mk in MODELS:
                t, e, pp = REF[mk]
                for B in (1, 64):
                    r = evaluate(mk, "fp8", B, CTX_MAIN, 1024, t, e, pp)
                    for ck in "ABCD":
                        rows.append(dict(scenario=label, pkg_overhead_us=o_pk,
                                         switch_overhead_us=o_sw, model=mk, bits="fp8", batch=B,
                                         input_len=CTX_MAIN, config=ck,
                                         tpot_ms=r[ck]["tpot_ms"], ttft_ms=r[ck]["ttft_ms"],
                                         tpot_speedup_vs_A=r["A"]["tpot_ms"] / r[ck]["tpot_ms"],
                                         ttft_speedup_vs_A=r["A"]["ttft_ms"] / r[ck]["ttft_ms"]))
    finally:
        hw.PKG_COLLECTIVE_OVERHEAD_US, hw.SWITCH_COLLECTIVE_OVERHEAD_US = orig
        hw.COLLECTIVE_OVERHEAD_UNIFORM = False
    return pd.DataFrame(rows)


def sensitivity_onchip():
    """Prefill/decode with GenZ's 18 TB/s on-chip default vs. unconstrained SRAM."""
    from . import hardware as hw
    from .engine import evaluate, _roofline
    rows = []
    try:
        for label, bw in (("GenZ default 18 TB/s", None), ("unconstrained (1 PB/s)", 1e6)):
            hw.ONCHIP_BW_GBPS = bw
            _roofline.cache_clear()
            for mk in MODELS:
                t, e, pp = REF[mk]
                for B, L in ((1, 32768), (1, 131072), (64, CTX_MAIN)):
                    r = evaluate(mk, "fp8", B, L, 1024, t, e, pp)
                    for ck in "ABCD":
                        rows.append(dict(onchip_bw=label, model=mk, bits="fp8", batch=B, input_len=L,
                                         config=ck, ttft_ms=r[ck]["ttft_ms"], tpot_ms=r[ck]["tpot_ms"],
                                         ttft_speedup_vs_A=r["A"]["ttft_ms"] / r[ck]["ttft_ms"],
                                         tpot_speedup_vs_A=r["A"]["tpot_ms"] / r[ck]["tpot_ms"]))
    finally:
        hw.ONCHIP_BW_GBPS = None
        _roofline.cache_clear()
    return pd.DataFrame(rows)


def main():
    os.makedirs(TAB, exist_ok=True)
    df = load()
    tables = {}
    for bits in ("bf16", "fp8"):
        fig_pareto(df, bits, tables)
        _ref_line_fig(df, bits, "batch", "tok_s_system", {"input_len": CTX_MAIN},
                      f"Aggregate throughput vs. batch  ·  reference parallelism, {N_MAIN} GPUs, "
                      f"{_fmt_ctx(CTX_MAIN)} in / 1K out, {bits.upper()} (batch is per model replica)",
                      "Batch per replica", "Output tokens/s, whole system",
                      f"02_throughput_vs_batch_{bits}", tables, logy=True)
        _ref_line_fig(df, bits, "input_len", "tok_s_user", {"batch": 16},
                      f"Per-user speed vs. context  ·  reference parallelism, batch 16, 1K out, {bits.upper()}",
                      "Input context (tokens)", "Output tokens/s per user",
                      f"03_user_speed_vs_context_{bits}", tables, xfmt=_fmt_ctx)
        _ref_line_fig(df, bits, "input_len", "ttft_ms", {"batch": 1},
                      f"Time to first token vs. context  ·  reference parallelism, batch 1, {bits.upper()}",
                      "Input context (tokens)", "TTFT (ms)",
                      f"04_ttft_vs_context_{bits}", tables, logy=True, xfmt=_fmt_ctx)
        _ref_line_fig(df, bits, "batch", "tpot_ms", {"input_len": CTX_MAIN},
                      f"Time per output token vs. batch  ·  reference parallelism, {_fmt_ctx(CTX_MAIN)} in, {bits.upper()}",
                      "Batch per replica", "TPOT (ms)",
                      f"05_tpot_vs_batch_{bits}", tables)
        fig_gpu_scaling(df, bits, tables)
        fig_breakdown(df, bits, tables)
        fig_advantage_vs_interactivity(df, bits, tables)
    tables["slo_tiers"] = slo_tier_table(df)
    imp = improvement_table(df)
    fig_improvement(imp)
    tables["improvement_summary"] = imp
    tables["capacity"] = capacity_table(df)
    tables["tp_placement"] = tp_placement_table(df)
    tables["representative_points"] = representative_table(df)
    tables["sensitivity_collective_overhead"] = sensitivity_table()
    tables["sensitivity_onchip_bw"] = sensitivity_onchip()
    for k, v in tables.items():
        v.to_csv(os.path.join(TAB, f"{k}.csv"), index=False)
    print("tables:", sorted(tables))
    return tables


if __name__ == "__main__":
    main()
