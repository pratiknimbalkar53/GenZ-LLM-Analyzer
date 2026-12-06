"""Evaluate one (model, precision, batch, context, parallelism) point on the
A/B/C/D configurations, using GenZ's operator roofline unchanged and the
two-level collective model from plaid_study.collectives.
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from math import ceil

import numpy as np

warnings.filterwarnings("ignore")

from GenZ.unit import Unit
from GenZ.npu import NPU
from GenZ.analyse_model import analysis_model, get_summary_table
from GenZ.Models import ResidencyInfo, OpType, CollectiveType

from .hardware import CONFIGS, make_npu, RUBIN_GPU, PLAID_RUBIN_GPU
from .models import MODELS, build_rows, kv_elems_linear
from .collectives import (collective_time, message_pass_time,
                          pp_intra_fraction, CommResult)

UNIT = Unit()
MB = 2**20
GIB = 2**30


# --------------------------------------------------------------------------
def _offchip_bytes(row, df_row, bits):
    """HBM bytes moved by one operator, replicating GenZ's residency rules
    (analysis_model with intermediate_on_chip=True)."""
    op = row[-1]
    if op in (OpType.Sync, OpType.REPEAT, OpType.ENDREPEAT):
        return 0.0
    if df_row["Num ops (MFLOP)"] == 0:          # GenZ zeroes memory time
        return 0.0
    loc = ["off", "off", "off"]
    name_type = df_row["Op Type"]
    if name_type == "Logit":
        loc[2] = "on"
    elif name_type == "Attend":
        loc[0] = "on"
    res = row[-2]
    R = ResidencyInfo
    if res == R.A_onchip: loc[0] = "on"
    elif res == R.B_onchip: loc[1] = "on"
    elif res == R.C_onchip: loc[2] = "on"
    elif res == R.AB_onchip: loc[0] = loc[1] = "on"
    elif res == R.AC_onchip: loc[0] = loc[2] = "on"
    elif res == R.BC_onchip: loc[1] = loc[2] = "on"
    elif res == R.All_onchip: loc = ["on"] * 3
    sizes = [df_row["Input_a (MB)"], df_row["Input_w (MB)"], df_row["Output (MB)"]]
    return sum(s * MB for s, l in zip(sizes, loc) if l == "off")


def _multipliers(rows):
    m, out = 1, []
    for r in rows:
        if r[-1] == OpType.REPEAT:
            m *= r[2]; out.append(0)
        elif r[-1] == OpType.ENDREPEAT:
            m /= r[2]; out.append(0)
        else:
            out.append(m)
    return out


@lru_cache(maxsize=4096)
def _roofline(model_key, gpu_name, bits, phase, B, Lin, Lgen, t, e, pp):
    """GenZ roofline for one micro-batch on one GPU type (interconnect-free
    parts are reused across A/C and B/D)."""
    cfg = CONFIGS["A"] if gpu_name == RUBIN_GPU.name else CONFIGS["B"]
    system = make_npu(cfg, bits)
    mc = MODELS[model_key]
    rows, info = build_rows(mc, phase, B, Lin, Lgen, t, e, pp)
    df = analysis_model([list(r) for r in rows], system, UNIT, None,
                        intermediate_on_chip=True)
    mult = _multipliers(rows)
    recs = []
    for i, r in enumerate(rows):
        if mult[i] == 0:
            continue
        d = df.iloc[i]
        rec = dict(name=r[0], op=r[-1], mult=mult[i],
                   bound=d["Bound"],
                   lat=float(d["Latency (msec)"]) * 1e-3,
                   comp=float(d["Compute time (msec)"]) * 1e-3,
                   mem=float(d["Memory time (msec)"]) * 1e-3,
                   genz_comm=float(d["Communication time (msec)"]) * 1e-3,
                   flops=float(d["Num ops (MFLOP)"]) * 1e6,
                   hbm=_offchip_bytes(r, d, bits),
                   attn=d["Op Type"] in ("Logit", "Attend"))
        if r[-1] == OpType.Sync:
            B_, M_, N_ = r[1], r[2], r[3]
            nodes = r[-3]
            if nodes == 1 and r[-2] != CollectiveType.MessagePass:
                rec["comm_bytes"] = 0.0
            else:
                rec["comm_bytes"] = float(B_ * M_ * N_ * system.get_bit_multiplier("M", "a"))
            rec["nodes"] = nodes
            rec["ctype"] = r[-2]
        recs.append(rec)
    summ = get_summary_table(df, UNIT)
    weights = float(summ["Total Weights (MB)"].values[0]) * MB
    kv = float(summ["KV Cache (MB)"].values[0]) * MB
    return recs, weights, kv, info


def _apply_network(recs, cfg, t, e, pp):
    """Recompute every collective with the topology-aware model."""
    P = cfg.package_size
    tot = dict(time=0.0, comp_bound=0.0, mem_bound=0.0, comm=0.0,
               comm_overhead=0.0, comm_intra=0.0, comm_inter=0.0,
               intra_bytes=0.0, inter_bytes=0.0, flops=0.0, hbm=0.0,
               ideal_comp=0.0, ideal_mem=0.0, attn=0.0, genz_comm=0.0)
    f_intra = pp_intra_fraction(t * e, pp, P)
    for r in recs:
        m = r["mult"]
        if r["op"] == OpType.Sync:
            ct = r["ctype"]
            if ct == CollectiveType.MessagePass:
                c = message_pass_time(r["comm_bytes"], f_intra, cfg)
            else:
                kind = {CollectiveType.AllReduce: "AR",
                        CollectiveType.AllGather: "AG",
                        CollectiveType.All2All: "A2A"}[ct]
                stride = t if r["name"] in ("Dispatch A2A", "Collect A2A") else 1
                c = collective_time(kind, r["comm_bytes"], r["nodes"], stride, cfg)
            tot["comm"] += m * c.time_s
            tot["comm_overhead"] += m * c.overhead_s
            tot["comm_intra"] += m * c.intra_time_s
            tot["comm_inter"] += m * c.inter_time_s
            tot["intra_bytes"] += m * c.intra_bytes
            tot["inter_bytes"] += m * c.inter_bytes
            tot["genz_comm"] += m * r["genz_comm"]
            tot["time"] += m * c.time_s
        else:
            tot["time"] += m * r["lat"]
            if r["bound"] == "Compute":
                tot["comp_bound"] += m * r["lat"]
            else:
                tot["mem_bound"] += m * r["lat"]
            if r["attn"]:
                tot["attn"] += m * r["lat"]
            tot["flops"] += m * r["flops"]
            tot["hbm"] += m * r["hbm"]
            tot["ideal_comp"] += m * r["comp"]
            tot["ideal_mem"] += m * r["mem"]
    return tot


def _kv_layers(mc):
    W = getattr(mc, "window_size", None)
    n_win = getattr(mc, "window_layers", 0) if W else 0
    return mc.num_decoder_layers - n_win, n_win, (W or 0)


def _kv_tokens(ctx, n_full, n_win, W):
    """Layer-tokens of KV cache held for one sequence at context `ctx`."""
    return n_full * ctx + n_win * min(ctx, W)


def evaluate(model_key, bits, B, Lin, Lout, t, e, pp, n_gpus=None,
             configs=("A", "B", "C", "D")):
    """Return {config_key: metrics} for one operating point.

    B is the batch (concurrent sequences) of ONE model replica of t*e*pp
    GPUs; n_gpus (default = replica size) adds data-parallel replicas.
    TPOT is evaluated at the mid-point of generation (context Lin + Lout/2),
    i.e. the average per-token latency; memory is checked at Lin + Lout.
    """
    mc = MODELS[model_key]
    R = t * e * pp
    n_gpus = n_gpus or R
    if R > n_gpus:
        raise ValueError(f"replica of {R} GPUs exceeds {n_gpus}")
    dp = n_gpus // R          # leftover GPUs (n_gpus % R) are idle but counted
    ub = max(B // pp, 1)
    m = max(B // ub, 1)                       # micro-batches
    Lgen_mid = Lout // 2

    out = {}
    for ck in configs:
        cfg = CONFIGS[ck]
        gname = cfg.gpu.name
        pre, w_pre, kv_pre, _ = _roofline(model_key, gname, bits, "prefill", ub, Lin, 0, t, e, pp)
        dec, w_dec, kv_mid, info = _roofline(model_key, gname, bits, "decode", ub, Lin, Lgen_mid, t, e, pp)
        P = _apply_network(pre, cfg, t, e, pp)
        D = _apply_network(dec, cfg, t, e, pp)

        # --- latency / throughput ---------------------------------------
        ttft = P["time"] * (1 + (m - 1) / pp)            # pipelined micro-batches
        tpot = D["time"]
        peak = cfg.gpu.peak_tflops[bits] * 1e12
        bw = cfg.gpu.hbm_bw_gbps * 1e9
        busy = min(1.0, m / pp)

        # --- memory (per GPU) ---------------------------------------------
        # KV per sequence = k * (n_full * ctx + n_win * min(ctx, W)), where k is
        # the per-GPU KV bytes per token per layer (all layers share the same
        # KV width in every model here). Without windowed layers this reduces
        # to KV linear in context.
        ctx_mid = Lin + Lgen_mid
        n_full, n_win, W = _kv_layers(mc)
        weights_pg = max(w_pre, w_dec) / pp
        cap = cfg.gpu.hbm_capacity_gb * GIB
        free = cap - weights_pg
        linear = hasattr(mc, "linear_attn")
        if linear:
            # KDA state (fixed) + MLA latent KV and indexer keys (per token),
            # at the study precision, computed analytically.
            fixed, per_tok = kv_elems_linear(mc, t, e)
            nbytes = {"bf16": 2, "fp8": 1}[bits]
            kv_seq = (fixed + per_tok * (Lin + Lout)) * nbytes / pp
        else:
            k = kv_mid / ub / _kv_tokens(ctx_mid, n_full, n_win, W)
            kv_seq = k * _kv_tokens(Lin + Lout, n_full, n_win, W) / pp
        kv_pg = kv_seq * B
        fits = weights_pg + kv_pg <= cap
        max_batch = int(free // kv_seq) if free > 0 else 0
        if linear:
            c = (free * pp / nbytes - fixed) / per_tok if free > 0 else 0
            max_ctx = int(c) - Lout if c > 0 else 0
        elif free > 0:
            tok_budget = free * pp / k                 # layer-tokens that fit
            if n_full == 0:
                c = mc.max_model_len if tok_budget >= n_win * W else tok_budget / n_win
            elif tok_budget >= (n_full + n_win) * W:
                c = (tok_budget - n_win * W) / n_full
            else:
                c = tok_budget / (n_full + n_win)
            max_ctx = int(c) - Lout
        else:
            max_ctx = 0
        max_ctx = max(0, min(max_ctx, mc.max_model_len))

        out[ck] = dict(
            config=ck, model=model_key, bits=bits, batch=B, input_len=Lin,
            output_len=Lout, tp=t, ep=e, pp=pp, dp=dp, n_gpus=n_gpus,
            replica_gpus=R, fits=bool(fits),
            ttft_ms=ttft * 1e3, tpot_ms=tpot * 1e3,
            tok_s_user=1.0 / tpot,
            tok_s_system=dp * B / tpot,
            tok_s_gpu=dp * B / tpot / n_gpus,
            prefill_tok_s_system=dp * B * Lin / ttft,
            e2e_s=ttft + Lout * tpot,
            # utilisation (per GPU)
            prefill_mfu=P["flops"] * m / pp / (ttft * peak),
            decode_mfu=D["flops"] / (tpot * peak) * busy,
            prefill_hbm_util=P["hbm"] * m / pp / (ttft * bw),
            decode_hbm_util=D["hbm"] / (tpot * bw) * busy,
            # memory
            weights_gb=weights_pg / 1e9, kv_gb=kv_pg / 1e9,
            footprint_gb=(weights_pg + kv_pg) / 1e9,
            hbm_capacity_gb=cfg.gpu.hbm_capacity_gb * GIB / 1e9,
            footprint_frac=(weights_pg + kv_pg) / cap,
            max_batch=max_batch, max_context=max_ctx,
            # decode step breakdown (ms)
            dec_compute_ms=D["comp_bound"] * 1e3, dec_memory_ms=D["mem_bound"] * 1e3,
            dec_comm_ms=D["comm"] * 1e3, dec_attn_ms=D["attn"] * 1e3,
            dec_comm_intra_ms=D["comm_intra"] * 1e3, dec_comm_inter_ms=D["comm_inter"] * 1e3,
            dec_comm_overhead_ms=D["comm_overhead"] * 1e3,
            dec_intra_MB=D["intra_bytes"] / 1e6, dec_inter_MB=D["inter_bytes"] / 1e6,
            dec_genz_native_comm_ms=D["genz_comm"] * 1e3,
            # prefill breakdown (ms, one micro-batch through all stages)
            pre_compute_ms=P["comp_bound"] * 1e3, pre_memory_ms=P["mem_bound"] * 1e3,
            pre_comm_ms=P["comm"] * 1e3, pre_attn_ms=P["attn"] * 1e3,
            pre_comm_intra_ms=P["comm_intra"] * 1e3, pre_comm_inter_ms=P["comm_inter"] * 1e3,
            pre_comm_overhead_ms=P["comm_overhead"] * 1e3,
            pre_intra_MB=P["intra_bytes"] / 1e6, pre_inter_MB=P["inter_bytes"] / 1e6,
            pre_genz_native_comm_ms=P["genz_comm"] * 1e3,
            active_experts_per_gpu=info.get("active_experts_per_gpu", np.nan),
        )
    return out
