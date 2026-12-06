"""Sanity checks run before the full sweep. Writes results/sanity_report.md.

Run:  python -m plaid_study.sanity
"""
from __future__ import annotations

import os
import warnings
warnings.filterwarnings("ignore")

from GenZ import decode_modeling, prefill_modeling
from GenZ.collective_times import get_AR_time, get_A2A_time, get_AG_time

from . import hardware as hw
from .hardware import CONFIGS, make_npu, to_genz_bw
from .models import MODELS, param_count, expected_active_experts
from .collectives import collective_time, group_locality
from .engine import evaluate, _roofline

OUT = os.path.join(os.path.dirname(__file__), "results")
lines: list[str] = []
failures: list[str] = []


def say(s=""):
    print(s)
    lines.append(s)


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        failures.append(msg)
    say(f"- **{tag}** {msg}")


def close(a, b, rel=1e-6):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-30)


def main():
    os.makedirs(OUT, exist_ok=True)
    say("# Sanity-check report\n")

    # 1. Units -----------------------------------------------------------
    say("## 1. Units and precision scaling\n")
    for ck in ("A", "B"):
        for bits in ("bf16", "fp8"):
            npu = make_npu(CONFIGS[ck], bits)
            eff_flops = npu.op_per_sec * 2 / npu.compute_multiplier[bits]   # FLOP/s
            check(close(eff_flops, CONFIGS[ck].gpu.peak_tflops[bits] * 1e12),
                  f"{ck}/{bits}: effective peak = {eff_flops/1e15:.2f} PFLOPS "
                  f"(spec {CONFIGS[ck].gpu.peak_tflops[bits]/1e3} PF)")
        npu = make_npu(CONFIGS[ck], "bf16")
        check(close(npu.offchip_mem_bw, CONFIGS[ck].gpu.hbm_bw_gbps * 1e9),
              f"{ck}: HBM BW = {npu.offchip_mem_bw/1e12:.2f} TB/s decimal "
              f"(GenZ would read the raw number as {CONFIGS[ck].gpu.hbm_bw_gbps*2**30/1e12:.2f} TB/s)")
        check(close(npu.off_chip_mem_size, CONFIGS[ck].gpu.hbm_capacity_gb * 2**30),
              f"{ck}: HBM capacity = {npu.off_chip_mem_size/2**30:.0f} GiB")
    check(CONFIGS["A"].gpu.peak_tflops == CONFIGS["D"].gpu.peak_tflops,
          "Compute identical across A-D (theoretical FLOPS conserved per GPU count)")
    say()

    # 2. Model sizes -------------------------------------------------------
    say("## 2. Model parameter counts (analytic, from the configs used)\n")
    published = {"llama3.1-70b": (70.6, 70.6), "llama3.1-405b": (405.9, 405.9),
                 "deepseek-v3": (671, 37), "qwen3-235b-a22b": (235, 22),
                 "kimi-k2": (1040, 32), "gpt-oss-120b": (116.8, 5.1), "glm-4.5": (355, 32),
                 "qwen3-coder-480b": (480, 35), "llama4-maverick": (400, 17),
                 "kimi-k3.1-pro": (2780, 104)}
    for k, mc in MODELS.items():
        pc = param_count(mc)
        pt, pa = published[k]
        say(f"- {k}: total {pc['total_B']:.1f} B (published {pt}), "
            f"active {pc['active_B']:.1f} B (published {pa})")
        check(abs(pc["total_B"] - pt) / pt < 0.02, f"{k}: total params within 2 %")
    say("- DeepSeek-V3 and Kimi K2 active counts are high by ~3-5 B because MLA is "
        "approximated by GQA (see models.py); totals within ~1 %.")
    say("- kimi-k3.1-pro: published total is the safetensors count (2,780.1 B incl. a 0.4 B "
        "vision encoder, not modelled); active is high by ~3 B for the same MLA-as-GQA reason.")
    say("- gpt-oss-120b active count is high by ~0.6 B: published 5.1 B excludes the "
        "embedding table, which is counted here.\n")

    # 3. Reproduce GenZ native -------------------------------------------
    say("## 3. Our builder + network model reproduces GenZ native (config A)\n")
    npu = make_npu(CONFIGS["A"], "bf16")
    for (B, Lin, Lgen, t) in [(1, 2048, 512, 4), (16, 8192, 1024, 8)]:
        g = decode_modeling(model="meta-llama/Llama-3.1-70B", batch_size=B,
                            input_tokens=Lin, output_tokens=Lgen, system_name=npu,
                            tensor_parallel=t, Bb=1, bits="bf16")
        npu = make_npu(CONFIGS["A"], "bf16")
        recs, *_ = _roofline("llama3.1-70b", hw.RUBIN_GPU.name, "bf16", "decode",
                             B, Lin, Lgen, t, 1, 1)
        from .engine import _apply_network
        ours = _apply_network(recs, CONFIGS["A"], t, 1, 1)["time"] * 1e3
        check(close(ours, g["Latency"], 1e-6),
              f"Llama-70B decode B={B} ctx={Lin}+{Lgen} TP={t}: ours {ours:.4f} ms "
              f"vs GenZ decode_modeling {g['Latency']:.4f} ms")
    r = evaluate("llama3.1-70b", "bf16", 8, 4096, 1024, 8, 1, 1)
    check(close(r["A"]["dec_comm_ms"], r["A"]["dec_genz_native_comm_ms"]) and
          close(r["A"]["pre_comm_ms"], r["A"]["pre_genz_native_comm_ms"]),
          "Config A collectives == GenZ native collective_times.py (decode and prefill)")
    say()

    # 4. Collective unit tests --------------------------------------------
    say("## 4. Two-level collective model\n")
    A, C = CONFIGS["A"], CONFIGS["C"]
    D = 64 * 2**20            # 64 MiB AllReduce
    tA = collective_time("AR", D, 4, 1, A).time_s
    tC = collective_time("AR", D, 4, 1, C).time_s
    O = hw.SWITCH_COLLECTIVE_OVERHEAD_US * 1e-6       # NVLink-switch start-up
    Op = hw.PKG_COLLECTIVE_OVERHEAD_US * 1e-6         # on-package start-up
    expA = O + 2 * 3 * 0.25e-6 + 2 * 3 / 4 * D / 1.5e12
    expC = Op + 2 * (50e-9 + (D / 4) / 2.5e12)
    check(close(tA, expA), f"4-GPU AR 64 MiB, NVLink: {tA*1e6:.1f} us (hand calc {expA*1e6:.1f})")
    check(close(tC, expC), f"4-GPU AR 64 MiB, Plaid K4 direct: {tC*1e6:.1f} us (hand calc {expC*1e6:.1f})")
    shared = Op + 2 * (50e-9 + 3 * (D / 4) / 2.5e12)
    say(f"  - if the 3 links shared ONE 2.5 TB/s interface it would be {shared*1e6:.1f} us; "
        f"as a ring over 2.5 TB/s links {(Op + 6*50e-9 + 1.5*D/2.5e12)*1e6:.1f} us. "
        "The model uses neither (each peer has its own link).")
    check(abs(tA - tC) > 0, f"Bandwidth term: NVLink {2*3/4*D/1.5e12*1e6:.1f} us vs "
          f"K4 {2*(D/4)/2.5e12*1e6:.1f} us -> {2*3/4/1.5/(2/4/2.5):.1f}x faster on package")
    check(group_locality(8, 1, 4) == (4, 2), "TP=8 spans 2 packages (4 GPUs each)")
    check(group_locality(4, 4, 4) == (1, 4), "EP=4 at stride 4 (TP=4 inside) gets no on-package peers")
    check(group_locality(8, 2, 4) == (2, 4), "EP=8 at stride 2 has 2 peers per package")
    t8A = collective_time("AR", D, 8, 1, A).time_s
    t8C = collective_time("AR", D, 8, 1, C)
    check(t8C.intra_time_s > 0 and t8C.inter_time_s > 0 and t8C.time_s < t8A,
          f"8-GPU AR uses both levels: intra {t8C.intra_time_s*1e6:.1f} us + inter "
          f"{t8C.inter_time_s*1e6:.1f} us (+{(Op+O)*1e6:.0f} us start-up) = {t8C.time_s*1e6:.1f} us vs NVLink {t8A*1e6:.1f} us")
    check(close(t8C.overhead_s, Op + O) and close(collective_time("AR", D, 8, 1, A).overhead_s, O),
          f"Start-up per level: 8-GPU AR on Plaid pays {(Op+O)*1e6:.0f} us (package + switch), "
          f"on A {O*1e6:.0f} us; 4-GPU AR inside a package pays {Op*1e6:.0f} us")
    a2a_mixed = collective_time("A2A", D, 8, 1, C).overhead_s
    check(close(a2a_mixed, max(O, Op)), f"A2A spanning both levels runs them in parallel: "
          f"pays max start-up = {a2a_mixed*1e6:.0f} us")
    t_ep_far = collective_time("A2A", D, 4, 4, C).time_s
    t_ep_A = collective_time("A2A", D, 4, 4, A).time_s
    check(close(t_ep_far, t_ep_A), "A2A whose peers are all in other packages is unchanged by Plaid")
    small = 16 * 1024
    say(f"  - small (16 KiB) 4-GPU AR: NVLink {collective_time('AR', small, 4, 1, A).time_s*1e6:.2f} us, "
        f"Plaid {collective_time('AR', small, 4, 1, C).time_s*1e6:.2f} us "
        f"-- both dominated by the fixed start-up ({O*1e6:.0f} us across the switch, "
        f"{Op*1e6:.0f} us on the package).")
    say()

    # 5. Memory capacity ---------------------------------------------------
    say("## 5. Memory capacity enforcement\n")
    r = evaluate("llama3.1-405b", "bf16", 1, 1024, 1024, 2, 1, 1)
    check((not r["A"]["fits"]) and r["B"]["fits"],
          f"Llama-405B BF16 on TP=2: {r['A']['weights_gb']:.0f} GB weights/GPU -> "
          f"fits 576 GB (B) but not 288 GB (A)")
    r = evaluate("llama3.1-70b", "bf16", 1, 8192, 1024, 4, 1, 1)
    check(r["B"]["max_batch"] >= 2 * r["A"]["max_batch"],
          f"Llama-70B TP4 8K ctx max batch: A {r['A']['max_batch']}, B {r['B']['max_batch']} "
          "(> 2x, since weights are a fixed cost)")
    say()

    # 6. MoE expert activation -------------------------------------------
    say("## 6. MoE routed-expert traffic (fix over GenZ's same-K-experts assumption)\n")
    for B in (1, 8, 64, 256):
        a = expected_active_experts(256 // 8, 256, 8, B)
        say(f"- DeepSeek-V3, EP=8, decode batch {B}: {a:.1f} of 32 local experts touched per step")
    r1 = evaluate("deepseek-v3", "fp8", 1, 4096, 1024, 4, 8, 1)["A"]["tpot_ms"]
    r256 = evaluate("deepseek-v3", "fp8", 256, 4096, 1024, 4, 8, 1)["A"]["tpot_ms"]
    check(r256 > r1, f"DeepSeek-V3 TPOT grows with batch as more experts are read: "
          f"B=1 {r1:.2f} ms, B=256 {r256:.2f} ms")
    say()

    # 7. Expected first-order behaviour -----------------------------------
    say("## 7. Sliding-window / chunked attention\n")
    r = evaluate("gpt-oss-120b", "bf16", 1, 131072 - 1024, 1024, 4, 1, 1)["A"]
    # 36 layers, half windowed to 128 tokens; per GPU (TP4): 2 KV heads x 64 x 2 (K,V) x 2 B
    exp = (18 * 131072 + 18 * 128) * 2 * 64 * 2 * 2 / 1e9
    check(close(r["kv_gb"], exp, 1e-3),
          f"gpt-oss-120b KV at 128K, TP4: {r['kv_gb']:.3f} GB (hand calc {exp:.3f}; "
          "windowed layers hold only 128 tokens)")
    r = evaluate("llama4-maverick", "bf16", 1, 131072 - 1024, 1024, 4, 2, 1)["A"]
    exp = (12 * 131072 + 36 * 8192) * 1 * 128 * 2 * 2 / 1e9
    check(close(r["kv_gb"], exp, 1e-3),
          f"Llama 4 Maverick KV at 128K, TP4xEP2: {r['kv_gb']:.3f} GB (hand calc {exp:.3f}; "
          "36 of 48 layers chunked to 8K)")
    a = evaluate("gpt-oss-120b", "bf16", 1, 32768, 1024, 4, 1, 1)["A"]["tpot_ms"]
    b = evaluate("gpt-oss-120b", "bf16", 1, 131072 - 1024, 1024, 4, 1, 1)["A"]["tpot_ms"]
    check(b > a, f"gpt-oss-120b TPOT still grows with context via its full-attention layers: "
          f"32K {a:.2f} ms, 128K {b:.2f} ms")
    say()

    say("## 7b. Kimi K3.1 Pro: linear (KDA) + sparse (DSA) attention\n")
    r = evaluate("kimi-k3.1-pro", "bf16", 1, 131072 - 1024, 1024, 4, 2, 1)["A"]
    # TP*EP = 8: KDA 12 heads/GPU x 128 x 128 state + 3-step short-conv state on q,k,v;
    # 24 MLA layers x (2 x 1 KV head x 144 latent-as-GQA + 128 indexer key) per token; 2 B.
    fixed = 69 * (12 * 128 * 128 + 3 * 3 * 12 * 128)
    exp = (fixed + 24 * (2 * 144 + 128) * 131072) * 2 / 1e9
    check(close(r["kv_gb"], exp, 1e-3),
          f"Kimi K3.1 Pro cache at 128K, TP4xEP2: {r['kv_gb']:.3f} GB (hand calc {exp:.3f}; "
          f"KDA state is fixed at {fixed * 2 / 1e6:.0f} MB, only 24 of 93 layers grow with context)")
    a = evaluate("kimi-k3.1-pro", "bf16", 1, 32768, 1024, 4, 2, 1)["A"]
    b = evaluate("kimi-k3.1-pro", "bf16", 1, 131072 - 1024, 1024, 4, 2, 1)["A"]
    # extra indexer-key reads: 24 layers x 128 elem x 2 B x extra context, at A's 19.2 TB/s
    d_ctx = (131072 - 1024 + 512) - (32768 + 512)
    exp_ms = 24 * 128 * 2 * d_ctx / (hw.CONFIGS["A"].gpu.hbm_bw_gbps * 1e9) * 1e3
    check(close(b["dec_attn_ms"] - a["dec_attn_ms"], exp_ms, 0.15),
          f"Kimi K3.1 Pro decode attention grows only through the DSA indexer (top-2048 attention "
          f"and KDA state are fixed): attention 32K {a['dec_attn_ms']:.3f} ms, 128K "
          f"{b['dec_attn_ms']:.2f} ms; TPOT {a['tpot_ms']:.2f} -> {b['tpot_ms']:.2f} ms")
    say()

    say("## 8. First-order behaviour\n")
    r = evaluate("llama3.1-70b", "bf16", 1, 4096, 1024, 4, 1, 1)
    check(r["B"]["tpot_ms"] < r["A"]["tpot_ms"] and r["B"]["ttft_ms"] <= r["A"]["ttft_ms"] * 1.001,
          f"Memory-bound decode speeds up with 2x HBM BW: TPOT A {r['A']['tpot_ms']:.2f} -> B "
          f"{r['B']['tpot_ms']:.2f} ms")
    r = evaluate("llama3.1-70b", "bf16", 64, 8192, 1024, 4, 1, 1)
    check(abs(r["B"]["pre_compute_ms"] - r["A"]["pre_compute_ms"]) / r["A"]["pre_compute_ms"] < 0.02,
          f"Compute-bound prefill work is unchanged by HBM BW: A {r['A']['pre_compute_ms']:.0f} ms, "
          f"B {r['B']['pre_compute_ms']:.0f} ms of compute-bound ops")
    check(r["C"]["pre_comm_ms"] < r["A"]["pre_comm_ms"],
          f"Prefill TP=4 comm on package: A {r['A']['pre_comm_ms']:.1f} ms -> C {r['C']['pre_comm_ms']:.1f} ms")
    check(r["A"]["prefill_mfu"] <= 1 and r["A"]["decode_hbm_util"] <= 1,
          f"Utilisations bounded: prefill MFU {r['A']['prefill_mfu']:.2f}, decode HBM {r['A']['decode_hbm_util']:.2f}")
    say()

    say("## Result\n")
    say(f"{'All checks passed.' if not failures else str(len(failures)) + ' check(s) FAILED:'}")
    for f in failures:
        say(f"- {f}")
    with open(os.path.join(OUT, "sanity_report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    hw.dump_configs(os.path.join(OUT, "hardware_configs.json"))
    return not failures


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
