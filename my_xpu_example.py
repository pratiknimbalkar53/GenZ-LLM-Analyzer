"""Starter: model LLM inference performance on a custom XPU with GenZ / ECHELON.

Run:  python my_xpu_example.py
"""
import warnings
warnings.filterwarnings("ignore")

from GenZ import prefill_modeling, decode_modeling

# ---------------------------------------------------------------------------
# 1. Describe your XPU (one chip). Units:
#    Flops       : dense TFLOPS at the precision you run (e.g. BF16)
#    Memory_size : GB of HBM per chip
#    Memory_BW   : GB/s of HBM bandwidth
#    ICN         : GB/s chip-to-chip link bandwidth
#    ICN_LL      : chip-to-chip link latency in microseconds
# ---------------------------------------------------------------------------
MY_XPU = {
    "Flops": 1500,
    "Memory_size": 144,
    "Memory_BW": 6000,
    "ICN": 600,
    "ICN_LL": 0.5,
    "real_values": True,   # required flag: "these are the actual numbers"
}

MODEL = "meta-llama/meta-llama-3.1-8b"


def run(system, label, batch=8, inp=2048, out=256, tp=1, eff=1.0):
    common = dict(model=MODEL, batch_size=batch, input_tokens=inp,
                  system_name=system, bits="bf16", tensor_parallel=tp,
                  system_eff=eff)
    pre = prefill_modeling(**common)
    dec = decode_modeling(**common, output_tokens=out)
    print(f"{label:<10} TP={tp}  TTFT={pre['Latency']:8.2f} ms   "
          f"TPOT={dec['Latency']:6.2f} ms   "
          f"decode throughput={dec['Throughput']:8.1f} tok/s")
    return pre, dec


print("=== 2. Your XPU vs. built-in chips (Llama-3.1-8B, batch 8, 2k in / 256 out) ===")
run(MY_XPU, "MY_XPU")
run("H100_GPU", "H100")
run("MI300X", "MI300X")

print("\n=== 3. What-if: double one spec at a time on MY_XPU ===")
for knob in ["Flops", "Memory_BW"]:
    xpu = dict(MY_XPU, **{knob: MY_XPU[knob] * 2})
    run(xpu, {"Flops": "2x FLOPS", "Memory_BW": "2x HBM BW"}[knob])

print("\n=== 4. Realistic efficiency (70% of peak) instead of ideal roofline ===")
run(MY_XPU, "MY_XPU@70%", eff=0.7)

print("\n=== 5. Bigger model over 8 chips with tensor parallelism (Llama-3.1-70B) ===")
MODEL = "meta-llama/Llama-3.1-70B"
for tp in (2, 4, 8):
    run(MY_XPU, "MY_XPU", tp=tp)

print("\n=== 6. Where does decode time go? (per-block breakdown, ms) ===")
_, dec = run(MY_XPU, "MY_XPU", tp=8)
for k, v in dec["Runtime_breakdown"].to_dict().items():
    if v:
        print(f"   {k:<15} {v:8.3f}")
