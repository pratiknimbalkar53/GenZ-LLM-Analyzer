"""Benchmark a multi-XPU system: link BW/latency sweeps, warm-tier KV spill,
tokens/s, compute utilization, prefill + decode.

Run:  python xpu_benchmark.py
"""
import warnings
warnings.filterwarnings("ignore")

from GenZ import NPU, prefill_modeling, decode_modeling


# ---------------------------------------------------------------------------
# Build the XPU directly as an NPU object. Unlike the simple dict form, this
# exposes the warm-tier bandwidth (`external_mem_bw`), which the dict form
# hard-codes to 128 GB/s.
# ---------------------------------------------------------------------------
def make_xpu(tflops=1500,           # dense TFLOPS at the precision you run
             hbm_gb=144,            # hot tier (HBM) capacity per XPU, GB
             hbm_bw=6000,           # hot tier bandwidth, GB/s
             warm_bw=256,           # warm tier (CPU DRAM / CXL / pooled) BW, GB/s
             link_bw=600,           # XPU-to-XPU link BW, GB/s (per direction)
             link_lat_us=0.5):      # XPU-to-XPU link latency, microseconds
    return NPU(flops=tflops, frequency=1000,
               off_chip_mem_size=hbm_gb * 1024,   # NPU takes MB
               offchip_mem_bw=hbm_bw,
               external_mem_bw=warm_bw,
               interchip_link_bw=link_bw,
               interchip_link_latency=link_lat_us)


def bench(xpu_kwargs, model="meta-llama/Llama-3.1-70B", batch=32,
          inp=4096, out=512, tp=8, pp=1, eff=0.7, bits="bf16"):
    """Run prefill + decode and return a flat dict of the metrics."""
    common = dict(model=model, batch_size=batch, input_tokens=inp,
                  bits=bits, tensor_parallel=tp, pipeline_parallel=pp,
                  system_eff=eff, model_offload=True,
                  parallelism_hierarchy=f"TP{{{tp}}}_EP{{1}}_PP{{{pp}}}")
    # A fresh NPU per call: the offload path mutates the object.
    pre = prefill_modeling(system_name=make_xpu(**xpu_kwargs), **common)
    dec = decode_modeling(system_name=make_xpu(**xpu_kwargs), output_tokens=out, **common)

    peak = xpu_kwargs.get("tflops", 1500) * 1e12

    def mfu(o):
        # Model FLOPs utilization per XPU: achieved FLOP/s / peak FLOP/s.
        # model_df is already per-XPU (sharded by TP).
        st = o["summary_table"]
        flops = st["MACs (MFLOP)"].values[0] * 1e6
        return flops / (st["Latency (msec)"].values[0] / 1e3) / peak

    st = dec["summary_table"]
    ttft, tpot = pre["Latency"], dec["Latency"]
    return {
        "TTFT_ms": ttft,
        "prefill_tok_s": batch * inp / (ttft / 1e3),
        "TPOT_ms": tpot,
        "decode_tok_s": dec["Throughput"],              # batch / TPOT
        "per_user_tok_s": 1e3 / tpot,
        "e2e_s": (ttft + out * tpot) / 1e3,             # upper bound: TPOT is the LAST token (context = in + out)
        "prefill_MFU": mfu(pre),
        "decode_MFU": mfu(dec),
        "decode_comm_ms": st["Comm Latency (msec)"].values[0],
        "weights_GB": st["Total Weights (MB)"].values[0] / 1024,
        "KV_GB": st["KV Cache (MB)"].values[0] / 1024,
        "spilled_to_warm": dec["is_offload"],
    }


def show(rows, cols):
    print("  ".join(f"{c:>14}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>14.3f}" if isinstance(r[c], float) else f"{str(r[c]):>14}"
                        for c in cols))


BASE = dict(tflops=1500, hbm_gb=144, hbm_bw=6000, warm_bw=256,
            link_bw=600, link_lat_us=0.5)

if __name__ == "__main__":
    cols = ["label", "TTFT_ms", "TPOT_ms", "decode_tok_s", "prefill_MFU",
            "decode_MFU", "decode_comm_ms"]

    print("=== 1. Link bandwidth sweep (Llama-3.1-70B, TP=8, batch 32, 4k in) ===")
    rows = []
    for bw in (100, 200, 400, 900, 1800):
        r = bench(dict(BASE, link_bw=bw)); r["label"] = f"{bw} GB/s"; rows.append(r)
    show(rows, cols)

    print("\n=== 2. Link latency sweep (link BW fixed at 600 GB/s) ===")
    rows = []
    for lat in (0.1, 0.5, 2, 5, 10):
        r = bench(dict(BASE, link_lat_us=lat)); r["label"] = f"{lat} us"; rows.append(r)
    show(rows, cols)

    print("\n=== 3. Warm-tier KV: grow batch until KV spills out of HBM (TP=8, 32k ctx) ===")
    cols3 = ["label", "weights_GB", "KV_GB", "spilled_to_warm", "TPOT_ms", "decode_tok_s"]
    rows = []
    for b in (8, 32, 64, 96, 128):
        r = bench(BASE, batch=b, inp=32768, out=512); r["label"] = f"batch {b}"; rows.append(r)
    show(rows, cols3)
    print("   (weights_GB / KV_GB are per XPU; HBM is 144 GB per XPU)")

    print("\n=== 4. Same spilled case (batch 128, 32k ctx), sweep warm-tier bandwidth ===")
    rows = []
    for wbw in (64, 128, 256, 512, 1024):
        r = bench(dict(BASE, warm_bw=wbw), batch=128, inp=32768, out=512)
        r["label"] = f"warm {wbw} GB/s"; rows.append(r)
    show(rows, cols3)
