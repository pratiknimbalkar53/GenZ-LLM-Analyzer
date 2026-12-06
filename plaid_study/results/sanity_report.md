# Sanity-check report

## 1. Units and precision scaling

- **PASS** A/bf16: effective peak = 4.00 PFLOPS (spec 4.0 PF)
- **PASS** A/fp8: effective peak = 17.50 PFLOPS (spec 17.5 PF)
- **PASS** A: HBM BW = 19.20 TB/s decimal (GenZ would read the raw number as 20.62 TB/s)
- **PASS** A: HBM capacity = 288 GiB
- **PASS** B/bf16: effective peak = 4.00 PFLOPS (spec 4.0 PF)
- **PASS** B/fp8: effective peak = 17.50 PFLOPS (spec 17.5 PF)
- **PASS** B: HBM BW = 38.40 TB/s decimal (GenZ would read the raw number as 41.23 TB/s)
- **PASS** B: HBM capacity = 576 GiB
- **PASS** Compute identical across A-D (theoretical FLOPS conserved per GPU count)

## 2. Model parameter counts (analytic, from the configs used)

- llama3.1-70b: total 70.6 B (published 70.6), active 70.6 B (published 70.6)
- **PASS** llama3.1-70b: total params within 2 %
- llama3.1-405b: total 405.8 B (published 405.9), active 405.8 B (published 405.9)
- **PASS** llama3.1-405b: total params within 2 %
- deepseek-v3: total 676.0 B (published 671), active 42.5 B (published 37)
- **PASS** deepseek-v3: total params within 2 %
- qwen3-235b-a22b: total 235.1 B (published 235), active 22.2 B (published 22)
- **PASS** qwen3-235b-a22b: total params within 2 %
- kimi-k2: total 1028.5 B (published 1040), active 35.0 B (published 32)
- **PASS** kimi-k2: total params within 2 %
- gpt-oss-120b: total 116.8 B (published 116.8), active 5.7 B (published 5.1)
- **PASS** gpt-oss-120b: total params within 2 %
- glm-4.5: total 352.8 B (published 355), active 33.6 B (published 32)
- **PASS** glm-4.5: total params within 2 %
- qwen3-coder-480b: total 480.2 B (published 480), active 35.5 B (published 35)
- **PASS** qwen3-coder-480b: total params within 2 %
- llama4-maverick: total 400.7 B (published 400), active 17.2 B (published 17)
- **PASS** llama4-maverick: total params within 2 %
- kimi-k3.1-pro: total 2780.8 B (published 2780), active 106.7 B (published 104)
- **PASS** kimi-k3.1-pro: total params within 2 %
- DeepSeek-V3 and Kimi K2 active counts are high by ~3-5 B because MLA is approximated by GQA (see models.py); totals within ~1 %.
- kimi-k3.1-pro: published total is the safetensors count (2,780.1 B incl. a 0.4 B vision encoder, not modelled); active is high by ~3 B for the same MLA-as-GQA reason.
- gpt-oss-120b active count is high by ~0.6 B: published 5.1 B excludes the embedding table, which is counted here.

## 3. Our builder + network model reproduces GenZ native (config A)

- **PASS** Llama-70B decode B=1 ctx=2048+512 TP=4: ours 2.8706 ms vs GenZ decode_modeling 2.8706 ms
- **PASS** Llama-70B decode B=16 ctx=8192+1024 TP=8: ours 2.6638 ms vs GenZ decode_modeling 2.6638 ms
- **PASS** Config A collectives == GenZ native collective_times.py (decode and prefill)

## 4. Two-level collective model

- **PASS** 4-GPU AR 64 MiB, NVLink: 73.6 us (hand calc 73.6)
- **PASS** 4-GPU AR 64 MiB, Plaid K4 direct: 14.5 us (hand calc 14.5)
  - if the 3 links shared ONE 2.5 TB/s interface it would be 41.4 us; as a ring over 2.5 TB/s links 41.6 us. The model uses neither (each peer has its own link).
- **PASS** Bandwidth term: NVLink 67.1 us vs K4 13.4 us -> 5.0x faster on package
- **PASS** TP=8 spans 2 packages (4 GPUs each)
- **PASS** EP=4 at stride 4 (TP=4 inside) gets no on-package peers
- **PASS** EP=8 at stride 2 has 2 peers per package
- **PASS** 8-GPU AR uses both levels: intra 13.5 us + inter 11.7 us (+6 us start-up) = 31.2 us vs NVLink 86.8 us
- **PASS** Start-up per level: 8-GPU AR on Plaid pays 6 us (package + switch), on A 5 us; 4-GPU AR inside a package pays 1 us
- **PASS** A2A spanning both levels runs them in parallel: pays max start-up = 5 us
- **PASS** A2A whose peers are all in other packages is unchanged by Plaid
  - small (16 KiB) 4-GPU AR: NVLink 6.52 us, Plaid 1.10 us -- both dominated by the fixed start-up (5 us across the switch, 1 us on the package).

## 5. Memory capacity enforcement

- **PASS** Llama-405B BF16 on TP=2: 406 GB weights/GPU -> fits 576 GB (B) but not 288 GB (A)
- **PASS** Llama-70B TP4 8K ctx max batch: A 362, B 772 (> 2x, since weights are a fixed cost)

## 6. MoE routed-expert traffic (fix over GenZ's same-K-experts assumption)

- DeepSeek-V3, EP=8, decode batch 1: 1.0 of 32 local experts touched per step
- DeepSeek-V3, EP=8, decode batch 8: 7.2 of 32 local experts touched per step
- DeepSeek-V3, EP=8, decode batch 64: 27.8 of 32 local experts touched per step
- DeepSeek-V3, EP=8, decode batch 256: 32.0 of 32 local experts touched per step
- **PASS** DeepSeek-V3 TPOT grows with batch as more experts are read: B=1 2.95 ms, B=256 6.39 ms

## 7. Sliding-window / chunked attention

- **PASS** gpt-oss-120b KV at 128K, TP4: 1.209 GB (hand calc 1.209; windowed layers hold only 128 tokens)
- **PASS** Llama 4 Maverick KV at 128K, TP4xEP2: 0.956 GB (hand calc 0.956; 36 of 48 layers chunked to 8K)
- **PASS** gpt-oss-120b TPOT still grows with context via its full-attention layers: 32K 0.86 ms, 128K 0.91 ms

## 7b. Kimi K3.1 Pro: linear (KDA) + sparse (DSA) attention

- **PASS** Kimi K3.1 Pro cache at 128K, TP4xEP2: 2.646 GB (hand calc 2.646; KDA state is fixed at 29 MB, only 24 of 93 layers grow with context)
- **PASS** Kimi K3.1 Pro decode attention grows only through the DSA indexer (top-2048 attention and KDA state are fixed): attention 32K 0.015 ms, 128K 0.05 ms; TPOT 5.62 -> 5.66 ms

## 8. First-order behaviour

- **PASS** Memory-bound decode speeds up with 2x HBM BW: TPOT A 2.88 -> B 1.97 ms
- **PASS** Compute-bound prefill work is unchanged by HBM BW: A 4555 ms, B 4555 ms of compute-bound ops
- **PASS** Prefill TP=4 comm on package: A 1384.0 ms -> C 276.8 ms
- **PASS** Utilisations bounded: prefill MFU 0.74, decode HBM 0.75

## Result

All checks passed.
