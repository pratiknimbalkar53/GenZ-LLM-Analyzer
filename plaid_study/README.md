# Plaid four-GPU package vs. NVIDIA Rubin: inference performance study

This study uses the GenZ/ECHELON analytical model in this repository to estimate how much three changes improve LLM inference on a Rubin-class GPU system:

- **2× HBM capacity**
- **2× HBM bandwidth**
- **Plaid's direct on-package GPU-to-GPU links**

Compute is kept identical throughout. The study covers performance only: no power or cost.

The original GenZ source is untouched. Everything for this study lives in `plaid_study/`.

## How to reproduce

```bash
pip install -r requirements.txt && pip install -e .
python -m plaid_study.sanity      # checks; writes results/sanity_report.md + hardware_configs.json
python -m plaid_study.sweep       # ~10 min on 4 cores; writes results/raw/sweep_replica.csv.gz
python -m plaid_study.analysis    # tables (results/tables/*.csv) and plots (results/plots/*.png)
```

| File | What it holds |
|---|---|
| `hardware.py` | Rubin and Plaid GPU specs, link levels, configurations A–D, unit conversions |
| `collectives.py` | Two-level (package + NVLink switch) collective communication model |
| `models.py` | Model configs (9 models) and layer builders (MoE, DeepSeek and sliding-window handling, see below) |
| `engine.py` | Evaluates one operating point on A–D using GenZ's operator roofline |
| `sanity.py`, `sweep.py`, `analysis.py` | Checks, the parameter sweep, tables and plots |
| `results/hardware_configs.json` | Machine-readable hardware configurations |
| `results/raw/sweep_replica.csv.gz` | 289,920 raw result rows (one model replica × point × config) |
| `results/tables/`, `results/plots/` | Derived tables (CSV) and figures (PNG) |

## The four configurations

| | HBM per GPU | GPU-to-GPU network |
|---|---|---|
| **A: Standard Rubin** | 288 GB, 19.2 TB/s | NVLink 6 switch, 3 TB/s bidirectional per GPU |
| **B: 2× HBM** | 576 GB, 38.4 TB/s | same as A |
| **C: Plaid interconnect** | 288 GB, 19.2 TB/s | K4 package links + the same NVLink 6 switch |
| **D: Full Plaid** | 576 GB, 38.4 TB/s | K4 package links + the same NVLink 6 switch |

All four use the same compute: BF16 4 PFLOPS and FP8 17.5 PFLOPS dense per GPU. The Plaid package is 4 GPUs fully connected by 6 links, so each GPU has 3 links. Each link carries 2.5 TB/s per direction (5 TB/s bidirectional) with 50 ns one-way latency, which gives each GPU 15 TB/s of on-package bandwidth. Every GPU also keeps its full NVLink 6 port.

System sizes are 4, 8, 16, 32 and 72 GPUs. 72 GPUs is an NVL72 rack, or 18 Plaid packages.

**Spec source.** The Rubin numbers are the ones given in the study brief. nvidia.com was unreachable from the build environment, so they were **not re-checked against NVIDIA's page**. Two things to confirm:

- **NVLink 6 bandwidth.** NVIDIA's public material has quoted 3.6 TB/s per GPU; the brief says 3 TB/s.
- **FP8/BF16 ratio.** The brief gives 17.5 vs 4 PFLOPS, a 4.4× ratio. The usual ratio is 2×. This only affects the FP8 results.

Changing any of these is a one-line edit in `hardware.py`.

## Modelling choices, and what was checked

### Units (verified in `sanity.py` §1)

- **Bandwidth units.** GenZ reads "GB/s" as 2³⁰ bytes per second. Passing 19,200 directly would overstate HBM bandwidth by 7.4%. All bandwidths are therefore converted from decimal TB/s.
- **Capacity units.** Capacity is taken as GiB, the same convention as GenZ's built-in systems. HBM4 stacks are binary-sized.
- **Link bandwidth is per direction.** GenZ's own H100 (450) and B100 (900) entries match NVLink 4 and 5 per-direction bandwidth. Rubin NVLink 6 is therefore entered as 1.5 TB/s per direction, and each Plaid link as 2.5 TB/s per direction.
- **Latency is per algorithm step.** GenZ charges link latency once per step or hop, not once per collective. GenZ also adds a fixed **5 µs start-up overhead to every AllReduce, AllGather and All-to-All**; this is kept for all configurations. NVLink per-hop latency is 0.25 µs, the value GenZ uses for its Blackwell NVLink-5 systems.
- **Precision.** GenZ doubles throughput for FP8 relative to its base FLOPS value. The base value is set so the effective peak is exactly 4 PF in BF16 and 17.5 PF in FP8. In FP8 runs, weights, KV cache, activations and collective payloads are all 1 byte.
- **Efficiencies.** Compute, memory and communication efficiency are all 1.0, which is the GenZ default.

### Two-level interconnect (verified in §3–4)

**GenZ's built-in backends can't represent the package.**
- The native backend has one bandwidth and one latency per GPU, so it cannot express a K4 package plus a switch.
- The ASTRA-sim backend could in principle, but it is **not runnable in this checkout**. The simulator binary and the `chakra` trace tool aren't present, `protoc` is missing, and the wrapper hard-codes the original author's home-directory paths.

**So `collectives.py` implements the hierarchy explicitly.**

**Placement.** Parallel ranks are placed TP-innermost, then EP, then PP, then DP. Each communication group therefore knows how many of its members share a package.

**AllReduce** runs in three sequential phases:
1. ReduceScatter inside the package. Each GPU sends 1/p of the data to each of its p−1 peers, each on its **own** link.
2. AllReduce of that shard across packages over NVLink. All local GPUs do this in parallel on their own ports.
3. AllGather inside the package.

**All-to-All** sends package-local traffic over the K4 links while remote traffic goes over NVLink, at the same time.

**Pipeline sends** use the package link when both stages share a package.

**Checks.**
- A 4-GPU AllReduce of 64 MiB takes 73.6 µs on NVLink and 18.5 µs on the package; both match hand calculations. The 18.5 µs is not what a ring or a shared 5 TB/s interface would give (≈45 µs).
- With the package level removed, the model reproduces GenZ's native collective times exactly.

**Conservative choices.** Package and NVLink bandwidth are never pooled for one transfer. NVLink is not used when all peers are inside the package.

### Model building (verified in §2, §3, §6)

GenZ's operator-level roofline (`analysis_model`, `get_summary_table`) is used unchanged. The model layer lists are built in `models.py` because the installed GenZ has these gaps for this study:

1. **MoE decode experts.** GenZ charges every token in a decode batch to the *same* top-K experts. At batch 256 it reads 1 expert per GPU instead of nearly all of them. The builder instead uses the expected number of distinct experts under uniform routing.
2. **DeepSeek-V3 structure.** In prefill and decode, GenZ ignores DeepSeek's 3 dense layers and its shared expert. Its config also sets the shared expert to 18,432 wide; the real model uses 2,048. Both are fixed.
3. **DeepSeek-V3 attention (MLA approximation).** GenZ has no Multi-head Latent Attention. MLA is approximated as GQA with 128 query heads, 2 KV heads and head dimension 144.
   - KV cache per token matches MLA exactly (576 values per layer).
   - Prefill attention FLOPs are within about 10%.
   - Weights are about 5 B parameters high (total 676 B vs 671 B).
4. **Models not in GenZ.** Qwen3-235B-A22B and the five additional models below were added from their published configs. Hugging Face was unreachable, so the configs were entered by hand and every one is checked against its published total parameter count (all within 1.1%, `sanity.py` §2).
5. **Prefill logits.** Logits and the vocabulary AllGather are computed only for the last prompt token. GenZ computes them for every prompt token, which at 128K context is a ~34 GB AllGather per sequence.

6. **Sliding-window and chunked attention.** Layers that only attend to the last W tokens hold only W tokens of KV cache and do only W keys of attention work per query. Both the roofline rows and the memory-capacity check (`max_batch`, `max_context`) account for this (`sanity.py` §7).

The builder reproduces GenZ's own `decode_modeling` latency for Llama-70B to four decimal places.

### Models

The brief's four models, plus five more added so the study covers today's most-deployed open-weight frontier models:

| Model | Total / active params | Why it's included | Modelling notes |
|---|---|---|---|
| Llama 3.1 70B | 70.6 B dense | Brief | GenZ built-in |
| Llama 3.1 405B | 406 B dense | Brief | GenZ built-in |
| DeepSeek-V3 | 671 B / 37 B MoE | Brief | MLA approximated (above) |
| Qwen3-235B-A22B | 235 B / 22 B MoE | Brief | YaRN beyond 32K |
| **Kimi K2** | 1.04 T / 32 B MoE | Largest open model; DeepSeek-V3 architecture scaled to 384 experts. In BF16 its weights alone (2 TB) nearly fill 8 Rubin GPUs, so it stresses capacity hardest. | Same MLA approximation as DeepSeek-V3; 64 heads, 1 dense layer |
| **GPT-OSS-120B** | 117 B / 5.1 B MoE | OpenAI's open model; very sparse (4 of 128 experts), so decode is unusually communication- and overhead-heavy | Half the layers use a 128-token sliding window. Released with MXFP4 expert weights; evaluated here at BF16/FP8 like the others (MXFP4 is not modelled). Attention sinks ignored. |
| **GLM-4.5** | 355 B / 32 B MoE | Leading Chinese agentic/coding model; 92 layers, the deepest here, so per-layer collective overhead matters most | 3 dense layers + 160 experts top-8 + shared expert; MTP head excluded |
| **Qwen3-Coder-480B-A35B** | 480 B / 35 B MoE | Largest Qwen; coding agents run long contexts | 256K native context |
| **Llama 4 Maverick** | 400 B / 17 B MoE | Meta's current open MoE | Alternating dense/MoE (top-1 + shared) layers. 3 of every 4 layers use 8K chunked attention, modelled as an 8K sliding window (an upper bound on its cost). |

### Metric definitions

| Metric | Definition |
|---|---|
| **Batch** | Concurrent sequences per model replica (TP×EP×PP GPUs) |
| **System size** | Replicas = GPUs ÷ replica size, rounded down. Leftover GPUs are idle but counted. |
| **TTFT** | Prefill of the whole batch. With PP, micro-batches are pipelined. |
| **TPOT** | Decode step at the middle of generation (context = input + 512), i.e. the average token. Plain GenZ reports the last token. |
| **Memory fit** | Checked at input + 1,024 tokens: weights + KV cache ≤ HBM. No headroom is reserved for activations or runtime buffers (same as GenZ). |
| **Compute utilisation** | Model FLOPs ÷ (time × peak), per GPU |
| **Memory-BW utilisation** | HBM bytes ÷ (time × HBM bandwidth), per GPU |
| **Runtime breakdown** | Time in operators GenZ classes as compute-bound, time in memory-bound operators, and communication. Communication is split into on-package, NVLink, and fixed start-up. |

## Results in plain English

Unless noted: 72 GPUs, 1K-token output. The "reference parallelism" keeps tensor parallelism inside one Plaid package (TP=4):

| Model | Reference parallelism |
|---|---|
| Llama 70B, GPT-OSS-120B | TP4 |
| Llama 405B | TP4·PP2 |
| DeepSeek-V3, Qwen3-235B, GLM-4.5, Qwen3-Coder, Llama 4 Maverick | TP4·EP2 |
| Kimi K2 | TP4·EP2·PP3 (24 GPUs, so BF16 weights leave room for KV cache on A) |

Speed-ups are geometric means over every batch × context point that fits on configuration A. Full numbers are in `results/tables/improvement_summary.csv`; see also plot `08`.

| vs. A | Time per output token | Time to first token | Best throughput at ≥50 tok/s/user (8K context, any parallelism) |
|---|---|---|---|
| **B: 2× HBM** | 21–74% faster | 0–4% | +41% to +250% |
| **C: Plaid links** | 4–15% faster | 10–41% faster | 0% to +14% |
| **D: Full Plaid** | 41–85% faster | 10–47% faster | +54% to +264% |

The ranges cover all nine models. The four brief models alone give the same results as before; the wider top ends come from the new models, explained in "What the added models show" below.

### 1. HBM bandwidth drives decode speed

Generating tokens is memory-bound: every step re-reads the weights and KV cache. Decode compute utilisation is only 1–5% on every configuration.

Doubling HBM bandwidth cuts the memory part of each step roughly in half. TPOT doesn't halve because communication time stays the same (plot `07a`). The largest gains are on Llama 405B (+62–74%), where weight reads dominate.

The smallest gains are on Qwen3 (+21–29%). It is a sparse MoE with small experts and runs five collectives in each of its 94 layers, so communication is a bigger share of each step.

### 2. HBM capacity drives throughput

At the same parallelism, 576 GB lets each replica hold 2.1–3.2× more concurrent sequences. For example, Llama 70B at TP4 with 8K context goes from 362 to 772 sequences (`capacity.csv`).

When the parallelism can also change, the extra capacity lets the model run on fewer GPUs per replica, so the rack holds more replicas:

- Llama 70B FP8 runs at TP1 instead of TP2.
- DeepSeek-V3 runs at TP2 instead of TP4.

That roughly doubles rack throughput. In BF16, DeepSeek-V3 doesn't fit on 4 Rubin GPUs at all, but does fit on 4 Plaid GPUs (plot `06`).

### 3. The Plaid package helps prefill most

Prefill sends large tensor-parallel AllReduces, which is where link bandwidth matters. With TP inside the package, those collectives run about 5× faster. TTFT improves 10–41%, and the communication part of prefill drops by up to 80%. Llama 70B FP8 at TP4 with batch 32 and 8K context goes from 347 ms to 70 ms of communication.

Decode collectives are small. Their cost is mostly GenZ's fixed 5 µs per-collective start-up, and faster links can't remove that. So on its own, C improves TPOT by only 4–15%.

### 4. The package's value grows with model size and when TP spans packages

At TP8, across two packages, the hierarchical AllReduce still keeps most of the traffic on-package (`tp_placement.csv`). The gain over A is larger than at TP4:

- Llama 405B FP8, batch 32, 8K context: TTFT −27%, TPOT −15% (vs −17% / −5% at TP4).
- Qwen3 FP8 at TP8: TTFT −33%, TPOT −20%.

Across all parallelism choices at 8K context, D raises the maximum per-user speed. The fastest point uses wide TP (TP16–32 on D vs TP8–16 on A), which only pays off once the package makes those collectives cheaper:

| Model (BF16) | A | D |
|---|---|---|
| Llama 405B | 171 tok/s | 348 tok/s |
| Llama 70B | 436 tok/s | 767 tok/s |

### 5. Memory and links compound

D is better than B or C alone at nearly every point. The two improvements remove different bottlenecks:

- Memory bandwidth shrinks the memory-bound part of each step.
- The package shrinks the communication part.

Once memory time has been halved, the remaining communication time is a bigger share of the step, so removing it helps more.

### What the added models show

- **Kimi K2 shows the biggest capacity effect (BF16 best throughput: B +250%, D +264%).** Its BF16 weights are 2.06 TB.
  - On A, the best qualifying layout is TP16, so the rack holds only 4 replicas and 8 GPUs sit idle.
  - On B/D the model fits in 4 GPUs (514 GB of weights per GPU), so the rack holds 18 replicas.
  - In FP8 the weights halve, the effect shrinks, and Kimi K2 behaves like DeepSeek-V3 (+113–115%).
- **The Plaid package helps Llama 4 Maverick and GPT-OSS-120B prefill the most.** TTFT gains: Llama 4 Maverick C +29–41%, D +32–47%; GPT-OSS-120B C +20–26%, D +23–32%. Both have little compute per token (17 B and 5 B active) relative to their hidden-state AllReduces, so prefill is unusually communication-heavy.
  - Llama 4 Maverick FP8, 32K-prompt prefill: NVLink communication drops from 20.7 ms to 7.4 ms (4.1 NVLink + 3.3 on-package), in a 46 ms step (plot `07b`).
- **GPT-OSS-120B is the fastest model per user**: up to 3,600 tok/s/user on A and 7,200 on D in FP8. With 5 B active parameters, D doubles its peak per-user speed.
- **Sliding-window attention multiplies capacity at long context.** GPT-OSS-120B (half its layers windowed to 128 tokens) and Llama 4 Maverick (3/4 of layers chunked to 8K) need far less KV cache at 128K. Llama 4 Maverick at batch 1 fits its full 1M-token context in every configuration.
- **GLM-4.5 and Qwen3-Coder** behave like the other wide MoEs (DeepSeek-V3, Qwen3-235B): B gives +25–42% TPOT and D +44–58%. GLM-4.5's 92 layers make it the model most limited by the fixed per-collective overhead; its maximum per-user speed is the lowest of the MoEs (372 tok/s on A in BF16).

### 6. Sensitivity: fixed collective overhead (`sensitivity_collective_overhead.csv`)

GenZ's 5 µs start-up per collective dominates decode communication and largely decides how much C can help. If both systems had a 1 µs overhead (e.g. well-tuned fused collectives), the TPOT gain from C would grow substantially:

| Workload | 5 µs (GenZ default) | 1 µs | 0 µs |
|---|---|---|---|
| Qwen3 FP8, batch 1: C | +20% | +71% | +191% |
| Qwen3 FP8, batch 1: D | +24% | +91% | 4× |

**The decode results for C should be read as a lower bound.**

### 7. Sensitivity: on-chip memory bandwidth (`sensitivity_onchip_bw.csv`)

GenZ charges FlashAttention's on-chip score tiles at a generic 18 TB/s SRAM bandwidth, which is slower than Rubin's HBM. In long-context prefill this makes attention look memory-bound, and the same cost appears in every configuration.

With unconstrained on-chip bandwidth:
- Absolute TTFT at 32K–128K drops by 1.5–2.5×.
- Plaid's relative TTFT gain rises, e.g. Llama 70B at 128K from +5% to +15%.
- Decode is unaffected.

## Limitations (not silently approximated)

1. **ASTRA-sim is not used.** The two-level network is an explicit analytical model, documented above. Switch contention, congestion and link-level scheduling aren't simulated; the NVLink switch is assumed non-blocking, as the brief specifies.
2. **No overlap between compute and communication.** All operators run in sequence (a GenZ assumption). This overstates communication's share and therefore slightly overstates C's benefit in prefill.
3. **Fixed 5 µs collective overhead** is applied identically to A–D (see sensitivity 6).
4. **Approximated MLA attention (DeepSeek-V3, Kimi K2).** MLA is approximated (see above). Per-GPU KV with TP is assumed to be split 2 ways, which sits between real TP-attention (fully replicated) and DP-attention.
   - **GPT-OSS-120B** is evaluated at BF16/FP8, not its native MXFP4 expert weights, and its attention sinks are ignored.
   - **Llama 4** chunked attention is modelled as a sliding window of the chunk size, which slightly overstates its attention cost.
   - The MTP / speculative-decoding heads of DeepSeek-V3, Kimi K2 and GLM-4.5 are not modelled.
5. **Idealised MoE routing.** Routing is uniform and perfectly balanced, with no expert load imbalance. EP All-to-All volumes follow GenZ's convention.
6. **Long context limits.** Qwen3 beyond 32K assumes YaRN rope scaling. 128K input + 1K output slightly exceeds the 128K maximum of Llama 3.1, Qwen3-235B, Kimi K2, GPT-OSS and GLM-4.5; these rows are flagged `exceeds_model_max_len`.
7. **"Best throughput" is capped by the swept batch range** (max 256 per replica). Every configuration's optimum sits at batch 256, so absolute best-throughput numbers would rise with larger batches. The A–D comparison at that cap is still like-for-like.
8. **No memory headroom.** Nothing is reserved for activations or runtime buffers. Maximum batch and context are therefore optimistic by the same margin for all configurations.
9. **No serving-system effects.** There is no scheduler, continuous batching or chunked prefill. Each point is one static batch.
