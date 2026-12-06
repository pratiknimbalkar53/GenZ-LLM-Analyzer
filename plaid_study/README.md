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
| `models.py` | Model configs (10 models) and layer builders (MoE, DeepSeek, sliding-window, and Kimi K3.1 linear/sparse-attention handling, see below) |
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
- **Latency is per algorithm step.** GenZ charges link latency once per step or hop, not once per collective. NVLink per-hop latency is 0.25 µs, the value GenZ uses for its Blackwell NVLink-5 systems.
- **Fixed start-up cost per collective, charged per network level.** Every AllReduce, AllGather and All-to-All also pays a fixed start-up cost: the α term of the α–β (Hockney) model. It covers kernel launch, inter-GPU barriers and flag handshakes, and doesn't shrink with bandwidth. GenZ uses one value, 5 µs, everywhere. This study uses:
  - **5 µs for a collective across the NVLink switch** (GenZ's value; NCCL-class collectives). Config A always pays this.
  - **1 µs for a collective inside a Plaid package.** The four GPUs are joined by direct 50 ns links, and barrier cost grows with group size. Published low-latency AllReduce kernels reach 2.4 µs on 4 GB200s against a measured floor of about 1.4 µs, so 1 µs assumes a purpose-built on-package collective.
  - A collective pays the start-up of each level it uses. The two-level AllReduce and AllGather run the levels one after the other, so they pay both (1 + 5 = 6 µs, more than A's 5 µs). All-to-All runs both levels at once and pays the larger (5 µs). Pipeline sends pay none, as in GenZ.
  - The previous uniform 5 µs is kept as a sensitivity case (section 6).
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
- A 4-GPU AllReduce of 64 MiB takes 73.6 µs on NVLink and 14.5 µs on the package (including 5 µs and 1 µs of start-up); both match hand calculations. The 14.5 µs is not what a ring or a shared interface would give (≈41 µs).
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

7. **Linear and sparse attention (Kimi K3.1 Pro).** 69 of its 93 layers use Kimi Delta Attention, a linear attention whose cache is a fixed 96 × 128 × 128 state per layer per sequence. Decode reads and writes that state once per token. Prefill uses the chunked form, approximated as attention over a 192-key span (a 64-token chunk plus the 128-wide state). The other 24 layers use MLA with DeepSeek Sparse Attention: a 32-head indexer scores every cached token, and attention reads only the top 2,048. Their KV cache still holds every token (576 elements for MLA plus a 128-element indexer key). The capacity check uses these sizes directly (`kv_elems_linear` in `models.py`, `sanity.py` §7b). The state is held at the study precision, like the KV cache.

8. **Latent MoE (Kimi K3.1 Pro).** Routed experts work in a 3,584-wide latent: the 7,168-wide hidden state is projected down before routing and back up after. Expert All-to-All payloads are therefore half as wide. The latent projections are replicated on each TP rank. With TP > 1 the routed output is AllReduced in the latent before its norm, an extra collective per layer on top of the full-width AllReduce for the shared experts.

The builder reproduces GenZ's own `decode_modeling` latency for Llama-70B to four decimal places.

### Models

The brief's four models, plus six more added so the study covers today's most-deployed open-weight frontier models:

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
| **Kimi K3.1 Pro** | 2.78 T / 104 B MoE | Largest open model (released November 2026): 5.6 TB of BF16 weights, so it can't fit in fewer than 20 Rubin GPUs. Hybrid linear/sparse attention keeps its cache small. | Config from Hugging Face. 69 KDA + 24 MLA/DSA layers; 896 experts top-16 in a 3,584-wide latent + 2 shared; 1 dense layer. Released with MXFP4 expert weights; evaluated at BF16/FP8 like the others. Vision encoder ignored. |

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
| Kimi K2, Kimi K3.1 Pro | TP4·EP2·PP3 (24 GPUs, so BF16 weights leave room for KV cache on A) |

All improvements are given as **× vs A** (A = 1.0×): "1.5× faster" means the time is A's time ÷ 1.5, and "2× throughput" means twice as many tokens/s. Latency speed-ups are geometric means over every batch × context point that fits on configuration A. Full numbers are in `results/tables/improvement_summary.csv` and `slo_tiers.csv`; see also plots `08` and `09`.

### Interactivity targets (tokens/s per user)

"Best throughput" is only meaningful at a stated per-user speed. Any system can raise its total tokens/s by batching more users and making each one wait longer. Current industry practice, as of late 2026:

| Source | Per-user speed it uses | TPOT equivalent |
|---|---|---|
| MLPerf Inference, Llama 2 70B *interactive* | ≥ 25 tok/s (40 ms TPOT limit) | 40 ms |
| MLPerf Inference, Llama 3.1 405B *interactive* (as reported by NVIDIA) | ≈ 12.5 tok/s (80 ms TPOT limit) | 80 ms |
| SemiAnalysis InferenceMAX v1 headline (Blackwell vs H200, 2025) | 50 tok/s | 20 ms |
| NVIDIA cost-per-token comparison, GB200 NVL72 vs H200 | ≈ 75 tok/s | 13 ms |
| NVIDIA EAGLE speculative-decoding results; InferenceX GB300 frontier points (GLM-5 ~88, GB300 ~116) | ≈ 100 tok/s | 10 ms |
| InferenceMAX "most practical" range for GPT-OSS-120B | 150–200 tok/s | 5–7 ms |
| Vera Rubin NVL72 agentic (AgentX) comparisons, 2026 (vendor / preview data) | 160–200+ tok/s | 5–6 ms |

MLPerf's limits are loose pass/fail floors, not operating targets. Chat services sit around 50 tok/s per user. Reasoning and agentic workloads generate thousands of hidden tokens per answer, so the industry has moved to about **100 tok/s/user**, with Rubin-generation agentic-coding comparisons at 150–200+.

**This study therefore uses four tiers:**
- **50 tok/s/user**: chat floor.
- **100 tok/s/user**: primary target, reasoning and agentic serving. Every "best throughput" number below uses this unless noted.
- **200 tok/s/user**: premium agentic coding.
- **400 tok/s/user**: stretch tier, about twice today's premium agentic serving, to show where the trend leads.

Sources: MLCommons/NVIDIA MLPerf posts, SemiAnalysis InferenceMAX/InferenceX, NVIDIA technical blogs (searched December 2026; NVIDIA and SemiAnalysis pages could not be fetched directly from this environment, so figures are from search summaries).

Plot `09` shows the advantage over A continuously from 25 to 3,200 tok/s/user.

**Caveat:** the industry's 100–200 tok/s/user figures are usually reached *with* speculative decoding or multi-token prediction, which GenZ doesn't model. Here every tier is plain one-token-per-step decode, so the 200 and 400 tiers are harder bars than they are in production. The shaded band in plots `01` and `09` marks the 50–200 industry range.

### Summary

| vs. A | Time per output token | Time to first token | Best throughput at ≥50 tok/s/user | **at ≥100 tok/s/user** | at ≥200 tok/s/user | at ≥400 tok/s/user |
|---|---|---|---|---|---|---|
| **B: 2× HBM** | 1.21–1.74× faster | 1.00–1.05× | 1.4–3.5× | **1.9–4.4×** | 2.0–8.5× | 2.0–5.4× |
| **C: Plaid links** | 1.12–1.78× faster | 1.10–1.42× faster | 1.00–1.32× | **1.00–2.62×** | 1.0–3.1× | 1.0–2.9× |
| **D: Full Plaid** | 1.73–2.95× faster | 1.10–1.48× faster | 1.7–3.8× | **1.9–6.5×** | 2.0–17× | 2.0–16× |

Ranges cover all ten models in both BF16 and FP8, at 72 GPUs with 8K context. Kimi K3.1 Pro sets the top of the 100 tok/s/user column for C (2.6×) and D (6.5×); without it, those would be 1.81× and 4.9×. Collective start-up is 1 µs inside a package and 5 µs across the NVLink switch (see Method). Under GenZ's original flat 5 µs, C's TPOT gain would be 1.04–1.15× and D's 1.41–1.85× (Kimi K3.1 Pro, run separately: C 1.08–1.11×, D 1.51–1.60×); the throughput columns change much less.

**The faster the per-user target, the bigger Plaid's advantage.** A must shrink its batch to keep each user fast, while D can keep large batches at the same speed. Near the top of A's speed range the ratio grows very large: Llama 405B FP8 reaches 200 tok/s/user on A only at batch 32 (19K tok/s for the rack), against 334K tok/s on D, which is 17×. Llama 405B in BF16 can't reach 200 tok/s/user on A at all (A tops out at 171), while D reaches 320. Nor can Kimi K3.1 Pro in BF16 (A tops out at 199, D reaches 500).

**The 400 tok/s/user stretch tier.** D beats A by 2.0–15.8× in the 15 of 20 model/precision cases where both reach 400. Kimi K3.1 Pro reaches 400 only with the package links: A tops out at 280 tok/s/user and B at 367 in FP8, while C reaches 500 and D 830 (in BF16 only D reaches it). Llama 405B reaches 400 on no configuration (D tops out at 320 in BF16 and 385 in FP8, because its TP16–32 layouts pay 1 + 5 µs per collective), and A can't reach it for GLM-4.5 in BF16 (A tops out at 372). To get there, A mostly drops to TP1 with nine pipeline stages at batch 16, which avoids collectives altogether. Where D does the same (Kimi K2 FP8, for example), the gain is capacity alone, about 2×. Where D's extra memory and 1 µs on-package collectives let it run TP4 inside one package at batch 64–256, it pulls far ahead: in FP8, Llama 70B 6.8× and Qwen3-235B 5.8×; in BF16, Llama 70B 16× and GPT-OSS-120B 8×. Full numbers are in `slo_tiers.csv`.

**Plot `09` is jagged at high targets.** The sweep's batch and parallelism grid is discrete, and the best layout switches abruptly near each configuration's ceiling.

### 1. HBM bandwidth drives decode speed

Generating tokens is memory-bound: every step re-reads the weights and KV cache. Decode compute utilisation is only 1–5% on every configuration.

Doubling HBM bandwidth cuts the memory part of each step roughly in half. TPOT doesn't halve because communication time stays the same (plot `07a`). The largest gains are on Llama 405B (1.62–1.74× faster), where weight reads dominate.

The smallest gains are on Qwen3-235B (1.21–1.29×). It is a sparse MoE with small experts and runs five collectives in each of its 94 layers, so communication is a bigger share of each step.

### 2. HBM capacity drives throughput

At the same parallelism, 576 GB lets each replica hold 2.1–5.2× more concurrent sequences (5.2× for Kimi K3.1 Pro in BF16, whose weights take 236 of A's 288 GB at TP4·EP2·PP3; 2.1–3.2× for the other models). For example, Llama 70B at TP4 with 8K context goes from 362 to 772 sequences (`capacity.csv`).

When the parallelism can also change, the extra capacity lets the model run on fewer GPUs per replica, so the rack holds more replicas. At 100 tok/s/user in FP8 (`slo_tiers.csv`):

| Model | Layout on A | Layout on D |
|---|---|---|
| Llama 70B | TP4 (18 replicas) | TP2 (36 replicas) |
| DeepSeek-V3, Kimi K2, GLM-4.5, Qwen3-Coder | TP8 (9 replicas) | TP4 (18 replicas) |
| Qwen3-235B, Llama 4 Maverick | TP4 | TP2 |
| Kimi K3.1 Pro | EP4·PP3 (6 replicas, batch 32) | TP16 (4 replicas, batch 256) |

That roughly doubles rack throughput or more. In BF16, DeepSeek-V3 doesn't fit on 4 Rubin GPUs at all, but does fit on 4 Plaid GPUs (plot `06`).

### 3. The Plaid package speeds prefill, and decode when collectives stay on the package

Prefill sends large tensor-parallel AllReduces, which is where link bandwidth matters. With TP inside the package, those collectives run about 5× faster.
- TTFT improves 1.10–1.42×.
- The communication part of prefill shrinks by up to 5×. Llama 70B FP8 at TP4, batch 32, 8K context goes from 347 ms to 69 ms of communication.

Decode collectives are small, so their cost is mostly the fixed start-up, not bandwidth. A collective inside a package starts in 1 µs instead of 5 µs, so on its own C makes TPOT 1.12–1.78× faster.
- The gain is largest where tensor parallelism stays inside the package and memory time is small: GPT-OSS-120B 1.50–1.78×, Llama 70B 1.29–1.49×.
- It is smallest where expert-parallel All-to-All still crosses packages and pays 5 µs: DeepSeek-V3 1.18–1.24×, Qwen3-Coder 1.19–1.26×.
- Under GenZ's flat 5 µs, C would give only 1.04–1.15×. Much of the decode gain therefore rests on building a fast on-package collective (see limitation 3).

### 4. TP placement: one package for decode, two for prefill

Spanning two packages (TP8) and staying in one (TP4) favour different phases (`tp_placement.csv`, FP8, batch 32, 8K context):
- **Prefill gains more at TP8.** The hierarchical AllReduce keeps three quarters of its bytes on the package links.
- **Decode gains more at TP4.** A collective inside one package pays only the 1 µs start-up; across two it pays 1 + 5 µs, more than A's 5 µs.

| Model | Placement | TTFT, C vs A | TPOT, C vs A |
|---|---|---|---|
| Llama 405B | TP4 | 1.21× | **1.23×** |
| Llama 405B | TP8 | **1.37×** | 1.12× |
| Qwen3-235B | TP4 | 1.19× | **1.34×** |
| Qwen3-235B | TP8 | **1.49×** | 1.16× |

Across all parallelism choices at 8K context, D raises the maximum per-user speed by 1.7–3.8× (`improvement_summary.csv`, `*_max_tok_s_user`). On D the fastest layouts keep every collective inside one package (TP4 or EP4). Llama 405B is the exception: its weights need TP16–32, every collective then pays 1 + 5 µs, and it gains least:

| Model (BF16) | A | D |
|---|---|---|
| Llama 405B | 171 tok/s | 320 tok/s (1.9×) |
| Llama 70B | 436 tok/s | 906 tok/s (2.1×) |
| DeepSeek-V3 | 472 tok/s | 1,315 tok/s (2.8×) |

### 5. Memory and links compound

D is better than B or C alone at nearly every point. The two improvements remove different bottlenecks:

- Memory bandwidth shrinks the memory-bound part of each step.
- The package shrinks the communication part.

Once memory time has been halved, the remaining communication time is a bigger share of the step, so removing it helps more. At 100 tok/s/user, D's lead over B is largest on Llama 405B (FP8 3.7× vs 2.1×, BF16 4.1× vs 3.1×) and Kimi K2 (FP8 4.4× vs 3.9×).

### What the added models show

- **Kimi K2 shows the biggest capacity effect.** At 100 tok/s/user, D gives 4.0× A's throughput in BF16 and 4.4× in FP8. Its weights are 2.06 TB in BF16.
  - On A in FP8, the best layout is TP8 with 9 replicas.
  - On D it is TP4 with 18 replicas at twice the batch.
  - At the 50 tok/s/user chat tier in BF16 the gap is 3.8×. There, A needs TP16, so the rack holds only 4 replicas and 8 GPUs sit idle, while D fits the model in 4 GPUs (514 GB of weights per GPU).
- **The Plaid package helps Llama 4 Maverick and GPT-OSS-120B prefill the most.** Both have little compute per token (17 B and 5 B active) relative to their hidden-state AllReduces, so prefill is unusually communication-heavy.
  - Llama 4 Maverick TTFT: C 1.29–1.42×, D 1.33–1.48×.
  - GPT-OSS-120B TTFT: C 1.21–1.30×, D 1.25–1.36×.
  - Llama 4 Maverick FP8, 32K-prompt prefill: NVLink communication shrinks 2.8×, from 20.7 ms to 7.4 ms (4.1 ms NVLink + 3.3 ms on-package), in a 46 ms step (plot `07b`).
- **GPT-OSS-120B is the fastest model per user**: up to 3,600 tok/s/user on A and 7,200 on D in FP8 (2.0×). Even at 100 tok/s/user it runs at TP1, so the package can't help it (C 1.00×) and D's 1.9–2.1× comes entirely from HBM.
- **Sliding-window attention multiplies capacity at long context.** GPT-OSS-120B (half its layers windowed to 128 tokens) and Llama 4 Maverick (3/4 of layers chunked to 8K) need far less KV cache at 128K. Llama 4 Maverick at batch 1 fits its full 1M-token context in every configuration.
- **Kimi K3.1 Pro gains the most of any model: 6.0× at 100 tok/s/user in FP8 and 6.5× in BF16.** It has 2.78 T parameters (5.6 TB in BF16, at least 20 Rubin GPUs just for weights), but light attention: 69 of 93 layers use linear attention with a fixed state, and the rest attend to their top 2,048 tokens, so its cache is only tens of MB per sequence.
  - Its cost is the experts. With 16 of 896 experts per token, batch 256 touches nearly every expert, so each GPU rereads almost all its weights every step.
  - That squeezes A from both sides. Narrow replicas (12–24 GPUs) are HBM-bound; wide ones (32–64 GPUs) spend 5–9 ms per token on communication, mostly expert All-to-All. A's best at 100 tok/s/user is EP4·PP3 at batch 32: 21K tok/s for the rack.
  - D has twice the HBM bandwidth, and the package links carry three quarters of the TP traffic, so it runs TP16 at batch 256 at 123 tok/s/user: 126K tok/s.
  - Both levers matter: B alone gives 2.7–2.9× and C alone up to 2.6×. TPOT at the reference layout: B 1.32–1.43×, C 1.24–1.34×, D 1.93–1.94×.
  - Top per-user speed: 280 tok/s on A and 830 on D in FP8; 199 and 500 in BF16.
- **GLM-4.5 and Qwen3-Coder** behave like the other wide MoEs (DeepSeek-V3, Qwen3-235B).
  - TPOT: B 1.25–1.42× faster, D 1.74–1.81×.
  - Throughput at 100 tok/s/user: D 2.5–3.5×.
  - GLM-4.5's 92 layers make it the model most limited by the fixed per-collective overhead. Its maximum per-user speed is the lowest of the MoEs (372 tok/s on A in BF16).

### 6. Sensitivity: collective start-up cost (`sensitivity_collective_overhead.csv`)

Decode collectives are small, so the fixed start-up per collective (the α term) decides most of their cost. This study uses 1 µs inside a package and 5 µs across the NVLink switch. Other choices, at the reference parallelism, FP8, 8K context, batch 1 and 64:

| TPOT speed-up vs A | GenZ flat 5 µs (previous results) | **1 µs package / 5 µs switch (used)** | 1 µs everywhere | 0 µs |
|---|---|---|---|---|
| Qwen3-235B FP8, batch 1: C | 1.20× | **1.60×** | 1.52× | 2.91× |
| Qwen3-235B FP8, batch 1: D | 1.24× | **1.67×** | 1.68× | 4.02× |
| All models, D (range) | 1.24–1.78× | **1.67–5.02×** | 1.68–2.21× | 2.04–5.07× |

- The top of the 1/5 µs range, 5.02×, is GPT-OSS-120B at batch 1, where start-up is nearly the whole decode step.
- "1 µs everywhere" can give *smaller* gains than the baseline, because A gets faster too.
- Straggler wait (ranks arriving late to a collective) isn't modelled. It grows with group size, so it would cost A's wider TP groups more.

**Measuring real start-up on NVLink 6 and on Plaid's links is the most valuable next step.** The 1 µs on-package figure carries much of D's decode gain.

### 7. Sensitivity: on-chip memory bandwidth (`sensitivity_onchip_bw.csv`)

GenZ charges FlashAttention's on-chip score tiles at a generic 18 TB/s SRAM bandwidth, which is slower than Rubin's HBM. In long-context prefill this makes attention look memory-bound, and the same cost appears in every configuration.

With unconstrained on-chip bandwidth:
- Absolute TTFT at 32K–128K drops by 1.5–2.5×.
- Plaid's relative TTFT gain rises, e.g. Llama 70B at 128K from 1.05× to 1.15×.
- Decode is unaffected.

## Limitations (not silently approximated)

1. **ASTRA-sim is not used.** The two-level network is an explicit analytical model, documented above. Switch contention, congestion and link-level scheduling aren't simulated; the NVLink switch is assumed non-blocking, as the brief specifies.
2. **No overlap between compute and communication.** All operators run in sequence (a GenZ assumption). This overstates communication's share and therefore slightly overstates C's benefit in prefill.
3. **Collective start-up cost is assumed, not measured.** 5 µs across the NVLink switch and 1 µs inside a package. The 1 µs needs a purpose-built on-package collective. Straggler wait (ranks arriving late to a collective) isn't modelled; it grows with group size, so it would cost A's wider TP groups more (see sensitivity 6).
4. **Approximated MLA attention (DeepSeek-V3, Kimi K2).** MLA is approximated (see above). Per-GPU KV with TP is assumed to be split 2 ways, which sits between real TP-attention (fully replicated) and DP-attention.
   - **GPT-OSS-120B** is evaluated at BF16/FP8, not its native MXFP4 expert weights, and its attention sinks are ignored.
   - **Llama 4** chunked attention is modelled as a sliding window of the chunk size, which slightly overstates its attention cost.
   - The MTP / speculative-decoding heads of DeepSeek-V3, Kimi K2 and GLM-4.5 are not modelled.
5. **Idealised MoE routing.** Routing is uniform and perfectly balanced, with no expert load imbalance. EP All-to-All volumes follow GenZ's convention.
6. **Long context limits.** Qwen3 beyond 32K assumes YaRN rope scaling. 128K input + 1K output slightly exceeds the 128K maximum of Llama 3.1, Qwen3-235B, Kimi K2, GPT-OSS and GLM-4.5; these rows are flagged `exceeds_model_max_len`.
7. **"Best throughput" is capped by the swept batch range** (max 256 per replica). At the 50 and 100 tok/s/user tiers most configurations' optimum sits at batch 256, so absolute best-throughput numbers would rise with larger batches. The A–D comparison at that cap is still like-for-like.
10. **No speculative decoding or multi-token prediction.** Industry per-user speeds of 100–200 tok/s usually rely on these. Every tier here is reached with plain decode, which is harder; with speculation, every configuration would reach higher per-user speeds at the same batch.
8. **No memory headroom.** Nothing is reserved for activations or runtime buffers. Maximum batch and context are therefore optimistic by the same margin for all configurations.
9. **No serving-system effects.** There is no scheduler, continuous batching or chunked prefill. Each point is one static batch.
