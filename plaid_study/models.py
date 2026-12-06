"""Model definitions and layer builders for the Plaid study.

GenZ's own create_full_{prefill,decode}_model() is NOT used because, in the
installed version, it:
  1. builds every layer identically (no DeepSeek dense-first layers),
  2. ignores shared experts in prefill/decode (only the chunked path uses
     the DeepSeek FFN), and sizes routed experts with `intermediate_size`,
  3. in decode, charges every token of a batch to the SAME top-K experts
     (weights of only ceil(K/EP) experts are read per GPU regardless of
     batch), which understates MoE decode memory traffic at batch > 1,
  4. has no Multi-head Latent Attention (MLA) implementation (TODO in
     GenZ/Models/attention.py) and no Qwen3-235B-A22B config.

The builders below reuse GenZ's attention, embedding and Sync row formats
and GenZ operators/roofline unchanged, and fix (1)-(3) explicitly. (4) is
handled with documented approximations / new configs.
"""
from __future__ import annotations

from math import ceil

from GenZ.Models import ModelConfig, ResidencyInfo, OpType, CollectiveType
from GenZ.Models.get_language_model import get_configs
from GenZ.Models.attention import mha_flash_attention_prefill, mha_flash_attention_decode
from GenZ.Models.embedding import input_embedding, output_embedding
from GenZ.parallelism import ParallelismConfig


# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------
# Qwen3-235B-A22B, from the published HF config.json (values entered by hand;
# huggingface.co is unreachable from this environment):
#   hidden 4096, 94 layers, 64 Q heads, 4 KV heads, head_dim 128,
#   128 experts, top-8, moe_intermediate 1536, no shared experts,
#   vocab 151936, native context 32K (131072 with YaRN rope scaling).
QWEN3_235B = ModelConfig(
    model="Qwen/Qwen3-235B-A22B",
    hidden_size=4096, num_attention_heads=64, num_key_value_heads=4, head_dim=128,
    num_decoder_layers=94, num_ffi=2,
    intermediate_size=1536, moe_intermediate_size=1536,
    num_experts=128, expert_top_k=8,
    vocab_size=151936, max_model_len=131072, hidden_act="silu",
)

# DeepSeek-V3 (671B total / 37B active). GenZ's bundled config sets the
# shared-expert width to 18432 (it is 2048 in the real model) and models
# attention as GQA with head_dim 56 (KV cache 224 elem/token/layer vs. 576
# for MLA). Corrected here:
#   * routed + shared expert width 2048, 1 shared expert, first 3 layers dense
#     (intermediate 18432), 256 experts top-8.
#   * MLA approximated as GQA with 128 Q heads, 2 KV heads, head_dim 144:
#       - KV cache 2*2*144 = 576 elements/token/layer  == MLA (512 + 64)
#       - prefill attention FLOPs within ~10 % of MLA (non-absorbed)
#       - attention weights ~268M/layer vs ~187M real (+~5B params, +0.7 %
#         of total weights, ~+13 % of active weights)
#       - with TP*EP >= 2 GenZ shards the 2 KV heads, so per-GPU KV is
#         total/2 -- between MLA-with-TP-attention (fully replicated) and
#         MLA-with-DP-attention (total/(TP*EP)).
DEEPSEEK_V3 = ModelConfig(
    model="deepseek-ai/DeepSeek-V3",
    hidden_size=7168, num_attention_heads=128, num_key_value_heads=2, head_dim=144,
    num_decoder_layers=61, num_ffi=2,
    intermediate_size=18432, moe_intermediate_size=2048,
    num_experts=256, expert_top_k=8,
    n_shared_experts=1, shared_expert_intermediate_size=2048,
    first_k_dense_replace=3,
    vocab_size=129280, max_model_len=163840, hidden_act="silu",
)

# ---- Additional models (configs entered by hand from the published HF
# config.json files; huggingface.co is unreachable here, so every config is
# cross-checked against its published total/active parameter count in
# sanity.py). Two extra attributes are used by the builder below:
#   dense_ffn_layers : number of layers with a dense FFN (rest are MoE)
#   window_layers / window_size : layers whose attention only sees the last
#       `window_size` tokens (sliding-window or chunked-local attention).

# Kimi K2 (moonshotai/Kimi-K2-Instruct): DeepSeek-V3 architecture scaled to
# 384 experts, 64 heads, 1 dense layer. 1.04T total / 32B active. MLA is
# approximated exactly as for DeepSeek-V3 (2 KV heads x 144 -> 576 elem/token).
KIMI_K2 = ModelConfig(
    model="moonshotai/Kimi-K2-Instruct",
    hidden_size=7168, num_attention_heads=64, num_key_value_heads=2, head_dim=144,
    num_decoder_layers=61, num_ffi=2,
    intermediate_size=18432, moe_intermediate_size=2048,
    num_experts=384, expert_top_k=8,
    n_shared_experts=1, shared_expert_intermediate_size=2048,
    first_k_dense_replace=1,
    vocab_size=163840, max_model_len=131072, hidden_act="silu",
)

# GPT-OSS-120B (openai/gpt-oss-120b): 36 layers alternating 128-token sliding
# window and full attention, 128 experts top-4, GQA 64/8, head_dim 64.
# 116.8B total / 5.1B active. Released with MXFP4 expert weights; here it is
# evaluated at the study precisions (BF16 / FP8) like every other model.
# Attention sinks and biases are ignored (negligible cost).
GPT_OSS_120B = ModelConfig(
    model="openai/gpt-oss-120b",
    hidden_size=2880, num_attention_heads=64, num_key_value_heads=8, head_dim=64,
    num_decoder_layers=36, num_ffi=2,
    intermediate_size=2880, moe_intermediate_size=2880,
    num_experts=128, expert_top_k=4,
    vocab_size=201088, max_model_len=131072, hidden_act="silu",
)
GPT_OSS_120B.window_layers, GPT_OSS_120B.window_size = 18, 128

# GLM-4.5 (zai-org/GLM-4.5): 92 layers (first 3 dense), 160 experts top-8 +
# 1 shared, GQA 96/8. 355B total / 32B active (MTP layer excluded).
GLM_45 = ModelConfig(
    model="zai-org/GLM-4.5",
    hidden_size=5120, num_attention_heads=96, num_key_value_heads=8, head_dim=128,
    num_decoder_layers=92, num_ffi=2,
    intermediate_size=12288, moe_intermediate_size=1536,
    num_experts=160, expert_top_k=8,
    n_shared_experts=1, shared_expert_intermediate_size=1536,
    first_k_dense_replace=3,
    vocab_size=151552, max_model_len=131072, hidden_act="silu",
)

# Qwen3-Coder-480B-A35B: 62 layers, 160 experts top-8, GQA 96/8.
# 480B total / 35B active, 256K native context.
QWEN3_CODER_480B = ModelConfig(
    model="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    hidden_size=6144, num_attention_heads=96, num_key_value_heads=8, head_dim=128,
    num_decoder_layers=62, num_ffi=2,
    intermediate_size=2560, moe_intermediate_size=2560,
    num_experts=160, expert_top_k=8,
    vocab_size=151936, max_model_len=262144, hidden_act="silu",
)

# Llama 4 Maverick (17B-128E): 48 layers alternating dense FFN (16384) and MoE
# (128 experts top-1 + 1 shared, 8192 wide); GQA 40/8. 3 of every 4 layers use
# chunked local attention (8192-token chunks), modelled as an 8192-token
# window (upper bound: a token sees 1..8192 earlier tokens of its chunk).
# 400B total / 17B active.
LLAMA4_MAVERICK = ModelConfig(
    model="meta-llama/Llama-4-Maverick-17B-128E",
    hidden_size=5120, num_attention_heads=40, num_key_value_heads=8, head_dim=128,
    num_decoder_layers=48, num_ffi=2,
    intermediate_size=16384, moe_intermediate_size=8192,
    num_experts=128, expert_top_k=1,
    n_shared_experts=1, shared_expert_intermediate_size=8192,
    vocab_size=202048, max_model_len=1048576, hidden_act="silu",
)
LLAMA4_MAVERICK.dense_ffn_layers = 24
LLAMA4_MAVERICK.window_layers, LLAMA4_MAVERICK.window_size = 36, 8192

# Kimi K3.1 Pro (moonshotai/Kimi-K3.1-Pro, config.json and K3 modeling code
# fetched from Hugging Face in December 2026). 2.78T total / ~104B active,
# a post-trained Kimi K3 with the same architecture:
#   * 93 layers. 69 use Kimi Delta Attention (KDA, linear attention): 96 heads
#     x 128, q/k/v/output-gate/out projections, and a fixed per-sequence state
#     of 96 x 128 x 128 per layer instead of a KV cache. 24 (every 4th, plus the
#     last) use MLA with DeepSeek Sparse Attention (DSA): a 32-head x 128
#     indexer scores every cached token and attention reads only the top 2048.
#   * Layer 1 has a dense FFN (33792); the other 92 are latent MoE: hidden 7168
#     is projected to a 3584-wide latent before routing, 896 experts top-16
#     (each 3584 -> 3072 -> 3584) work in the latent, and the result is
#     projected back up. 2 shared experts (2 x 3072) run at full width.
#   * Expert weights ship in MXFP4; like GPT-OSS-120B it is evaluated here at
#     the study precisions (BF16 / FP8). Vision encoder and attention
#     residuals are ignored.
# How it is modelled (see build_rows / kv_elems_linear):
#   * MLA as GQA with 2 KV heads x 144 (576 elem/token), as for DeepSeek-V3,
#     plus the sigmoid output gate. DSA: attention over min(ctx, 2048) keys;
#     indexer = MQA-style score op over the full context (128-elem key cache
#     per token, replicated across TP). The KV cache still holds every token.
#   * KDA decode: the state is read and written once per token (two
#     score-style ops over a 128 x 128 "cache" per head). KDA prefill: chunked
#     form, approximated as attention over a 192-key span (64-token chunk +
#     128-dim state). State is held at the study precision, like KV.
#   * Latent MoE: latent projections replicated on each TP rank; with TP>1
#     the routed output is AllReduced in the latent (3584) before its norm,
#     in addition to the full-width FFN AllReduce for the shared experts.
KIMI_K31_PRO = ModelConfig(
    model="moonshotai/Kimi-K3.1-Pro",
    hidden_size=7168, num_attention_heads=96, num_key_value_heads=2, head_dim=144,
    num_decoder_layers=93, num_ffi=2,
    intermediate_size=33792, moe_intermediate_size=3072,
    num_experts=896, expert_top_k=16,
    n_shared_experts=1, shared_expert_intermediate_size=6144,
    first_k_dense_replace=1,
    vocab_size=163840, max_model_len=1048576, hidden_act="silu",
)
KIMI_K31_PRO.moe_hidden_size = 3584
KIMI_K31_PRO.linear_attn = dict(layers=69, heads=96, head_dim=128, conv=4, prefill_span=192)
KIMI_K31_PRO.sparse_attn = dict(topk=2048, index_heads=32, index_dim=128, q_lora=1536, v_head_dim=128)

MODELS = {
    "llama3.1-70b": get_configs("meta-llama/Llama-3.1-70B"),
    "llama3.1-405b": get_configs("meta-llama/Llama-3.1-405B"),
    "deepseek-v3": DEEPSEEK_V3,
    "qwen3-235b-a22b": QWEN3_235B,
    "kimi-k2": KIMI_K2,
    "gpt-oss-120b": GPT_OSS_120B,
    "glm-4.5": GLM_45,
    "qwen3-coder-480b": QWEN3_CODER_480B,
    "llama4-maverick": LLAMA4_MAVERICK,
    "kimi-k3.1-pro": KIMI_K31_PRO,
}
MODEL_LABELS = {
    "llama3.1-70b": "Llama 3.1 70B",
    "llama3.1-405b": "Llama 3.1 405B",
    "deepseek-v3": "DeepSeek-V3",
    "qwen3-235b-a22b": "Qwen3-235B-A22B",
    "kimi-k2": "Kimi K2",
    "gpt-oss-120b": "GPT-OSS-120B",
    "glm-4.5": "GLM-4.5",
    "qwen3-coder-480b": "Qwen3-Coder-480B",
    "llama4-maverick": "Llama 4 Maverick",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
}


def n_dense_ffn(mc: ModelConfig) -> int:
    if mc.num_experts == 1:
        return mc.num_decoder_layers
    return getattr(mc, "dense_ffn_layers", None) or (mc.first_k_dense_replace or 0)


def _param_count_linear(mc: ModelConfig) -> dict:
    """Parameters of the Kimi K3.1-style model exactly as built below."""
    D, L, V = mc.hidden_size, mc.num_decoder_layers, mc.vocab_size
    la, sa = mc.linear_attn, mc.sparse_attn
    n_kda, n_mla = la["layers"], L - la["layers"]
    P = la["heads"] * la["head_dim"]
    kda = 5 * D * P                                   # q, k, v, gate, out
    H, Hkv, hd = mc.num_attention_heads, mc.num_key_value_heads, mc.head_dim
    mla = D * (H + 2 * Hkv) * hd + H * hd * D + D * H * sa["v_head_dim"] \
        + sa["q_lora"] * sa["index_heads"] * sa["index_dim"] + D * (sa["index_dim"] + sa["index_heads"])
    nd = n_dense_ffn(mc)
    dense = (mc.num_ffi + 1) * D * mc.intermediate_size
    Dm = mc.moe_hidden_size
    expert = (mc.num_ffi + 1) * Dm * mc.moe_intermediate_size
    common = 2 * D * Dm + mc.n_shared_experts * (mc.num_ffi + 1) * D * mc.shared_expert_intermediate_size \
        + D * mc.num_experts
    base = n_kda * kda + n_mla * mla + nd * dense + 2 * V * D
    tot = base + (L - nd) * (mc.num_experts * expert + common)
    act = base + (L - nd) * (mc.expert_top_k * expert + common)
    return {"total_B": tot / 1e9, "active_B": act / 1e9}


def kv_elems_linear(mc: ModelConfig, t: int, e: int):
    """(fixed, per_token) cache elements per sequence on one GPU (whole model,
    before dividing by PP) for the KDA + DSA model: KDA state and short-conv
    state are fixed; MLA latent KV and the indexer key grow with context."""
    tp = t * e
    la, sa = mc.linear_attn, mc.sparse_attn
    Hn = max(ceil(la["heads"] / tp), 1)
    hd = la["head_dim"]
    fixed = la["layers"] * (Hn * hd * hd + (la["conv"] - 1) * 3 * Hn * hd)
    Hkv = max(ceil(mc.num_key_value_heads / tp), 1)
    per_tok = (mc.num_decoder_layers - la["layers"]) * (2 * Hkv * mc.head_dim + sa["index_dim"])
    return fixed, per_tok


def param_count(mc: ModelConfig) -> dict:
    """Analytic parameter counts (for sanity checks against published sizes)."""
    if hasattr(mc, "linear_attn"):
        return _param_count_linear(mc)
    D, L = mc.hidden_size, mc.num_decoder_layers
    attn = D * (mc.num_attention_heads * mc.head_dim + 2 * mc.num_key_value_heads * mc.head_dim) \
        + mc.num_attention_heads * mc.head_dim * D
    emb = 2 * mc.vocab_size * D
    if mc.num_experts == 1:
        ffn = mc.num_ffi * D * mc.intermediate_size + D * mc.intermediate_size
        tot = L * (attn + ffn) + emb
        return {"total_B": tot / 1e9, "active_B": tot / 1e9}
    nd = n_dense_ffn(mc)
    dense = (mc.num_ffi + 1) * D * mc.intermediate_size
    expert = (mc.num_ffi + 1) * D * mc.moe_intermediate_size
    shared = mc.n_shared_experts * (mc.num_ffi + 1) * D * mc.shared_expert_intermediate_size
    moe_total = mc.num_experts * expert + shared + D * mc.num_experts
    moe_active = mc.expert_top_k * expert + shared + D * mc.num_experts
    tot = L * attn + nd * dense + (L - nd) * moe_total + emb
    act = L * attn + nd * dense + (L - nd) * moe_active + emb
    return {"total_B": tot / 1e9, "active_B": act / 1e9}


# ---------------------------------------------------------------------------
# Layer builders. Each element is (genz_row, batch_override_or_None).
# genz_row is GenZ's 8-field format: [name, M, N, D, H, Z, residency/coll, optype]
# ---------------------------------------------------------------------------
def _rep(n):
    return (["Repeat", n, 1, 1, 1, 1, 1, OpType.REPEAT], None)


def _endrep(n):
    return (["End Repeat", n, 1, 1, 1, 1, 1, OpType.ENDREPEAT], None)


def _dense_ffn(mc, t, phase, L, Df_full):
    D, fi = mc.hidden_size, mc.num_ffi
    Df = max(ceil(Df_full / t), 1)
    n = L if phase == "prefill" else 1
    res = ResidencyInfo.All_offchip if phase == "prefill" else ResidencyInfo.AC_onchip
    rows = [(["up+gate", Df * fi, n, D, 1, 1, res, OpType.GEMM], None),
            (["down", D, n, Df, 1, 1, res, OpType.GEMM], None)]
    if t > 1:
        rows.append((["FFN AR", n, D, 1, 1, t, CollectiveType.AllReduce, OpType.Sync], None))
    return rows


def expected_active_experts(E_local: int, E: int, K: int, tokens: int) -> float:
    """Expected number of distinct local experts hit by `tokens` tokens under
    uniform top-K routing: E_local * (1 - (1 - K/E)^tokens)."""
    if tokens <= 0:
        return 0.0
    return E_local * (1.0 - (1.0 - K / E) ** tokens)


def _moe_ffn(mc, t, e, phase, B, L):
    """Routed experts (+ shared experts) for one MoE layer on one GPU.

    B = sequences in the micro-batch, L = tokens per sequence in this step
    (prompt length for prefill, 1 for decode). Balanced routing: each EP rank
    receives B*L*K/e token-expert pairs; distinct experts touched follow the
    uniform-routing expectation above.
    """
    D, fi, E, K = mc.hidden_size, mc.num_ffi, mc.num_experts, mc.expert_top_k
    Dm = getattr(mc, "moe_hidden_size", None) or D    # latent MoE width
    Df = max(ceil(mc.moe_intermediate_size / t), 1)
    n = L                                       # tokens per sequence this step
    res = ResidencyInfo.All_offchip if phase == "prefill" else ResidencyInfo.AC_onchip
    E_loc = E // e
    tokens = B * L
    pairs_per_gpu = tokens * K / e
    act = expected_active_experts(E_loc, E, K, tokens)
    act_i = max(1, min(E_loc, ceil(act - 1e-9)))
    tok_per_expert = max(1, ceil(pairs_per_gpu / act_i))
    rows = [(["Gate", E, n, D, 1, 1, res, OpType.GEMM], None)]
    if t > 1:
        rows.append((["Gate AR", n, E, 1, 1, t, CollectiveType.AllReduce, OpType.Sync], None))
    if Dm != D:             # latent down-projection, replicated on each TP rank
        rows.append((["latent down", Dm, n, D, 1, 1, res, OpType.GEMM], None))
    if e > 1:
        rows.append((["Dispatch A2A", n, K * Dm, 1, 1, e, CollectiveType.All2All, OpType.Sync], None))
    # grouped expert GEMM: batch forced to 1, N = tokens per active expert
    rows.append((["up+gate", act_i * Df * fi, tok_per_expert, Dm, 1, 1, res, OpType.GEMM], 1))
    rows.append((["down", Dm, tok_per_expert, act_i * Df, 1, 1, res, OpType.GEMM], 1))
    unused = E_loc - act_i
    if unused > 0:          # resident but not read this step (weights only)
        rows.append((["up+gate", unused * Df * fi, 0, Dm, 1, 1, ResidencyInfo.All_offchip, OpType.GEMM], 1))
        rows.append((["down", Dm, 0, unused * Df, 1, 1, ResidencyInfo.All_offchip, OpType.GEMM], 1))
    if e > 1:
        rows.append((["Collect A2A", n, K * Dm, 1, 1, e, CollectiveType.All2All, OpType.Sync], None))
    if Dm != D:             # reduce TP partial sums before the latent norm, then project up
        if t > 1:
            rows.append((["Latent AR", n, Dm, 1, 1, t, CollectiveType.AllReduce, OpType.Sync], None))
        rows.append((["latent up", D, n, Dm, 1, 1, res, OpType.GEMM], None))
    if mc.n_shared_experts:
        Ds = max(ceil(mc.shared_expert_intermediate_size / t), 1) * mc.n_shared_experts
        rows.append((["shared up+gate", Ds * fi, n, D, 1, 1, res, OpType.GEMM], None))
        rows.append((["shared down", D, n, Ds, 1, 1, res, OpType.GEMM], None))
    if t > 1:
        rows.append((["FFN AR", n, D, 1, 1, t, CollectiveType.AllReduce, OpType.Sync], None))
    return rows, {"active_experts_per_gpu": act, "experts_per_gpu": E_loc}


def _kda_rows(mc, pc, phase, Lin, Lgen):
    """One Kimi Delta Attention layer on one GPU (heads sharded over TP*EP,
    as GenZ shards attention)."""
    la = mc.linear_attn
    tp = pc.tensor_parallel * pc.expert_parallel
    Hn = max(ceil(la["heads"] / tp), 1)
    hd, D = la["head_dim"], mc.hidden_size
    pre = phase == "prefill"
    n = Lin if pre else 1
    res = ResidencyInfo.All_offchip if pre else ResidencyInfo.AC_onchip
    rows = [["KDA qkvg", 4 * Hn * hd, n, D, 1, 1, res, OpType.GEMM]]
    if pre:
        span = min(Lin, la["prefill_span"])
        rows += [["Logit", Hn, Lin, span, hd, Hn, ResidencyInfo.C_onchip, OpType.Logit],
                 ["Attend", Hn, Lin, span, hd, Hn, ResidencyInfo.A_onchip, OpType.Attend]]
    else:   # read + write the hd x hd state of each head
        rows += [["Logit Suf", Hn, 1, hd, hd, Hn, ResidencyInfo.AC_onchip, OpType.Logit],
                 ["Attend Suf", Hn, 1, hd, hd, Hn, ResidencyInfo.AC_onchip, OpType.Attend]]
    rows.append(["Out Proj", D, n, Hn * hd, 1, 1, res, OpType.GEMM])
    if tp > 1:
        rows.append(["MHA AR", n, D, 1, 1, tp, CollectiveType.AllReduce, OpType.Sync])
    return [(r, None) for r in rows]


def _dsa_rows(mc, pc, phase, Lin, Lgen, attn_rows):
    """One MLA + DeepSeek Sparse Attention layer: GenZ attention over the
    top-k keys, plus the output gate, the indexer projections and the
    indexer's score pass over the whole context."""
    sa = mc.sparse_attn
    tp = pc.tensor_parallel * pc.expert_parallel
    Hi = max(ceil(sa["index_heads"] / tp), 1)
    Hq = max(ceil(mc.num_attention_heads / tp), 1)
    di, D = sa["index_dim"], mc.hidden_size
    pre = phase == "prefill"
    n = Lin if pre else 1
    res = ResidencyInfo.All_offchip if pre else ResidencyInfo.AC_onchip
    rows = [(["Attn gate", Hq * sa["v_head_dim"], n, D, 1, 1, res, OpType.GEMM], None),
            (["Indexer q", Hi * di, n, sa["q_lora"], 1, 1, res, OpType.GEMM], None),
            (["Indexer k+w", di + Hi, n, D, 1, 1, res, OpType.GEMM], None)]
    if pre:
        rows.append((["Logit", Hi, Lin, Lin, di, 1, ResidencyInfo.C_onchip, OpType.Logit], None))
    else:
        rows.append((["Logit Suf", Hi, 1, Lin + Lgen, di, 1, ResidencyInfo.AC_onchip, OpType.Logit], None))
    return rows + attn_rows(sa["topk"])


def build_rows(mc: ModelConfig, phase: str, B: int, Lin: int, Lgen: int,
               t: int, e: int, pp: int):
    """Full model (all PP stages, as GenZ does) for one micro-batch of B.

    phase='prefill': prompt of Lin tokens.
    phase='decode' : one new token with Lin + Lgen tokens of context.
    Returns (rows_with_batch, info).
    """
    pc = ParallelismConfig(tensor_parallel=t, expert_parallel=e)
    out = []
    info = {}
    L = mc.num_decoder_layers
    W = getattr(mc, "window_size", None)
    n_win = getattr(mc, "window_layers", 0) if W else 0

    def attn_rows(window=None):
        if phase == "prefill":
            rows = [list(r) for r in mha_flash_attention_prefill(mc, pc, Lin)]
            if window and window < Lin:
                for r in rows:          # each query sees at most `window` keys
                    if r[0] in ("Logit", "Attend"):
                        r[3] = min(r[3], window)
        else:
            if window:                  # KV cache holds only the last `window` tokens
                rows = mha_flash_attention_decode(mc, pc, min(Lin + Lgen, window), 0)
            else:
                rows = mha_flash_attention_decode(mc, pc, Lin, Lgen)
        return [(r, None) for r in rows]

    if phase == "prefill":
        out += [(r, None) for r in input_embedding(mc, pc, Lin)]
        L_step = Lin
    else:
        L_step = 1

    # Latency is a sum over operators, so attention and FFN blocks can be
    # repeated independently (needed for interleaved layer patterns).
    blocks = []
    if hasattr(mc, "linear_attn"):
        la = mc.linear_attn
        blocks.append((la["layers"], _kda_rows(mc, pc, phase, Lin, Lgen)))
        blocks.append((L - la["layers"], _dsa_rows(mc, pc, phase, Lin, Lgen, attn_rows)))
    else:
        if L - n_win:
            blocks.append((L - n_win, attn_rows()))
        if n_win:
            blocks.append((n_win, attn_rows(W)))
    nd = n_dense_ffn(mc)
    if nd:
        blocks.append((nd, _dense_ffn(mc, t, phase, L_step, mc.intermediate_size)))
    if L - nd:
        moe_rows, info = _moe_ffn(mc, t, e, phase, B, L_step)
        blocks.append((L - nd, moe_rows))

    for n_layers, rows in blocks:
        out += [_rep(n_layers)] + rows + [_endrep(n_layers)]

    if pp > 1:
        out += [_rep(pp - 1),
                (["Message Pass", L_step, mc.hidden_size, 1, 1, 1, CollectiveType.MessagePass, OpType.Sync], None),
                _endrep(pp - 1)]
    # Deviation from GenZ prefill: logits (and their vocab AllGather) are only
    # produced for the LAST prompt token. GenZ computes the classifier and an
    # AllGather of B*Lin*vocab values for every prompt token, which at 128K
    # context is ~34 GB of AllGather per sequence and would dominate (and
    # distort) prefill communication.
    out += [(r, None) for r in output_embedding(mc, pc, 1)]

    rows = []
    for r, b in out:
        rows.append([r[0], B if b is None else b] + list(r[1:]))
    return rows, info
