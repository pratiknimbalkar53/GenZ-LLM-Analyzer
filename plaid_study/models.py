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

MODELS = {
    "llama3.1-70b": get_configs("meta-llama/Llama-3.1-70B"),
    "llama3.1-405b": get_configs("meta-llama/Llama-3.1-405B"),
    "deepseek-v3": DEEPSEEK_V3,
    "qwen3-235b-a22b": QWEN3_235B,
}
MODEL_LABELS = {
    "llama3.1-70b": "Llama 3.1 70B",
    "llama3.1-405b": "Llama 3.1 405B",
    "deepseek-v3": "DeepSeek-V3",
    "qwen3-235b-a22b": "Qwen3-235B-A22B",
}


def param_count(mc: ModelConfig) -> dict:
    """Analytic parameter counts (for sanity checks against published sizes)."""
    D, L = mc.hidden_size, mc.num_decoder_layers
    attn = D * (mc.num_attention_heads * mc.head_dim + 2 * mc.num_key_value_heads * mc.head_dim) \
        + mc.num_attention_heads * mc.head_dim * D
    emb = 2 * mc.vocab_size * D
    if mc.num_experts == 1:
        ffn = mc.num_ffi * D * mc.intermediate_size + D * mc.intermediate_size
        tot = L * (attn + ffn) + emb
        return {"total_B": tot / 1e9, "active_B": tot / 1e9}
    nd = mc.first_k_dense_replace or 0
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
    if e > 1:
        rows.append((["Dispatch A2A", n, K * D, 1, 1, e, CollectiveType.All2All, OpType.Sync], None))
    # grouped expert GEMM: batch forced to 1, N = tokens per active expert
    rows.append((["up+gate", act_i * Df * fi, tok_per_expert, D, 1, 1, res, OpType.GEMM], 1))
    rows.append((["down", D, tok_per_expert, act_i * Df, 1, 1, res, OpType.GEMM], 1))
    unused = E_loc - act_i
    if unused > 0:          # resident but not read this step (weights only)
        rows.append((["up+gate", unused * Df * fi, 0, D, 1, 1, ResidencyInfo.All_offchip, OpType.GEMM], 1))
        rows.append((["down", D, 0, unused * Df, 1, 1, ResidencyInfo.All_offchip, OpType.GEMM], 1))
    if e > 1:
        rows.append((["Collect A2A", n, K * D, 1, 1, e, CollectiveType.All2All, OpType.Sync], None))
    if mc.n_shared_experts:
        Ds = max(ceil(mc.shared_expert_intermediate_size / t), 1) * mc.n_shared_experts
        rows.append((["shared up+gate", Ds * fi, n, D, 1, 1, res, OpType.GEMM], None))
        rows.append((["shared down", D, n, Ds, 1, 1, res, OpType.GEMM], None))
    if t > 1:
        rows.append((["FFN AR", n, D, 1, 1, t, CollectiveType.AllReduce, OpType.Sync], None))
    return rows, {"active_experts_per_gpu": act, "experts_per_gpu": E_loc}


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
    if phase == "prefill":
        out += [(r, None) for r in input_embedding(mc, pc, Lin)]
        attn = [(r, None) for r in mha_flash_attention_prefill(mc, pc, Lin)]
        L_step = Lin
    else:
        attn = [(r, None) for r in mha_flash_attention_decode(mc, pc, Lin, Lgen)]
        L_step = 1

    if mc.num_experts == 1:
        blocks = [(mc.num_decoder_layers, _dense_ffn(mc, t, phase, L_step, mc.intermediate_size))]
    else:
        nd = mc.first_k_dense_replace or 0
        moe_rows, info = _moe_ffn(mc, t, e, phase, B, L_step)
        blocks = []
        if nd:
            blocks.append((nd, _dense_ffn(mc, t, phase, L_step, mc.intermediate_size)))
        blocks.append((mc.num_decoder_layers - nd, moe_rows))

    for n_layers, ffn in blocks:
        out += [_rep(n_layers)] + attn + ffn + [_endrep(n_layers)]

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
