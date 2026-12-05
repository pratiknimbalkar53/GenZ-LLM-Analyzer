"""Hardware definitions for the Rubin vs. Plaid study.

All vendor numbers here are entered in *decimal* units exactly as specified
(TB/s = 1e12 B/s, PFLOPS = 1e15 FLOP/s). GenZ internally treats "GB/s" as
2**30 B/s and "MB" as 2**20 B, so `to_genz_bw()` converts decimal GB/s into
the GenZ unit to avoid a silent 7.4 % bandwidth inflation. Capacity in GB is
passed to GenZ as GiB (GenZ's convention for every built-in system); HBM4
stacks are binary-sized (e.g. 36 GiB), so this is the faithful mapping.

Nothing in this file modifies GenZ source code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field

GIB_PER_GB_DEC = 1e9 / 2**30          # 1 decimal GB = 0.9313 GiB


def to_genz_bw(gb_per_s_decimal: float) -> float:
    """Decimal GB/s -> GenZ 'GB/s' (which GenZ multiplies by 2**30)."""
    return gb_per_s_decimal * GIB_PER_GB_DEC


# ---------------------------------------------------------------------------
# GPU compute + memory
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GPUSpec:
    name: str
    peak_tflops: dict            # dense TFLOPS per precision, decimal
    hbm_capacity_gb: float       # per GPU
    hbm_bw_gbps: float           # per GPU, decimal GB/s
    source: str = ""


RUBIN_GPU = GPUSpec(
    name="Rubin_GPU",
    peak_tflops={"bf16": 4_000.0, "fp8": 17_500.0},
    hbm_capacity_gb=288.0,
    hbm_bw_gbps=19_200.0,
    source="User-specified study baseline (NVIDIA Vera Rubin NVL72 page; "
           "not re-verified from this environment - nvidia.com unreachable).",
)

# Plaid: identical compute; only HBM capacity and bandwidth change (SPHBM4).
PLAID_RUBIN_GPU = GPUSpec(
    name="Plaid_Rubin_GPU",
    peak_tflops=dict(RUBIN_GPU.peak_tflops),
    hbm_capacity_gb=2 * RUBIN_GPU.hbm_capacity_gb,      # 576 GB
    hbm_bw_gbps=2 * RUBIN_GPU.hbm_bw_gbps,              # 38.4 TB/s
    source="Rubin_GPU with 2x HBM capacity and 2x HBM bandwidth (SPHBM4 via "
           "Plaid advanced packaging). Treated as ordinary local HBM.",
)


# ---------------------------------------------------------------------------
# Interconnect
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LinkLevel:
    """One level of the scale-up network, from one GPU's point of view.

    bw_per_dir_gbps : bandwidth one GPU can drive in ONE direction on this
                      level (decimal GB/s). For a switch level this is the
                      GPU's injection bandwidth; for the point-to-point level
                      it is the bandwidth of ONE individual GPU-GPU link.
    latency_us      : per-step link latency charged by the collective
                      formulas (GenZ convention: added once per algorithm
                      step / hop, in microseconds).
    """
    name: str
    topology: str                 # "Switch" or "FullyConnected"
    bw_per_dir_gbps: float
    latency_us: float
    links_per_gpu: int = 1        # independent links per GPU on this level
    group_size: int | None = None  # GPUs per domain (None = whole system)


# Conventional NVLink 6 switched scale-up (baseline and Plaid level 2).
#  * 3 TB/s bidirectional per GPU (user spec)  -> 1.5 TB/s per direction.
#    GenZ convention check: H100 'ICN'=450 (NVLink4 900 GB/s bidir) and
#    B100 'ICN'=900 (NVLink5 1.8 TB/s bidir) -> GenZ expects per-direction.
#  * 0.25 us per-hop latency: the value GenZ uses for its NVLink-5
#    Blackwell systems (B100 / GB200 'ICN_LL').
NVLINK6 = LinkLevel(name="NVLink6_switch", topology="Switch",
                    bw_per_dir_gbps=1_500.0, latency_us=0.25)

# Plaid intra-package network: complete graph K4, 6 links per package,
# 3 links per GPU, 2.5 TB/s per direction PER LINK, 50 ns one-way latency.
PLAID_PKG = LinkLevel(name="Plaid_K4_package", topology="FullyConnected",
                      bw_per_dir_gbps=2_500.0, latency_us=0.050,
                      links_per_gpu=3, group_size=4)

# Fixed per-collective start-up cost (the alpha term of the alpha-beta model:
# kernel launch, inter-GPU barriers/flags and handshakes). GenZ uses 5e-6 s for
# every AllReduce, AllGather and All-to-All (GenZ/collective_times.py); point-to-
# point pipeline sends pay none. This study charges it per network level:
#   * NVLink switch level:  5 us (GenZ's value; NCCL-class collectives)
#   * Plaid K4 package:     1 us (direct 50 ns links, 4 peers; tuned one-shot
#                                 kernels approach the ~1.4 us GB200 floor)
# A collective pays the start-up of each level it uses. Sequential phases (the
# two-level AllReduce/AllGather) add; All-to-All runs both levels at once, so it
# pays the larger one. Config A has no package level, so it always pays 5 us.
GENZ_COLLECTIVE_OVERHEAD_US = 5.0          # GenZ's original uniform value
COLLECTIVE_OVERHEAD_UNIFORM = False        # True: GenZ's rule, one flat value per collective
SWITCH_COLLECTIVE_OVERHEAD_US = 5.0
PKG_COLLECTIVE_OVERHEAD_US = 1.0


@dataclass(frozen=True)
class SystemConfig:
    key: str                      # "A".."D"
    label: str
    gpu: GPUSpec
    levels: tuple                 # tuple[LinkLevel, ...], innermost first
    description: str = ""

    @property
    def package_size(self) -> int:
        for lv in self.levels:
            if lv.topology == "FullyConnected":
                return lv.group_size
        return 1

    def to_dict(self):
        d = asdict(self)
        d["package_size"] = self.package_size
        return d


CONFIGS = {
    "A": SystemConfig("A", "A: Standard Rubin", RUBIN_GPU, (NVLINK6,),
                      "288 GB / 19.2 TB/s HBM, NVLink 6 switch only."),
    "B": SystemConfig("B", "B: 2x HBM", PLAID_RUBIN_GPU, (NVLINK6,),
                      "576 GB / 38.4 TB/s HBM, NVLink 6 switch only."),
    "C": SystemConfig("C", "C: Plaid interconnect", RUBIN_GPU, (PLAID_PKG, NVLINK6),
                      "288 GB / 19.2 TB/s HBM, K4 package + NVLink 6 switch."),
    "D": SystemConfig("D", "D: Full Plaid", PLAID_RUBIN_GPU, (PLAID_PKG, NVLINK6),
                      "576 GB / 38.4 TB/s HBM, K4 package + NVLink 6 switch."),
}

GPU_COUNTS = (4, 8, 16, 32, 72)          # 72 = NVL72 rack / 18 Plaid packages

# On-chip (SRAM) bandwidth used by GenZ for tensors pinned on-chip (FlashAttention
# score tiles, decode activations). None = GenZ's generic NPU default of
# 18,000 GB/s, which is kept for the main study; analysis.py overrides it in a
# sensitivity case.
ONCHIP_BW_GBPS = None

# Efficiency factors: GenZ default (system_eff = 1, comm_efficiency = 1).
COMPUTE_EFF = 1.0
MEMORY_EFF = 1.0
COMM_EFF = 1.0


def make_npu(cfg: SystemConfig, bits: str):
    """Build a GenZ NPU for one GPU of `cfg` at precision `bits`.

    GenZ computes compute time = MACs * compute_multiplier[bits] / (flops/2),
    i.e. the effective FLOP rate at precision p is flops / multiplier[p]
    (bf16: x1, fp8: x2). To obtain the *specified* peak at each precision
    (BF16 4 PF, FP8 17.5 PF), we set flops = peak[p] * multiplier[p].
    The interconnect fields are filled with NVLink values; communication time
    is recomputed by plaid_study.collectives, not taken from this NPU.
    """
    from GenZ import NPU
    mult = NPU.compute_multiplier[bits]
    extra = {} if ONCHIP_BW_GBPS is None else {"onchip_mem_bw": to_genz_bw(ONCHIP_BW_GBPS)}
    return NPU(**extra,
               flops=cfg.gpu.peak_tflops[bits] * mult,
               frequency=1000,
               off_chip_mem_size=cfg.gpu.hbm_capacity_gb * 1024,   # MiB
               offchip_mem_bw=to_genz_bw(cfg.gpu.hbm_bw_gbps),
               external_mem_bw=0,
               interchip_link_bw=to_genz_bw(NVLINK6.bw_per_dir_gbps),
               interchip_link_latency=NVLINK6.latency_us,
               compute_efficiency=COMPUTE_EFF,
               memory_efficiency=MEMORY_EFF,
               comm_efficiency=COMM_EFF,
               bits=bits)


def dump_configs(path):
    out = {
        "units": "decimal (1 TB/s = 1e12 B/s); bandwidth per direction unless noted",
        "configs": {k: c.to_dict() for k, c in CONFIGS.items()},
        "gpu_counts": list(GPU_COUNTS),
        "collective_overhead_us": {"switch": SWITCH_COLLECTIVE_OVERHEAD_US,
                                   "package": PKG_COLLECTIVE_OVERHEAD_US,
                                   "genz_uniform_reference": GENZ_COLLECTIVE_OVERHEAD_US},
        "efficiency": {"compute": COMPUTE_EFF, "memory": MEMORY_EFF, "comm": COMM_EFF},
        "derived": {
            "Rubin NVLink6 per GPU bidirectional TB/s": 2 * NVLINK6.bw_per_dir_gbps / 1e3,
            "Plaid per-link bidirectional TB/s": 2 * PLAID_PKG.bw_per_dir_gbps / 1e3,
            "Plaid aggregate on-package per GPU bidirectional TB/s":
                2 * PLAID_PKG.bw_per_dir_gbps * PLAID_PKG.links_per_gpu / 1e3,
            "Plaid aggregate external NVLink per package bidirectional TB/s":
                2 * NVLINK6.bw_per_dir_gbps * 4 / 1e3,
        },
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return out
