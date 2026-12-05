"""Two-level, topology-aware analytical collective model.

Why not GenZ's own backends?
  * GenZ native ('GenZ' strategy) has ONE link bandwidth + ONE latency per
    GPU and ring-style formulas; it cannot represent a K4 package plus a
    switch, nor per-link vs. aggregate bandwidth.
  * GenZ's ASTRA-sim path (GenZ/Astra_sim) would support
    [FullyConnected, Switch] dimensions, but in this checkout it is not
    runnable: the AnalyticalAstra binary is not built/vendored, the chakra
    converter is not installed, `protoc` is absent, and the wrapper hard-codes
    the original author's home-directory paths. It also launches a
    subprocess per collective, which is impractical for a ~10^5-point sweep.

So this module implements the same algorithm choice ASTRA-sim's analytical
backend would make per dimension (FullyConnected -> 'direct',
Switch -> GenZ's existing switch formulas), composed hierarchically.

Conventions (identical to GenZ/collective_times.py so that configurations
A and B reproduce GenZ native numbers exactly -- verified in sanity.py):
  * `data` = bytes per GPU as GenZ passes it (AllReduce: the full buffer;
    AllGather: the full gathered output; All-to-All: everything a GPU holds
    for exchange; message pass: the activation sent to the next stage).
  * bandwidth = per-direction bandwidth a GPU drives on that level.
  * latency charged once per algorithm step / hop.
  * a fixed 5 us start-up overhead per AR/AG/A2A, none for message pass.

Two-level composition (Plaid configs C, D), for a group of g GPUs of which
p sit in each package (q = g/p packages):
  AllReduce  : intra-package ReduceScatter (direct, 1 step: each GPU sends
               D/p to each of its p-1 peers on p-1 *separate* links)
               -> inter-package AllReduce of the D/p shard over NVLink, all
               p local GPUs in parallel on their own NVLink ports
               (non-blocking switch) -> intra-package AllGather (direct).
               Phases are sequential (data dependence).
  AllGather  : inter-package AllGather over NVLink, then intra (direct).
  All-to-All : the p-1 local destinations go over separate package links
               while the g-p remote destinations go over the GPU's NVLink
               port, concurrently (independent physical interfaces); time
               is the max of the two.
  Msg pass   : package link if the two stages share a package, else NVLink.
Conservative choices (documented): on-package and NVLink bandwidth are not
pooled for the same transfer, and NVLink is not used for traffic whose peers
are all inside the package.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import hardware as _hw
from .hardware import SystemConfig, COMM_EFF


def _overhead_s(p: int, q: int, parallel: bool = False) -> float:
    """Start-up cost of a collective with p peers per package over q packages.

    Read at call time so sensitivity studies can override the constants.
    """
    if _hw.COLLECTIVE_OVERHEAD_UNIFORM:
        return _hw.GENZ_COLLECTIVE_OVERHEAD_US * 1e-6
    o_pk = _hw.PKG_COLLECTIVE_OVERHEAD_US * 1e-6 if p > 1 else 0.0
    o_sw = _hw.SWITCH_COLLECTIVE_OVERHEAD_US * 1e-6 if q > 1 else 0.0
    return max(o_pk, o_sw) if parallel else o_pk + o_sw


@dataclass
class CommResult:
    time_s: float = 0.0
    overhead_s: float = 0.0        # fixed start-up part
    intra_time_s: float = 0.0      # time on the on-package K4 links
    inter_time_s: float = 0.0      # time on the NVLink switch
    intra_bytes: float = 0.0       # bytes sent per GPU on package links
    inter_bytes: float = 0.0       # bytes sent per GPU into NVLink


def group_locality(g: int, stride: int, package_size: int) -> tuple[int, int]:
    """GPUs of a communicator per package (p) and packages spanned (q).

    Ranks are placed TP-innermost, then EP, then PP, then DP, filling
    packages in order, so a group of size g whose members are `stride` GPUs
    apart has p = min(g, package_size // stride) members per package.
    """
    if package_size <= 1 or g <= 1:
        return 1, max(g, 1)
    p = 1 if stride >= package_size else max(1, min(g, package_size // stride))
    assert g % p == 0, f"group {g} with stride {stride} straddles packages"
    return p, g // p


def _levels(cfg: SystemConfig):
    pkg = next((l for l in cfg.levels if l.topology == "FullyConnected"), None)
    sw = next(l for l in cfg.levels if l.topology == "Switch")
    return pkg, sw


def _bps(level) -> float:
    return level.bw_per_dir_gbps * 1e9 * COMM_EFF


# --- flat switch formulas (verbatim GenZ/collective_times.py) --------------
def _sw_allreduce(D, n, sw):
    if D == 0 or n <= 1:
        return 0.0
    return 2 * (n - 1) * sw.latency_us * 1e-6 + 2 * (n - 1) * (D / n) / _bps(sw)


def _sw_allgather(D, n, sw):
    if D == 0 or n <= 1:
        return 0.0
    return (n - 1) * sw.latency_us * 1e-6 + (n - 1) * (D / n) / _bps(sw)


def collective_time(kind: str, data: float, g: int, stride: int,
                    cfg: SystemConfig) -> CommResult:
    """kind in {'AR','AG','A2A'}; data in bytes (GenZ convention)."""
    r = CommResult()
    if data == 0 or g <= 1:
        return r
    pkg, sw = _levels(cfg)
    P = pkg.group_size if pkg else 1
    p, q = group_locality(g, stride, P)
    O = _overhead_s(p, q, parallel=(kind == "A2A"))
    r.overhead_s = O

    if kind == "AR":
        if p > 1:
            step = pkg.latency_us * 1e-6 + (data / p) / _bps(pkg)
            r.intra_time_s = 2 * step                          # RS + AG
            r.intra_bytes = 2 * (p - 1) * data / p
        shard = data / p
        r.inter_time_s = _sw_allreduce(shard, q, sw)
        r.inter_bytes = 2 * (q - 1) / q * shard if q > 1 else 0.0
        r.time_s = O + r.intra_time_s + r.inter_time_s

    elif kind == "AG":
        piece = data / g
        if q > 1:                                   # gather across packages
            r.inter_time_s = _sw_allgather(piece * q, q, sw)
            r.inter_bytes = (q - 1) * piece
        if p > 1:                                   # then inside the package
            r.intra_time_s = pkg.latency_us * 1e-6 + (data / p) / _bps(pkg)
            r.intra_bytes = (p - 1) * data / p
        r.time_s = O + r.intra_time_s + r.inter_time_s

    elif kind == "A2A":
        per_dest = data / g
        if p > 1:
            r.intra_time_s = pkg.latency_us * 1e-6 + per_dest / _bps(pkg)
            r.intra_bytes = (p - 1) * per_dest
        remote = g - p
        if remote > 0:
            r.inter_time_s = remote * sw.latency_us * 1e-6 + remote * per_dest / _bps(sw)
            r.inter_bytes = remote * per_dest
        r.time_s = O + max(r.intra_time_s, r.inter_time_s)
    else:
        raise ValueError(kind)
    return r


def message_pass_time(data: float, intra_fraction: float,
                      cfg: SystemConfig) -> CommResult:
    """Pipeline send; `intra_fraction` of stage boundaries are on-package."""
    r = CommResult()
    if data == 0:
        return r
    pkg, sw = _levels(cfg)
    t_sw = sw.latency_us * 1e-6 + data / _bps(sw)
    if pkg is None:
        intra_fraction = 0.0
    t_pk = (pkg.latency_us * 1e-6 + data / _bps(pkg)) if pkg else 0.0
    r.intra_time_s = intra_fraction * t_pk
    r.inter_time_s = (1 - intra_fraction) * t_sw
    r.intra_bytes = intra_fraction * data
    r.inter_bytes = (1 - intra_fraction) * data
    r.time_s = r.intra_time_s + r.inter_time_s
    return r


def pp_intra_fraction(stage_size: int, pp: int, package_size: int) -> float:
    """Fraction of the pp-1 stage boundaries that stay inside a package."""
    if pp <= 1 or package_size <= 1:
        return 0.0
    intra = sum(1 for i in range(1, pp) if (i * stage_size) % package_size != 0)
    return intra / (pp - 1)
