"""Full parameter sweep. Writes results/raw/sweep_replica.csv.gz.

Each row is one model replica (t*e*pp GPUs) at one operating point on one
configuration. Replica performance does not depend on the system size, so
system-level numbers for 4/8/16/32/72 GPUs are derived in analysis.py by
adding data-parallel replicas (n_gpus // replica_gpus).

Run:  python -m plaid_study.sweep  [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from multiprocessing import Pool

import pandas as pd

from .hardware import GPU_COUNTS, CONFIGS
from .models import MODELS, param_count

OUT = os.path.join(os.path.dirname(__file__), "results", "raw")

BATCHES = (1, 4, 8, 16, 32, 64, 128, 256)
CONTEXTS = (1024, 4096, 8192, 32768, 65536, 131072)
OUTPUT_LEN = 1024
PRECISIONS = ("bf16", "fp8")
TP = (1, 2, 4, 8, 16, 32, 64)
EP = (1, 2, 4, 8, 16, 32, 64)
PP = (1, 2, 3, 4, 6, 8, 9)
MAX_GPUS = max(GPU_COUNTS)


def strategies(model_key):
    mc = MODELS[model_key]
    total_params = param_count(mc)["total_B"] * 1e9
    max_cap = max(c.gpu.hbm_capacity_gb for c in CONFIGS.values()) * 2**30
    out = []
    for t, e, pp in itertools.product(TP, EP if mc.num_experts > 1 else (1,), PP):
        R = t * e * pp
        if R > MAX_GPUS or t * e > mc.num_attention_heads or pp > mc.num_decoder_layers:
            continue
        if mc.num_experts > 1 and mc.num_experts % e:
            continue
        pow2 = (R & (R - 1)) == 0
        if not (pow2 or any(n % R == 0 for n in GPU_COUNTS)):
            continue
        if total_params * 1.0 / R > max_cap:          # FP8 weights alone too big
            continue
        out.append((t, e, pp))
    return out


def _run(task):
    from .engine import evaluate
    model_key, (t, e, pp), bits, B, L = task
    try:
        res = evaluate(model_key, bits, B, L, OUTPUT_LEN, t, e, pp)
    except Exception as ex:                                  # pragma: no cover
        return [dict(model=model_key, tp=t, ep=e, pp=pp, bits=bits, batch=B,
                     input_len=L, error=repr(ex))]
    rows = list(res.values())
    for r in rows:
        r["exceeds_model_max_len"] = (L + OUTPUT_LEN) > MODELS[model_key].max_model_len
    return rows


def main(quick=False, models=None):
    """models: run only these keys and merge them into the existing full sweep
    (rows for those models are replaced, every other row is kept)."""
    os.makedirs(OUT, exist_ok=True)
    tasks = []
    for mk in (models or MODELS):
        strats = strategies(mk)
        print(f"{mk}: {len(strats)} parallel strategies")
        batches = (1, 16, 128) if quick else BATCHES
        ctxs = (4096, 32768) if quick else CONTEXTS
        for s, bits, B, L in itertools.product(strats, PRECISIONS, batches, ctxs):
            tasks.append((mk, s, bits, B, L))
    # group tasks by (model, strategy) so per-process roofline caches hit
    print(f"{len(tasks)} operating points x 4 configurations")
    t0 = time.time()
    rows = []
    with Pool(os.cpu_count()) as pool:
        for i, res in enumerate(pool.imap(_run, tasks, chunksize=48)):
            rows.extend(res)
            if i % 5000 == 0:
                print(f"  {i}/{len(tasks)}  {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, "sweep_replica_quick.csv.gz" if quick else "sweep_replica.csv.gz")
    if models and os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[~old["model"].isin(models)], df], ignore_index=True)
    df.to_csv(path, index=False, compression="gzip")
    print(f"wrote {len(df)} rows to {path} in {time.time()-t0:.0f}s")
    if "error" in df and df["error"].notna().any():
        print("ERRORS:", df[df["error"].notna()].head())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", nargs="+", default=None,
                    help="run only these models and merge into the existing sweep")
    main(**vars(ap.parse_args()))
