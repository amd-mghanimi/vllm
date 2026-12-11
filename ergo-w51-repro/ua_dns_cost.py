#!/usr/bin/env python3
"""Kernel-time cost of not specializing `num_seqs` in AITER's unified-attention
kernels, on Ergo-shaped decode calls (one GPU).

For each layer type and batch (requests x 9 query tokens, real context lengths and
block tables), times every kernel one `unified_attention` call launches (GPU kernel
durations from torch.profiler, summed per call), with the kernels as shipped and
with `num_seqs` unspecialized, in the order A B A B.

  python ua_dns_cost.py --out ../results/wu/probe/dns_cost.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import ua_probe

SETS = {"A": False, "B": True}


def batch(L, n, q, kv, dev, gen):
    page = L["page"]
    blocks = -(-kv // page)
    total_blocks = L["k"].shape[0]
    bt = torch.randint(0, total_blocks, (n, blocks), generator=gen, dtype=torch.int32).to(dev)
    seq = torch.full((n,), kv, dtype=torch.int32, device=dev)
    starts = torch.arange(0, (n + 1) * q, q, dtype=torch.int32, device=dev)
    qt = torch.randn(n * q, L["heads"], L["hd"], device=dev).to(torch.bfloat16)
    out = torch.empty_like(qt)
    return bt, seq, starts, qt, out


def call(L, n, q, kv, b):
    from aiter.ops.triton.unified_attention import unified_attention

    bt, seq, starts, qt, out = b
    one = torch.ones((), dtype=torch.float32, device=qt.device)
    desc = (one.expand(n, L["kv_heads"]),) * 2 if L["dequant"] else (None, None)
    unified_attention(q=qt, k=L["k"], v=L["v"], out=out, cu_seqlens_q=starts, max_seqlen_q=q,
                      seqused_k=seq, max_seqlen_k=kv, softmax_scale=L["hd"] ** -0.5, causal=True,
                      alibi_slopes=None, window_size=L["window"], block_table=bt, softcap=0.0,
                      q_descale=None, k_descale=desc[0], v_descale=desc[1], sinks=None)


def time_call(L, n, q, kv, b, reps):
    for _ in range(3):
        call(L, n, q, kv, b)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            torch.cuda._sleep(200_000)
            call(L, n, q, kv, b)
        torch.cuda.synchronize()
    durs = [e.device_time_total for e in prof.events()
            if e.device_time_total > 0 and ("unified_attention" in e.name or "reduce_segments" in e.name)]
    return sum(durs) / reps


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    kerns = ua_probe.kernels()
    layers = {k: ua_probe.make_layer(k, dev) for k in ("global", "swa", "draft")}
    points = [(kind, n, q, kv) for kind in layers for n in (1, 4, 16, 64, 128)
              for q, kv in ((9 if kind != "draft" else 8, 8192), (9 if kind != "draft" else 8, 60000))]
    batches = {pt: batch(layers[pt[0]], *pt[1:], dev, gen) for pt in points}
    res = {pt: {"A": [], "B": []} for pt in points}
    for order in ("A", "B", "A", "B"):
        dns = SETS[order]
        for k in kerns.values():
            fn = k if hasattr(k, "params") else k.fn
            for prm in fn.params:
                if prm.name == "num_seqs":
                    prm.do_not_specialize = dns
            fn.device_caches.clear()
        for pt in points:
            res[pt][order].append(time_call(layers[pt[0]], *pt[1:], batches[pt], a.reps))
    rows = []
    for pt, r in res.items():
        a_us, b_us = statistics.mean(r["A"]), statistics.mean(r["B"])
        rows.append(dict(layer=pt[0], num_seqs=pt[1], q=pt[2], kv=pt[3], spec_us=a_us, dns_us=b_us,
                         ratio=b_us / a_us, spread_A=max(r["A"]) / min(r["A"]), spread_B=max(r["B"]) / min(r["B"])))
        print(f"{pt[0]:6s} n={pt[1]:3d} q={pt[2]} kv={pt[3]:5d}: specialized {a_us:8.1f} us  "
              f"num_seqs unspecialized {b_us:8.1f} us  ratio {b_us / a_us:.3f}  "
              f"(A spread {rows[-1]['spread_A']:.3f}, B {rows[-1]['spread_B']:.3f})")
    ratios = [r["ratio"] for r in rows]
    gm = statistics.geometric_mean(ratios)
    print(f"geomean ratio {gm:.4f}, min {min(ratios):.3f}, max {max(ratios):.3f}")
    json.dump({"rows": rows, "geomean": gm}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
