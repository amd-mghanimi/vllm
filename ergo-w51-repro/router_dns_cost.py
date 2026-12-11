#!/usr/bin/env python3
"""Kernel-time cost of not specializing `M` in vLLM's ROCm FP32 router GEMM, on
Ergo's router shape (8192 hidden, 256 experts, BF16 weights: up to 32 tokens), A B A B.

  python router_dns_cost.py
"""

from __future__ import annotations

import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile

import vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm as rg


def time_us(x, w, reps=50):
    for _ in range(3):
        rg.rocm_fp32_router_gemm(x, w)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            torch.cuda._sleep(100_000)
            rg.rocm_fp32_router_gemm(x, w)
        torch.cuda.synchronize()
    d = [e.device_time_total for e in prof.events()
         if e.name.startswith("_rocm_fp32_router_gemm_kernel") and e.device_time_total > 0]
    return statistics.median(d)


def main() -> int:
    k = rg._rocm_fp32_router_gemm_kernel
    w = torch.randn(256, 8192, device="cuda").to(torch.bfloat16)
    # BF16 router weights take this path up to M * experts = 8192 (32 tokens here).
    ms = (1, 2, 4, 5, 9, 16, 18, 27, 32)
    xs = {m: torch.randn(m, 8192, device="cuda").to(torch.bfloat16) for m in ms}
    res = {m: {"A": [], "B": []} for m in ms}
    for order in "ABAB":
        for p in k.params:
            if p.name == "M":
                p.do_not_specialize = order == "B"
        k.device_caches.clear()
        for m in ms:
            res[m][order].append(time_us(xs[m], w))
    ratios = []
    for m in ms:
        a, b = statistics.mean(res[m]["A"]), statistics.mean(res[m]["B"])
        ratios.append(b / a)
        print(f"M={m:5d}: specialized {a:7.2f} us, M unspecialized {b:7.2f} us, ratio {b / a:.3f}")
    print(f"geomean ratio {statistics.geometric_mean(ratios):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
