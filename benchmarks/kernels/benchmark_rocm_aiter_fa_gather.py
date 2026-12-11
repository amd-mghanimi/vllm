# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the ROCM_AITER_FA extend-path gather, `cp_mha_gather_cache`.

Times the kernel vLLM ships with the launch config `gather_launch_config` picks,
and with `--sweep` every head block x num_warps, reporting the shipped config's
regret (its time over the fastest measured). Each config is checked bit for bit
against tensor indexing first. Times are GPU kernel durations from
torch.profiler, so they exclude launch and event overhead; `cold` zeroes a 1 GiB
buffer before each launch so the gather reads KV from HBM rather than from the
Infinity Cache.

    python benchmarks/kernels/benchmark_rocm_aiter_fa_gather.py
    python benchmarks/kernels/benchmark_rocm_aiter_fa_gather.py --sweep \\
        --num-kv-heads 1 2 8 32 --head-size 64 128 256 --kv-cache-dtype auto fp8
"""

import argparse
import itertools
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.v1.attention.backends import rocm_aiter_fa as fa

FLUSH_BYTES = 1 << 30
KV_POOL_BYTES = 4 << 30  # a layer's cache views a pool past the 2 GB pointer range
PAGE_SIZE = 16


def make_inputs(num_heads, head_size, kv_cache_dtype, layout, num_tokens, num_reqs):
    quant = kv_cache_dtype == "fp8"
    cache_dtype = current_platform.fp8_dtype() if quant else torch.bfloat16
    elem = 1 if quant else 2
    lens = [
        num_tokens // num_reqs + (i < num_tokens % num_reqs) for i in range(num_reqs)
    ]
    blocks_per_req = triton.cdiv(max(lens), PAGE_SIZE)
    per_block = 2 * PAGE_SIZE * num_heads * head_size * elem
    num_blocks = max(blocks_per_req * num_reqs, KV_POOL_BYTES // per_block)
    if layout == "NHD":
        # What `_split_kv_cache` passes without the shuffle layout.
        shape = (num_blocks, num_heads, PAGE_SIZE, 2 * head_size)
    else:
        shape = (num_blocks, 2, PAGE_SIZE, num_heads * head_size)
    kv = torch.empty(shape, dtype=cache_dtype, device="cuda")
    step = max(1, (64 << 20) // kv[0].numel())
    for i in range(0, num_blocks, step):
        kv[i : i + step].copy_(
            torch.empty_like(kv[i : i + step], dtype=torch.float).uniform_(-1, 1)
        )
    if layout == "NHD":
        key_cache, value_cache = kv.transpose(1, 2).split(head_size, dim=-1)
        ref_k, ref_v = key_cache, value_cache
    else:
        key_cache, value_cache = kv.unflatten(-1, (num_heads, head_size)).unbind(1)
        x = 16 // elem
        ref_k = (
            kv[:, 0].reshape(num_blocks, num_heads, head_size // x, PAGE_SIZE, x)
            .permute(0, 3, 1, 2, 4).reshape(num_blocks, PAGE_SIZE, num_heads, head_size)
        )  # fmt: skip
        ref_v = (
            kv[:, 1].reshape(num_blocks, num_heads, PAGE_SIZE // x, head_size, x)
            .permute(0, 2, 4, 1, 3).reshape(num_blocks, PAGE_SIZE, num_heads, head_size)
        )  # fmt: skip
    block_tables = torch.randperm(num_blocks, device="cuda")[
        : blocks_per_req * num_reqs
    ]
    block_tables = block_tables.view(num_reqs, blocks_per_req).to(torch.int32)
    lens_t = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cu = torch.zeros(num_reqs + 1, dtype=torch.int32, device="cuda")
    cu[1:] = lens_t.cumsum(0)
    pos = torch.cat([torch.arange(n, device="cuda") for n in lens])
    rows = torch.repeat_interleave(torch.arange(num_reqs, device="cuda"), lens_t.long())
    blk = block_tables[rows, pos // PAGE_SIZE].long()
    scale_k = torch.tensor([0.5 if quant else 1.0], device="cuda")
    scale_v = torch.tensor([0.25 if quant else 1.0], device="cuda")
    expected = [ref_k[blk, pos % PAGE_SIZE], ref_v[blk, pos % PAGE_SIZE]]
    if quant:
        expected = [
            (e.float() * s).to(torch.bfloat16)
            for e, s in zip(expected, (scale_k, scale_v))
        ]
    out = torch.empty(
        2, num_tokens, num_heads, head_size, dtype=torch.bfloat16, device="cuda"
    )
    args = dict(
        key_cache=key_cache, value_cache=value_cache, key=out[0], value=out[1],
        block_tables=block_tables, k_scales=scale_k, v_scales=scale_v, cu_seqlens_kv=cu,
        token_to_batch=rows.to(torch.int32), seq_starts=torch.zeros_like(lens_t),
        dequant=quant, kv_cache_layout=layout, total_tokens=num_tokens,
    )  # fmt: skip
    return args, out, expected


def launch(args, head_block, num_warps):
    """`cp_mha_gather_cache` with an explicit launch config."""
    kc, vc = args["key_cache"], args["value_cache"]
    num_heads, head_size = kc.shape[2], kc.shape[3]
    grid = (args["total_tokens"], triton.cdiv(num_heads, head_block))
    fa.cp_mha_gather_cache_kernel[grid](
        kc, vc, args["key"], args["value"], args["block_tables"], args["cu_seqlens_kv"],
        args["token_to_batch"], args["seq_starts"], args["k_scales"], args["v_scales"],
        num_heads, head_size, 16 // kc.element_size(), args["block_tables"].size(1),
        *kc.stride()[:3], *vc.stride()[:3],
        DEQUANT=args["dequant"], PAGE_SIZE=kc.shape[1],
        CACHE_FORMAT=args["kv_cache_layout"], BLOCK_SIZE=head_size,
        HEAD_BLOCK=head_block, num_warps=num_warps,
    )  # fmt: skip


def time_us(fn, cold, reps, flush):
    for _ in range(3):
        fn()
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            if cold:
                flush.zero_()
            else:
                torch.cuda._sleep(200_000)  # keep the queue ahead of the launches
            fn()
        torch.accelerator.synchronize()
    durs = [
        e.device_time_total
        for e in prof.events()
        if e.name.startswith("cp_mha_gather_cache_kernel") and e.device_time_total > 0
    ]
    return statistics.median(durs)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--num-kv-heads", type=int, nargs="+", default=[1, 2, 8, 32])
    p.add_argument("--head-size", type=int, nargs="+", default=[128])
    p.add_argument(
        "--kv-cache-dtype", nargs="+", default=["auto", "fp8"], choices=["auto", "fp8"]
    )
    p.add_argument("--layout", nargs="+", default=["NHD"], choices=["NHD", "SHUFFLE"])
    p.add_argument("--num-tokens", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--num-reqs", type=int, default=1)
    p.add_argument(
        "--mode", nargs="+", default=["cold", "warm"], choices=["cold", "warm"]
    )
    p.add_argument("--reps", type=int, default=30)
    p.add_argument(
        "--sweep", action="store_true", help="time every head block x num_warps"
    )
    a = p.parse_args()

    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    print(
        "heads x size, dtype, layout, tokens, mode: shipped config us"
        + (" | best config us, regret" if a.sweep else "")
    )
    for h, d, dt, lay, t in itertools.product(
        a.num_kv_heads, a.head_size, a.kv_cache_dtype, a.layout, a.num_tokens
    ):
        args, out, expected = make_inputs(h, d, dt, lay, t, a.num_reqs)
        cfg = fa.gather_launch_config(h, d, lay, args["key_cache"].element_size())
        configs = [(cfg.head_block, cfg.num_warps)]
        if a.sweep:
            hbs = [
                1 << i
                for i in range(triton.next_power_of_2(h).bit_length())
                if (1 << i) * d <= 16384
            ]
            configs += [
                (hb, w) for hb in hbs for w in (1, 2, 4, 8) if (hb, w) != configs[0]
            ]
        for hb, w in configs:
            out.fill_(7.0)
            launch(args, hb, w)
            assert torch.equal(out[0], expected[0]) and torch.equal(
                out[1], expected[1]
            ), (h, d, dt, lay, hb, w)
        for mode in a.mode:
            times = {
                c: time_us(
                    lambda c=c, args=args: launch(args, *c),
                    mode == "cold",
                    a.reps,
                    flush,
                )
                for c in configs
            }
            shipped = times[configs[0]]
            line = (
                f"{h}x{d}, {dt}, {lay}, {t}, {mode}: "
                f"hb{cfg.head_block} w{cfg.num_warps} {shipped:.1f}"
            )
            if a.sweep:
                (bhb, bw), best = min(times.items(), key=lambda kv: kv[1])
                line += f" | hb{bhb} w{bw} {best:.1f}, {shipped / best:.3f}"
            print(line)
        del args, out, expected
        torch.accelerator.empty_cache()


if __name__ == "__main__":
    main()
