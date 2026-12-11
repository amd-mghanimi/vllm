#!/usr/bin/env python3
"""Sweep launch configs of the ROCm `cp_mha_gather_cache` kernel over KV geometries.

Every config is checked bit for bit against tensor indexing before it is timed.
Results go to a JSONL file, one row per (case, config); `analyze_sweep.py` turns
them into regret tables.

Layouts:
  nhd_serving  what ROCM_AITER_FA passes without the shuffle layout: transposed
               views of one [blocks, heads, page, 2 * head_dim] tensor, so K and V
               of one token and head are adjacent and heads are a page apart.
  nhd_dense    separate contiguous [blocks, page, heads, head_dim] tensors.
  shuffle      what ROCM_AITER_FA passes with the shuffle layout: per side
               [blocks, page, heads, head_dim] views of [blocks, 2, page, heads*hd].

Timing modes:
  cold   a 1 GiB buffer is zeroed before every launch, so the gather reads KV from
         HBM rather than from the 256 MB MI355X Infinity Cache.
  warm   back-to-back launches over the same KV.

Examples:
  python bench_gather.py --preset pr69379 --out ../results/pr69379.jsonl
  python bench_gather.py --preset ergo --out ../results/ergo.jsonl
  python bench_gather.py --preset sweep --out ../results/sweep.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import torch
import triton

from gather_kernels import LaunchConfig, gather, pr69379_head_block

PEAK_TBPS = {"gfx950": 8.0, "gfx942": 5.3}
FLUSH_BYTES = 1 << 30
MAX_TILE_ELEMENTS = 16384


@dataclass(frozen=True)
class Case:
    num_heads: int
    head_dim: int
    kv_dtype: str  # "bf16" or "fp8"
    layout: str  # "nhd_serving", "nhd_dense", "shuffle"
    total_tokens: int
    num_requests: int
    page_size: int = 16
    seq_start: str = "zero"  # "zero" or "random"

    @property
    def kernel_layout(self) -> str:
        return "SHUFFLE" if self.layout == "shuffle" else "NHD"


PRESETS = {
    # vllm#69379's kernel table: 30k cached tokens in 16-token blocks.
    "pr69379": dict(
        geometries=[(2, 64), (4, 256), (8, 128), (32, 128)],
        kv_dtypes=["bf16", "fp8"],
        layouts=["nhd_serving", "nhd_dense", "shuffle"],
        tokens=[30000],
        requests=[1],
        variants=["baseline", "headblock"],
        pr_only=True,
    ),
    # Ergo: 8 KV heads of 128 at TP8 (1 per GPU), TP4 (2), DP attention (8).
    # SWA layers gather window + query tokens in BF16; global layers gather the
    # cached context in FP8, at most 32768 tokens per call.
    "ergo": dict(
        geometries=[(1, 128), (2, 128), (8, 128)],
        kv_dtypes=["bf16", "fp8"],
        layouts=["nhd_serving"],
        tokens=[1536, 8704, 32768],
        requests=[1, 4, 16, 64],
        variants=["baseline", "headblock", "tokenblock"],
        pr_only=False,
    ),
    "sweep": dict(
        geometries=[(h, d) for h in (1, 2, 4, 8, 16, 32) for d in (64, 128, 256)],
        kv_dtypes=["bf16", "fp8"],
        layouts=["nhd_serving", "shuffle"],
        tokens=[2048, 8192, 32768],
        requests=[1, 16],
        variants=["baseline", "headblock", "tokenblock"],
        pr_only=False,
    ),
}


def gpu_arch() -> str:
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", props.name).split(":")[0]


def fp8_dtype() -> torch.dtype:
    return torch.float8_e4m3fnuz if gpu_arch() == "gfx942" else torch.float8_e4m3fn


def environment() -> dict:
    env = {
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "arch": gpu_arch(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "triton": triton.__version__,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        import vllm

        env["vllm"] = vllm.__version__
    except Exception:
        env["vllm"] = None
    try:
        from importlib.metadata import version

        env["aiter"] = version("amd-aiter")
    except Exception:
        env["aiter"] = None
    try:
        env["bench_git"] = subprocess.check_output(
            ["git", "-C", os.path.dirname(__file__), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        env["bench_git"] = None
    return env


def build_inputs(case: Case, pool_bytes: int, seed: int) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = "cuda"
    elem = 1 if case.kv_dtype == "fp8" else 2
    cache_dtype = fp8_dtype() if case.kv_dtype == "fp8" else torch.bfloat16
    out_dtype = torch.bfloat16
    H, D, P = case.num_heads, case.head_dim, case.page_size

    base, rem = divmod(case.total_tokens, case.num_requests)
    lens = [base + (1 if i < rem else 0) for i in range(case.num_requests)]
    if case.seq_start == "random":
        starts = [int(torch.randint(0, 4 * P, (1,), generator=gen)) for _ in lens]
    else:
        starts = [0] * len(lens)
    blocks_per_req = max(-(-(s + n) // P) for s, n in zip(starts, lens))
    needed = blocks_per_req * len(lens)
    per_block = 2 * P * H * D * elem
    num_blocks = max(needed, pool_bytes // per_block)

    def fill(t: torch.Tensor) -> torch.Tensor:
        step = max(1, (64 << 20) // max(1, t[0].numel()))
        for i in range(0, t.shape[0], step):
            chunk = t[i : i + step]
            chunk.copy_(torch.empty(chunk.shape, device=dev).uniform_(-1, 1).to(cache_dtype))
        return t

    if case.layout == "nhd_serving":
        kv = fill(torch.empty(num_blocks, H, P, 2 * D, dtype=cache_dtype, device=dev))
        key_cache, value_cache = kv.transpose(1, 2).split(D, dim=-1)
        ref_k, ref_v = key_cache, value_cache
    elif case.layout == "nhd_dense":
        key_cache = fill(torch.empty(num_blocks, P, H, D, dtype=cache_dtype, device=dev))
        value_cache = fill(torch.empty(num_blocks, P, H, D, dtype=cache_dtype, device=dev))
        ref_k, ref_v = key_cache, value_cache
    elif case.layout == "shuffle":
        kv = fill(torch.empty(num_blocks, 2, P, H * D, dtype=cache_dtype, device=dev))
        key_cache, value_cache = kv.unflatten(-1, (H, D)).unbind(1)
        x = 16 // elem
        # Memory order inside a block is the shuffled order; rebuild [B, P, H, D].
        ref_k = (
            kv[:, 0].reshape(num_blocks, H, D // x, P, x).permute(0, 3, 1, 2, 4)
            .reshape(num_blocks, P, H, D)
        )  # fmt: skip
        ref_v = (
            kv[:, 1].reshape(num_blocks, H, P // x, D, x).permute(0, 2, 4, 1, 3)
            .reshape(num_blocks, P, H, D)
        )  # fmt: skip
    else:
        raise ValueError(case.layout)

    perm = torch.randperm(num_blocks, generator=gen)[:needed]
    block_tables = perm.view(len(lens), blocks_per_req).to(torch.int32).to(dev)
    lens_t = torch.tensor(lens, dtype=torch.int32)
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(lens_t, 0)
    token_to_batch = torch.repeat_interleave(torch.arange(len(lens), dtype=torch.int32), lens_t)
    quant = case.kv_dtype == "fp8"
    k_scale = torch.tensor([0.5 if quant else 1.0], dtype=torch.float32, device=dev)
    v_scale = torch.tensor([0.25 if quant else 1.0], dtype=torch.float32, device=dev)
    sentinel = 7.0
    work = torch.full((2, case.total_tokens + 1, H, D), sentinel, dtype=out_dtype, device=dev)

    ref_key, ref_value = [], []
    bt_cpu = block_tables.cpu()
    for row, (s, n) in enumerate(zip(starts, lens)):
        pos = torch.arange(s, s + n)
        blk = bt_cpu[row, pos // P].long().to(dev)
        slot = (pos % P).to(dev)
        ref_key.append(ref_k[blk, slot])
        ref_value.append(ref_v[blk, slot])
    ref_key_t = torch.cat(ref_key)
    ref_value_t = torch.cat(ref_value)
    if quant:
        ref_key_t = (ref_key_t.float() * k_scale).to(out_dtype)
        ref_value_t = (ref_value_t.float() * v_scale).to(out_dtype)

    return dict(
        key_cache=key_cache,
        value_cache=value_cache,
        key=work[0],
        value=work[1],
        block_tables=block_tables,
        k_scales=k_scale,
        v_scales=v_scale,
        cu_seqlens_kv=cu.to(dev),
        token_to_batch=token_to_batch.to(dev),
        seq_starts=torch.tensor(starts, dtype=torch.int32, device=dev),
        dequant=quant,
        kv_cache_layout=case.kernel_layout,
        total_tokens=case.total_tokens,
        _work=work,
        _ref=(ref_key_t, ref_value_t),
        _sentinel=sentinel,
        _elem=elem,
    )


def call(cfg: LaunchConfig, inputs: dict) -> None:
    gather(cfg, **{k: v for k, v in inputs.items() if not k.startswith("_")})


def check(cfg: LaunchConfig, inputs: dict) -> bool:
    work = inputs["_work"]
    work.fill_(inputs["_sentinel"])
    call(cfg, inputs)
    torch.cuda.synchronize()
    n = inputs["total_tokens"]
    ref_k, ref_v = inputs["_ref"]
    return bool(
        torch.equal(work[0, :n], ref_k)
        and torch.equal(work[1, :n], ref_v)
        and (work[:, n:] == inputs["_sentinel"]).all()
    )


SLEEP_CYCLES = 200_000  # ~80-100 us at MI355X clocks: longer than one Python launch
TIMER_USED = ["event"]


def _prepare(mode: str, flush: torch.Tensor) -> None:
    # Keep the GPU busy before each timed launch so the CPU enqueues ahead and
    # the timing covers the kernel, not the Python launch latency.
    if mode == "cold":
        flush.zero_()
    else:
        torch.cuda._sleep(SLEEP_CYCLES)


def time_us(cfg: LaunchConfig, inputs: dict, mode: str, reps: int, flush: torch.Tensor,
            timer: str = "profiler"):
    """Sorted per-launch times in microseconds.

    `profiler` reads GPU kernel durations from torch.profiler. `event` brackets each
    launch with events, which adds a constant ~6 us on MI355X (validate_timing.py).
    """
    for _ in range(5):
        call(cfg, inputs)
    torch.cuda.synchronize()
    if timer == "profiler":
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(reps):
                _prepare(mode, flush)
                call(cfg, inputs)
            torch.cuda.synchronize()
        name = "_" + cfg.variant  # Triton may append a suffix to the kernel symbol
        durs = [
            e.device_time_total
            for e in prof.events()
            if e.name.startswith(name) and e.device_time_total > 0
        ]
        # The ROCm tracer drops some records (usually 1 of 50); a partial sample is fine.
        if len(durs) >= max(5, reps // 2):
            TIMER_USED[0] = f"profiler:{len(durs)}"
            return sorted(durs)
        print(f"profiler saw {len(durs)}/{reps} launches of {name}; falling back to events", file=sys.stderr)
    TIMER_USED[0] = "event"
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for s, e in zip(starts, ends):
        _prepare(mode, flush)
        s.record()
        call(cfg, inputs)
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends))


def configs_for(case: Case, variants: list[str], args, pr_only: bool) -> list[LaunchConfig]:
    elem = 1 if case.kv_dtype == "fp8" else 2
    H, D = case.num_heads, case.head_dim
    hb_max = triton.next_power_of_2(H)
    pr_hb = pr69379_head_block(H, D, case.kernel_layout, elem)
    out: list[LaunchConfig] = []
    dns_opts = [False] + ([True] if args.dns else []) + (["min"] if args.dns_min else [])
    if args.no_plain:
        dns_opts.remove(False)
    for dns in dns_opts:
        if "baseline" in variants:
            for w in [4] if pr_only else args.num_warps:
                out.append(LaunchConfig("baseline", dns=dns, num_warps=w))
        if "headblock" in variants:
            hbs = [pr_hb] if pr_only else [hb for hb in args.head_blocks if hb <= hb_max]
            for hb in hbs:
                if hb * D > MAX_TILE_ELEMENTS:
                    continue
                for w in [4] if pr_only else args.num_warps:
                    out.append(LaunchConfig("headblock", dns=dns, head_block=hb, num_warps=w))
        if "tokenblock" in variants and case.kernel_layout == "NHD" and not pr_only:
            for hb, tb, w in itertools.product(
                [hb for hb in args.head_blocks if hb <= hb_max], args.token_blocks, args.num_warps
            ):
                if tb == 1 or hb * tb * D > MAX_TILE_ELEMENTS:
                    continue
                out.append(LaunchConfig("tokenblock", dns=dns, head_block=hb, token_block=tb, num_warps=w))
    return out


def parse_ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def parse_strs(s: str) -> list[str]:
    return [v for v in s.split(",") if v]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default="ergo")
    p.add_argument("--geometries", help="heads x head_dim list, e.g. 1x128,8x128")
    p.add_argument("--kv-dtypes", type=parse_strs)
    p.add_argument("--layouts", type=parse_strs)
    p.add_argument("--tokens", type=parse_ints)
    p.add_argument("--requests", type=parse_ints)
    p.add_argument("--variants", type=parse_strs)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--seq-start", choices=["zero", "random"], default="zero")
    p.add_argument("--head-blocks", type=parse_ints, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--token-blocks", type=parse_ints, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--num-warps", type=parse_ints, default=[1, 2, 4, 8])
    p.add_argument("--dns", action="store_true", help="also time the vllm#68116 do_not_specialize builds")
    p.add_argument("--dns-min", action="store_true", help="also time builds with only DNS_MIN unspecialized")
    p.add_argument("--no-plain", action="store_true", help="skip the fully specialized builds")
    p.add_argument("--modes", type=parse_strs, default=["cold", "warm"])
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--pool-gib", type=float, default=4.0, help="KV pool size; keep above the 256 MB Infinity Cache")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timer", choices=["profiler", "event"], default="profiler")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th case starting at i (one process per GPU)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    shard_i, shard_n = (int(v) for v in args.shard.split("/"))

    preset = PRESETS[args.preset]
    geoms = (
        [tuple(int(v) for v in g.split("x")) for g in args.geometries.split(",")]
        if args.geometries
        else preset["geometries"]
    )
    kv_dtypes = args.kv_dtypes or preset["kv_dtypes"]
    layouts = args.layouts or preset["layouts"]
    tokens = args.tokens or preset["tokens"]
    requests = args.requests or preset["requests"]
    variants = args.variants or preset["variants"]
    pr_only = preset["pr_only"]

    env = environment()
    peak = PEAK_TBPS.get(env["arch"])
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    pool_bytes = int(args.pool_gib * (1 << 30))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_rows = 0
    with open(args.out, "a") as f:
        all_cases = [
            c for c in itertools.product(geoms, kv_dtypes, layouts, tokens, requests) if c[4] <= c[3]
        ]
        for (H, D), dt, lay, T, R in all_cases[shard_i::shard_n]:
            case = Case(H, D, dt, lay, T, R, args.page_size, args.seq_start)
            try:
                inputs = build_inputs(case, pool_bytes, args.seed)
            except torch.cuda.OutOfMemoryError:
                print(f"skip {case}: OOM building inputs", file=sys.stderr)
                continue
            elem = inputs["_elem"]
            moved = T * H * D * 2 * (elem + 2)  # K and V: read cache, write BF16
            for cfg in configs_for(case, variants, args, pr_only):
                row = {"env": env, "case": asdict(case), "cfg": asdict(cfg), "label": cfg.label(),
                       "timer": args.timer, "seed": args.seed}
                try:
                    ok = check(cfg, inputs)
                except Exception as exc:  # compile or launch failure
                    row.update(correct=False, error=f"{type(exc).__name__}: {exc}"[:500])
                    f.write(json.dumps(row) + "\n")
                    continue
                row["correct"] = ok
                if ok:
                    for mode in args.modes:
                        ts = time_us(cfg, inputs, mode, args.reps, flush, args.timer)
                        med = statistics.median(ts)
                        row[mode] = {
                            "median_us": med,
                            "p10_us": ts[len(ts) // 10],
                            "p90_us": ts[(9 * len(ts)) // 10],
                            "tbps": moved / med / 1e6,
                            "pct_peak": (moved / med / 1e6 / peak * 100) if peak else None,
                            "timer": TIMER_USED[0],
                        }
                f.write(json.dumps(row) + "\n")
                f.flush()
                n_rows += 1
                cold = row.get("cold", {}).get("median_us")
                print(f"{cfg.label():32s} {H}x{D} {dt} {lay} T={T} R={R} ok={ok} cold={cold}")
            del inputs
            torch.cuda.empty_cache()
    print(f"wrote {n_rows} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
