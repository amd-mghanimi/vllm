#!/usr/bin/env python3
"""Probe AITER `unified_attention` variants over Ergo's decode domain, on one GPU.

Builds caches shaped like Ergo's at TP8 (1 KV head of 128, 8 query heads, 32-token
pages, pools past 2 GB): the 16 global layers (FP8 cache, no window), the 48
sliding-window layers (BF16, window 512) and the DSpark drafter's layers (BF16,
window 32768). For each, calls the launcher over requests x query tokens x
context lengths exactly as `AiterUnifiedAttentionDecodeKernel` does, and reports
host time and how many variants each AITER kernel compiled.

  python ua_probe.py --layers global,swa,draft --max-num-seqs 256 --max-q 9
  python ua_probe.py --dns-num-seqs   # also unspecialize num_seqs in the kernels
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time

import torch


def kernels():
    """AITER's unified-attention JIT kernels, wherever they are defined."""
    import importlib

    for mod in ("aiter.ops.triton.attention.unified_attention",
                "aiter.ops.triton._triton_kernels.attention.unified_attention"):
        importlib.import_module(mod)
    names = ("kernel_unified_attention", "reduce_segments", "_unified_attention_gluon_kernel")
    out = {}
    for mname, m in list(sys.modules.items()):
        if not mname.startswith("aiter"):
            continue
        for name in names:
            obj = getattr(m, name, None)
            if obj is not None and id(obj) not in {id(v) for v in out.values()}:
                out[f"{mname}.{name}"] = obj
    return out


COMPILES: list = []
POINT = [None]


def install_hook():
    from triton import knobs

    prev = knobs.runtime.jit_post_compile_hook

    def hook(**kw):
        fn = kw.get("fn")
        name = getattr(fn, "name", None) or getattr(getattr(fn, "jit_function", None), "__name__", "?")
        COMPILES.append((name, POINT[0], str(kw.get("key"))[:3000]))
        return prev(**kw) if prev else None

    knobs.runtime.jit_post_compile_hook = hook


def count(kerns) -> dict:
    res = {}
    for name, k in kerns.items():
        fn = getattr(k, "fn", k)  # autotuner / heuristics wrap the JITFunction
        caches = getattr(fn, "device_caches", {})
        res[name] = sum(len(c[0]) for c in caches.values())
    return res


def unspecialize(kerns, names=("num_seqs",)):
    for k in kerns.values():
        fn = k if hasattr(k, "params") else getattr(k, "fn", k)
        for p in getattr(fn, "params", []):
            if p.name in names:
                p.do_not_specialize = True
        fn.device_caches.clear() if hasattr(fn, "device_caches") else None


def make_layer(kind: str, device):
    page, heads, kv_heads, hd = 32, 8, 1, 128
    if kind == "global":
        dtype, window = torch.float8_e4m3fn, (-1, -1)
    elif kind == "swa":
        dtype, window = torch.bfloat16, (511, 0)
    else:  # drafter
        dtype, window = torch.bfloat16, (32767, 0)
    elem = 1 if dtype == torch.float8_e4m3fn else 2
    num_blocks = (2**31) // (page * kv_heads * 2 * hd * elem) + 64
    raw = torch.empty(num_blocks, kv_heads, page, 2 * hd * elem, dtype=torch.uint8, device=device)
    kv = raw.view(dtype)
    k, v = kv.transpose(1, 2).split(hd, dim=-1)
    return dict(k=k, v=v, heads=heads, kv_heads=kv_heads, hd=hd, page=page, window=window,
                dequant=elem == 1, raw=raw)


def context_lengths(max_model_len: int) -> list[int]:
    lengths = {max_model_len}
    p = 1
    while p <= max_model_len:
        lengths.update((p, p + 1))
        p *= 2
    return sorted(n for n in lengths if n <= max_model_len)


def run_domain(L, max_num_seqs, max_q, max_model_len, q_lens=None, seq_grid=None):
    from aiter.ops.triton.unified_attention import unified_attention

    dev = L["k"].device
    q = torch.zeros(max_num_seqs * max_q, L["heads"], L["hd"], dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(q)
    seq_lens = torch.full((max_num_seqs,), max_q, dtype=torch.int32, device=dev)
    bt = torch.zeros(max_num_seqs, -(-max_model_len // L["page"]), dtype=torch.int32, device=dev)
    scale = torch.ones((), dtype=torch.float32, device=dev)
    calls = 0
    for ql in q_lens or range(1, max_q + 1):
        starts = torch.arange(0, (max_num_seqs + 1) * ql, ql, dtype=torch.int32, device=dev)
        for n in seq_grid or range(1, max_num_seqs + 1):
            desc = (scale.expand(n, L["kv_heads"]),) * 2 if L["dequant"] else (None, None)
            for kv in context_lengths(max_model_len):
                if kv < ql:
                    continue
                POINT[0] = (n, ql, kv)
                unified_attention(
                    q=q[: n * ql], k=L["k"], v=L["v"], out=out[: n * ql],
                    cu_seqlens_q=starts[: n + 1], max_seqlen_q=ql, seqused_k=seq_lens[:n],
                    max_seqlen_k=kv, softmax_scale=L["hd"] ** -0.5, causal=True,
                    alibi_slopes=None, window_size=L["window"], block_table=bt[:n], softcap=0.0,
                    q_descale=None, k_descale=desc[0], v_descale=desc[1], sinks=None,
                )  # fmt: skip
                calls += 1
    torch.cuda.synchronize()
    return calls


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", default="global,swa,draft")
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--max-q", type=int, default=9)
    p.add_argument("--max-model-len", type=int, default=65536)
    p.add_argument("--dns-num-seqs", action="store_true")
    p.add_argument("--q-lens", help="comma list of query lengths (default 1..max-q)")
    p.add_argument("--compile-only", action="store_true",
                   help="wrap the sweep in vLLM's _compile_only (attn-warmup overlay)")
    p.add_argument("--out")
    a = p.parse_args()
    dev = torch.device("cuda")
    install_hook()
    kerns = kernels()
    if a.dns_num_seqs:
        unspecialize(kerns)
    report = {"dns_num_seqs": a.dns_num_seqs, "layers": {}}
    for kind in a.layers.split(","):
        L = make_layer(kind, dev)
        before = len(COMPILES)
        t0 = time.perf_counter()
        qls = [int(x) for x in a.q_lens.split(",")] if a.q_lens else None
        import contextlib

        ctx = contextlib.nullcontext
        if a.compile_only:
            from vllm.v1.attention.backends.rocm_aiter_fa import _compile_only as ctx
        with ctx():
            calls = run_domain(L, a.max_num_seqs, a.max_q, a.max_model_len, q_lens=qls)
        dt = time.perf_counter() - t0
        mine = COMPILES[before:]
        new = {}
        for name, _, _ in mine:
            new[name] = new.get(name, 0) + 1
        # Second pass: everything is compiled, so this is the pure host cost.
        t1 = time.perf_counter()
        with ctx():
            run_domain(L, a.max_num_seqs, a.max_q, a.max_model_len, q_lens=qls)
        host = time.perf_counter() - t1
        report["layers"][kind] = dict(calls=calls, first_pass_s=dt, warm_pass_s=host,
                                      us_per_call=host / calls * 1e6, new_variants=new,
                                      compiles=[(n, pt, key) for n, pt, key in mine])
        print(kind, json.dumps({k: v for k, v in report["layers"][kind].items() if k != "compiles"}))
        for n, pt, _ in mine:
            print("   compile", n, "at (num_seqs, q, max_seqlen_k) =", pt)
        del L
        torch.cuda.empty_cache()
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
