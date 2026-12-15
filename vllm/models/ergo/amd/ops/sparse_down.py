"""Activation-sparse routed down projection (GEMM2) for Ergo's ROCm MoE.

Enabled by ERGO_SPARSE_DOWN=1 for steps with at most
ERGO_SPARSE_DOWN_MAX_TOKENS tokens (default 128); larger steps keep CK stage 2.
ERGO_SPARSE_DOWN_KERNEL picks the main kernel: "triton" (default) or "flydsl"
(sparse_gemm2.py). Both use the same W2 copy and compaction.

Replaces the second `moe_sorting` and `cktile_moe_stage2` in
`rocm_aiter_relu2_mxfp4_routes`. It reuses stage 1's top-k sort, compacts each
sorted block of routes to the channel pairs that fire for any of its routes,
and reads only those W2 rows. Output matches CK stage 2 on top-1 rows: one
unweighted BF16 row per route `[T * top_k, N]`, zero for routes of other ranks.

W2 is re-laid out once per layer, on the first call (vLLM's memory-profile
pass, so the copy is charged before the KV cache is sized), from the
CK-preshuffled weights: "pairtile256" `[E, N / 256, K / 2, 256]` bytes, byte
(j, n) holding channels 2j (low nibble) and 2j + 1 of column n; E8M0 scales
`[E, N / 256, K / 32, 256]`. The copy is the same size as W2 (16 MiB FP4 +
1 MiB E8M0 per expert), so W2 is held twice.
"""

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("ERGO_SPARSE_DOWN", "0") == "1"
MAX_TOKENS = int(os.environ.get("ERGO_SPARSE_DOWN_MAX_TOKENS", "128"))
BLOCK_N = 256
BLOCK_P = int(os.environ.get("ERGO_SPARSE_DOWN_BLOCK_P", "32"))
NUM_STAGES = int(os.environ.get("ERGO_SPARSE_DOWN_STAGES", "3"))
# Column slots per lane of the permuted W2 copy each kernel reads (sparse_gemm2_v1/v2/v3.py); 0 = plain layout.
KERNEL_NC = {"triton": 0, "flydsl": 0, "flydsl1": 4, "flydsl2": 16, "flydsl3": 16, "flydsl4": 16, "flydsl5": 16,
             "flydsl6": 16}
KERNEL = os.environ.get("ERGO_SPARSE_DOWN_KERNEL", "triton")
FLY_P = int(os.environ.get("ERGO_SPARSE_DOWN_P", "3"))
FLY_ABL = int(os.environ.get("ERGO_SPARSE_DOWN_ABL", "0"))  # timing ablations only, output is wrong
# ERGO_SPARSE_DOWN_MODE=alloc: build and keep the second W2 copy but never use it (control arm for the
# memory-footprint question: same VRAM, same KV cache, no kernel change).
ALLOC_ONLY = os.environ.get("ERGO_SPARSE_DOWN_MODE", "run") == "alloc"
FUSED = ("flydsl4", "flydsl5", "flydsl6")
_warmed: set = set()
assert KERNEL in KERNEL_NC, KERNEL

_copies: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_perms: dict[tuple, torch.Tensor] = {}
_ones: dict[torch.device, torch.Tensor] = {}


def _inverse_byte_perm(shuffle, shape, device) -> torch.Tensor:
    """`p` with shuffle(x).flatten() == x.flatten()[p] for any uint8 `x` of
    `shape`, found by shuffling the index's bytes. Requires `shuffle` to be a
    pure byte permutation (checked: same numel, and a random round trip)."""
    numel = 1
    for d in shape:
        numel *= d
    idx = torch.arange(numel, dtype=torch.int64, device=device)
    p = torch.zeros(numel, dtype=torch.int64, device=device)
    for b in range(4):
        byte = ((idx >> (8 * b)) & 0xFF).to(torch.uint8).view(shape)
        out = shuffle(byte).contiguous().view(torch.uint8).flatten()
        assert out.numel() == numel, "shuffle is not a pure permutation"
        p |= out.to(torch.int64) << (8 * b)
    x = torch.randint(0, 256, shape, dtype=torch.uint8, device=device)
    assert torch.equal(shuffle(x).contiguous().view(torch.uint8).flatten(), x.flatten()[p])
    return p


def _unshuffle(t: torch.Tensor, shuffle, expert_shape, num_experts) -> torch.Tensor:
    """Checkpoint-layout `[E, *expert_shape]` uint8 from a shuffled tensor, one
    expert at a time with one permutation (the shuffle acts per expert)."""
    key = (shuffle.__name__, tuple(expert_shape), t.device)
    if key not in _perms:
        _perms[key] = _inverse_byte_perm(shuffle, (1, *expert_shape), t.device)
    p = _perms[key]
    flat = t.contiguous().view(torch.uint8).view(num_experts, -1)
    out = torch.empty(num_experts, p.numel(), dtype=torch.uint8, device=t.device)
    out.index_copy_(1, p, flat)
    return out.view(num_experts, *expert_shape)


def _shuffle_w2(x: torch.Tensor) -> torch.Tensor:
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_weight_a16w4

    return shuffle_weight_a16w4(x.view(dtypes.fp4x2), 16, False)


def _shuffle_s2(x: torch.Tensor) -> torch.Tensor:
    from aiter import dtypes
    from aiter.ops.shuffle import shuffle_scale_a16w4

    return shuffle_scale_a16w4(x.view(dtypes.fp8_e8m0).reshape(-1, x.shape[-1]), x.shape[0], False)


def _permute_cols(x: torch.Tensor, nc: int) -> torch.Tensor:
    """`[..., 256]` -> within each wave's 16 * nc columns, stored n_slot * nc + ni holds actual
    ni * 16 + n_slot (so a lane's nc MFMA column slots are nc adjacent bytes)."""
    lead = x.shape[:-1]
    waves = BLOCK_N // (16 * nc)
    return x.reshape(*lead, waves, nc, 16).transpose(-1, -2).reshape(*lead, BLOCK_N)


def to_pairtile(w2: torch.Tensor, w2_scale: torch.Tensor, nc: int = 0):
    """Checkpoint W2 `[E, N, K / 2]` and E8M0 `[E, N, K / 32]` -> pairtile256
    (columns permuted for `nc` > 0)."""
    E, N, half_k = w2.shape
    w = w2.transpose(1, 2).reshape(E, half_k, N // BLOCK_N, BLOCK_N).permute(0, 2, 1, 3)
    s = w2_scale.transpose(1, 2).reshape(E, -1, N // BLOCK_N, BLOCK_N).permute(0, 2, 1, 3)
    if nc:
        w, s = _permute_cols(w, nc), _permute_cols(s, nc)
    return w.contiguous(), s.contiguous()


def _copy_for(w2: torch.Tensor, w2_scale: torch.Tensor, N: int, K: int, nc: int = 0):
    key = (w2.data_ptr(), nc)
    if key not in _copies:
        E = w2.shape[0]
        w = _unshuffle(w2, _shuffle_w2, (N, K // 2), E)
        s = _unshuffle(w2_scale, _shuffle_s2, (N, K // 32), E)
        _copies[key] = to_pairtile(w, s, nc)
        del w, s
    return _copies[key]


def maybe_run(act, w2, w2_scale, sorted_ids, sorted_expert_ids, num_valid_ids, block_m):
    """Per-route rows from stage 1's sort, or None to fall back to CK."""
    if not ENABLED:
        return None
    num_tokens, top_k, K = act.shape
    N = w2.shape[1]
    # Built on any call, so the profile pass (more tokens than MAX_TOKENS)
    # charges the copy and graph capture never allocates it.
    nc = KERNEL_NC[KERNEL]
    if (w2.data_ptr(), nc) not in _copies:
        assert not torch.cuda.is_current_stream_capturing(), "W2 copy built under graph capture"
    w, ws = _copy_for(w2, w2_scale, N, K, nc)
    if ALLOC_ONLY:
        return None
    if KERNEL != "triton":
        # On the profile pass (before any graph capture), whatever the token count: the decode-time
        # kernel (BM = 16) is compiled here so that no JIT compile can land inside a CUDA graph capture.
        _warm_fly(w, ws, act.device, N, K, top_k, 16)
    if num_tokens > MAX_TOKENS:
        return None
    if KERNEL in FUSED and block_m != 16:
        return None  # the fused kernels are decode-only (BM = 16)
    out = torch.zeros(num_tokens * top_k, N, dtype=act.dtype, device=act.device)
    nb = sorted_expert_ids.numel()
    if KERNEL in FUSED:
        _launch_fused(act.view(num_tokens * top_k, K), w, ws, out, sorted_ids, sorted_expert_ids,
                      num_valid_ids, num_tokens, top_k, block_m)
        return out
    idx = torch.empty(nb, K // 2, dtype=torch.int32, device=act.device)
    cnt = torch.empty(nb, dtype=torch.int32, device=act.device)
    a2 = act.view(num_tokens * top_k, K)
    if KERNEL != "triton":
        _run_flydsl(a2, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, idx, cnt,
                    num_tokens, top_k, block_m)
        return out
    acomp = torch.empty(nb, 2, block_m, K // 2, dtype=act.dtype, device=act.device)
    _compact_kernel[(min(nb, 256), K // 512)](
        a2, idx, cnt, acomp, out, sorted_ids, num_valid_ids, num_tokens,
        TOPK=top_k, K=K, N=N, BLOCK_M=block_m, CHUNK=512, ZERO_OUT=False, INTERLEAVE=False,
        num_warps=4,
    )
    _gather_down_kernel[(N // BLOCK_N, min(nb, 64))](
        a2, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, idx, cnt, acomp, num_tokens,
        TOPK=top_k, K=K, N=N, BLOCK_M=block_m, BLOCK_N=BLOCK_N, BLOCK_P=BLOCK_P,
        num_warps=4, num_stages=NUM_STAGES,
    )
    return out


def _fly_prepare(a2, out, sorted_ids, num_valid_ids, idx, cnt, num_tokens, top_k, block_m):
    """Compaction for the FlyDSL kernels: interleaved compact rows (the tail past 2 cnt reads as zero)."""
    K, N = a2.shape[1], out.shape[1]
    nb = idx.shape[0]
    # One extra row block of slack: v2 may read a full micro-step past the last kept pair.
    acomp = torch.zeros(nb * block_m + block_m, K, dtype=a2.dtype, device=a2.device)
    _compact_kernel[(min(nb, 256), K // 512)](
        a2, idx, cnt, acomp, out, sorted_ids, num_valid_ids, num_tokens,
        TOPK=top_k, K=K, N=N, BLOCK_M=block_m, CHUNK=512, ZERO_OUT=False, INTERLEAVE=True,
        num_warps=4,
    )
    return acomp


def _fly_launch(acomp, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, idx, cnt,
                num_tokens, top_k, block_m):
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    if KERNEL == "flydsl1":
        from .sparse_gemm2_v1 import compile_sparse_gemm2_v1 as compile_sparse_gemm2, grid
    elif KERNEL == "flydsl2":
        from .sparse_gemm2_v2 import compile_sparse_gemm2_v2 as compile_sparse_gemm2, grid
    elif KERNEL == "flydsl3":
        from .sparse_gemm2_v3 import compile_sparse_gemm2_v3, grid

        def compile_sparse_gemm2(**kw):
            return compile_sparse_gemm2_v3(P=FLY_P, **kw)
    else:
        from .sparse_gemm2 import compile_sparse_gemm2, grid

    K, N = acomp.shape[1], out.shape[1]
    nb = sorted_expert_ids.numel()
    dev = acomp.device
    ones = _ones.get(dev)
    if ones is None or ones.numel() < nb * block_m:
        ones = _ones[dev] = torch.ones(max(nb * block_m, 1 << 14), dtype=torch.float32, device=dev)
    launch = compile_sparse_gemm2(BM=block_m, N_OUT=N, K=K, TOPK=top_k)
    _run_compiled(
        launch,
        acomp.data_ptr(), w.data_ptr(), ws.data_ptr(), sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(), sorted_ids.data_ptr(), ones.data_ptr(), idx.data_ptr(),
        cnt.data_ptr(), int(num_tokens), grid(nb, N), out.data_ptr(), torch.cuda.current_stream(),
    )


def _warm_fly(w, ws, device, N, K, top_k, block_m):
    """Compile (and run once, on dummy data) the FlyDSL kernel for this shape before any CUDA graph is
    captured: the first real call may be inside a capture, where a JIT compile must not happen."""
    key = (KERNEL, N, K, top_k, block_m, FLY_P, FLY_ABL)
    if key in _warmed:
        return
    assert not torch.cuda.is_current_stream_capturing(), "FlyDSL kernel first used under graph capture"
    T = 1
    act = torch.zeros(T, top_k, K, dtype=torch.bfloat16, device=device)
    out = torch.zeros(T * top_k, N, dtype=torch.bfloat16, device=device)
    sid = torch.full((block_m,), T | (0 << 24), dtype=torch.int32, device=device)  # all padding (token == T)
    seid = torch.zeros(1, dtype=torch.int32, device=device)
    nvalid = torch.full((1,), block_m, dtype=torch.int32, device=device)
    idx = torch.empty(1, K // 2, dtype=torch.int32, device=device)
    cnt = torch.zeros(1, dtype=torch.int32, device=device)
    if KERNEL in FUSED:
        _launch_fused(act.view(T * top_k, K), w, ws, out, sid, seid, nvalid, T, top_k, block_m)
    else:
        acomp = _fly_prepare(act.view(T * top_k, K), out, sid, nvalid, idx, cnt, T, top_k, block_m)
        _fly_launch(acomp, w, ws, out, sid, seid, nvalid, idx, cnt, T, top_k, block_m)
    torch.cuda.synchronize()
    _warmed.add(key)


def _launch_fused(a2, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, num_tokens, top_k, block_m):
    """flydsl4/5/6: scan, compaction and GEMM2 in one kernel (sparse_gemm2_v4/v5/v6.py)."""
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    K, N = a2.shape[1], out.shape[1]
    nb = sorted_expert_ids.numel()
    kw = dict(BM=block_m, N_OUT=N, K=K, TOPK=top_k, P=FLY_P, ABL=FLY_ABL)
    if KERNEL == "flydsl6":
        from .sparse_gemm2_v6 import compile_sparse_gemm2_v6, grid as grid_v6

        launch = compile_sparse_gemm2_v6(TPW=1, **kw)
        n_wg = grid_v6(nb, N, 1)
    else:
        if KERNEL == "flydsl5":
            from .sparse_gemm2_v5 import compile_sparse_gemm2_v5 as compile_sparse_gemm2_v4, grid
        else:
            from .sparse_gemm2_v4 import compile_sparse_gemm2_v4, grid
        launch = compile_sparse_gemm2_v4(**kw)
        n_wg = grid(nb, N)

    dev = a2.device
    ones = _ones.get(dev)
    if ones is None or ones.numel() < nb * block_m:
        ones = _ones[dev] = torch.ones(max(nb * block_m, 1 << 14), dtype=torch.float32, device=dev)
    _run_compiled(
        launch,
        a2.data_ptr(), w.data_ptr(), ws.data_ptr(), sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(), sorted_ids.data_ptr(), ones.data_ptr(),
        int(num_tokens), n_wg, out.data_ptr(), torch.cuda.current_stream(),
    )


def _run_flydsl(a2, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, idx, cnt,
                num_tokens, top_k, block_m):
    acomp = _fly_prepare(a2, out, sorted_ids, num_valid_ids, idx, cnt, num_tokens, top_k, block_m)
    _fly_launch(acomp, w, ws, out, sorted_ids, sorted_expert_ids, num_valid_ids, idx, cnt,
                num_tokens, top_k, block_m)


@triton.jit
def _compact_kernel(
    act_ptr,
    idx_ptr,
    cnt_ptr,
    acomp_ptr,
    out_ptr,
    sorted_ids_ptr,
    num_valid_ptr,
    T,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CHUNK: tl.constexpr,
    ZERO_OUT: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    """idx[b, :cnt[b]] = the pairs j where channel 2j or 2j + 1 fires for a
    route of sorted block b, ascending; acomp[b, 0 / 1, m, p] = the even / odd
    channel of kept pair p for route m, or with INTERLEAVE acomp[b * BLOCK_M + m,
    2p + 0 / 1]. One program per (block, K chunk); a program counts the earlier
    chunks of its block to find its offset."""
    num_blocks = tl.cdiv(tl.load(num_valid_ptr), BLOCK_M)
    c = tl.program_id(1)
    for b in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        ids = tl.load(sorted_ids_ptr + b * BLOCK_M + tl.arange(0, BLOCK_M))
        tok = ids & 0xFFFFFF
        valid = tok < T
        row = tl.where(valid, tok * TOPK + (ids >> 24), 0).to(tl.int64)
        a_rows = act_ptr + row[:, None] * K
        base = 0
        for k0 in range(0, c * CHUNK, CHUNK):
            a = tl.load(a_rows + k0 + tl.arange(0, CHUNK)[None, :], mask=valid[:, None], other=0.0)
            fired = tl.max((a != 0).to(tl.int32), axis=0)
            base += tl.sum(tl.max(tl.reshape(fired, (CHUNK // 2, 2)), axis=1), axis=0)
        k0 = c * CHUNK
        a = tl.load(a_rows + k0 + tl.arange(0, CHUNK)[None, :], mask=valid[:, None], other=0.0)
        fired = tl.max((a != 0).to(tl.int32), axis=0)
        keep = tl.max(tl.reshape(fired, (CHUNK // 2, 2)), axis=1)
        pos = base + tl.cumsum(keep, axis=0) - 1
        j = k0 // 2 + tl.arange(0, CHUNK // 2)
        km = keep > 0
        tl.store(idx_ptr + b * (K // 2) + pos, j, mask=km)
        ae, ao = tl.split(tl.reshape(a, (BLOCK_M, CHUNK // 2, 2)))
        if INTERLEAVE:
            dst = acomp_ptr + (b * BLOCK_M + tl.arange(0, BLOCK_M))[:, None].to(tl.int64) * K + 2 * pos[None, :]
            tl.store(dst, ae, mask=km[None, :])
            tl.store(dst + 1, ao, mask=km[None, :])
        else:
            dst = acomp_ptr + b * 2 * BLOCK_M * (K // 2) + tl.arange(0, BLOCK_M)[:, None] * (K // 2) + pos[None, :]
            tl.store(dst, ae, mask=km[None, :])
            tl.store(dst + BLOCK_M * (K // 2), ao, mask=km[None, :])
        if c == tl.num_programs(1) - 1:
            tl.store(cnt_ptr + b, base + tl.sum(keep, axis=0))
        if ZERO_OUT:
            for n0 in range(c * (N // (K // CHUNK)), (c + 1) * (N // (K // CHUNK)), 512):
                offs_n = n0 + tl.arange(0, 512)
                tl.store(
                    out_ptr + row[:, None] * N + offs_n[None, :],
                    tl.zeros((BLOCK_M, 512), out_ptr.dtype.element_ty),
                    mask=valid[:, None],
                )


@triton.jit
def _dequant_pk(w, s):
    """FP4 pairs (byte: low nibble = channel 2j) x E8M0 scale -> bf16 (2j, 2j+1)."""
    scale = (s.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    x = tl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp4 $0, $1, $2",
        "=v,v,v",
        [w.to(tl.uint32), scale],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (x & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = (x >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return lo, hi


@triton.jit
def _gather_down_kernel(
    act_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    sorted_ids_ptr,
    sorted_eids_ptr,
    num_valid_ptr,
    idx_ptr,
    cnt_ptr,
    acomp_ptr,
    T,
    TOPK: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Loops over each sorted block's kept pairs only; writes its routes' rows."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    num_blocks = tl.cdiv(tl.load(num_valid_ptr), BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    for b in range(pid_m, num_blocks, tl.num_programs(1)):
        e = tl.load(sorted_eids_ptr + b).to(tl.int64)
        ids = tl.load(sorted_ids_ptr + b * BLOCK_M + tl.arange(0, BLOCK_M))
        tok = ids & 0xFFFFFF
        valid = tok < T
        row = tl.where(valid, tok * TOPK + (ids >> 24), 0).to(tl.int64)
        w_base = w_ptr + e * K * (N // 2) + pid_n * (K // 2) * BLOCK_N
        s_base = ws_ptr + e * (K // 32) * N + pid_n * (K // 32) * BLOCK_N
        cnt = tl.load(cnt_ptr + b)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        a_base = acomp_ptr + b * 2 * BLOCK_M * (K // 2) + tl.arange(0, BLOCK_M)[:, None] * (K // 2)
        for i in range(0, cnt, BLOCK_P):
            offs = i + tl.arange(0, BLOCK_P)
            m = offs < cnt
            j = tl.load(idx_ptr + b * (K // 2) + offs, mask=m, other=0)
            w = tl.load(w_base + j[:, None] * BLOCK_N + cols[None, :], mask=m[:, None], other=0)
            s = tl.load(s_base + (j // 16)[:, None] * BLOCK_N + cols[None, :])
            a_e = tl.load(a_base + offs[None, :], mask=m[None, :], other=0.0)
            a_o = tl.load(a_base + BLOCK_M * (K // 2) + offs[None, :], mask=m[None, :], other=0.0)
            lo, hi = _dequant_pk(w, s)
            acc = tl.dot(a_e, lo, acc)
            acc = tl.dot(a_o, hi, acc)
        tl.store(
            out_ptr + row[:, None] * N + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=valid[:, None],
        )
