# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The next layer's attention front at the end of the launch: its wqkv GEMV on
`out` (bf16, fp32 accumulation, K split 4, on the front tasks), then a task a
(head, token group): the per-head q / k RMSNorm and, on sliding-window layers, the
interleaved RoPE, in fp32 with `ops/attention.py`'s roundings -> `q_out`,
`k_out`, `v_out`, the next attention's inputs, and k / v into its paged KV
cache (`kv` != 0) in place of the attention's own cache update.

    gemv   (CTAs F0 .. N0 - 1): 32 qkv rows x a quarter of K (the token rows
           read once for both row groups) -> fp32 partials (FPART)
    heads  (CTAs N0 ..): a wave a token, two elements a lane (an interleaved
           RoPE pair): the K parts added in order and rounded to bf16 (the
           GEMM's output), the norm and RoPE -> the outputs
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common.ops import fresh
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    lds_barrier,
    mfma_bf16,
    rsrc,
    sched_barrier,
    st,
    traced,
    wave_sum,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import gemv
from vllm.models.ergo.amd.mono.stages.boundary import fp8x2

H, ROWS, D = L.HIDDEN, L.ROWS, L.HEAD_DIM
TASK_GROUPS = 2  # row groups a task: the token rows read once for both
PARTS = 4
PART_K = H // PARTS
GEMV_CTAS = 160  # CTAs F0 .. N0 - 1 (1 task/CTA at TP8, 2 at TP4)
F0 = L.NRED  # the GEMV tasks' CTAs: 64 .. 223
N0 = F0 + GEMV_CTAS  # the head tasks' CTAs: 224 .. (`head_groups`)
REARM_CTAS = 8  # CTAs at least past the heads (`experts.stage_inter_rearm`)


def qkv_rows(tp: int = L.TP) -> int:
    return L.qkv_rows(tp)


def heads(tp: int = L.TP) -> int:
    return L.qh(tp) + 2 * L.kvh(tp)


def tasks(tp: int = L.TP) -> int:
    return (qkv_rows(tp) // ROWS) // TASK_GROUPS * PARTS  # 160 (TP8), 320 (TP4)


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def _task(task):
    """(first row group, K part) of GEMV task `task`."""
    return task // PARTS * TASK_GROUPS, task % PARTS


def loads(c, task):
    """GEMV task (row groups g, g + 1, K part q): this wave's wqkv rows."""
    g, q = _task(task)
    return [
        gemv.loads(
            c["lane"],
            c["wave"],
            c["args"]["w_qkv"],
            (g + i) * ROWS,
            PART_K,
            ldk=H,
            k0=q * PART_K,
            packed=c["packed"]["w_qkv"],
        )
        for i in range(TASK_GROUPS)
    ]


@traced
def wait_out(c):
    """Every boundary task's OUTF: `out` is complete."""
    n = c["blocks"] if c.get("split_b", False) else L.NRED
    if c["tid"] < n:
        c["poll"]([(CP.mine(c, "outf"), c["tid"], 1)])
    gpu.barrier()


def _mfmas(lane, wave, x, k0, s, ops):
    """`gemv.mfmas_global` for every row group of `ops` across `nt` 16-token
    tiles on one read of the weights and one read of each token row for both
    row groups (bf16 `[s, H]` at `x`, columns k0 .. k0 + PART_K)."""
    nt = L.ntiles(s)
    per, n = gemv.chunks(PART_K)
    g = lane // ROWS
    r_x = rsrc(x)
    accs = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in ops] for _ in range(nt)]
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
        for q in range_constexpr(4):
            xbs = [
                fx.Vector(
                    bo.buffer_load(
                        r_x,
                        (
                            fx.min(tm * L.TILE_M + lane % ROWS, s - 1) * H
                            + k0
                            + kk
                            + 32 * q
                        )
                        // 2,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for tm in range_constexpr(nt)
            ]
            for tm in range_constexpr(nt):
                xb = xbs[tm]
                if const_expr(gemv.const_live(per, n)):
                    live = wave + WAVES * i < n
                    xb = fx.Vector.from_elements(
                        [live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32
                    )
                xbf = xb.bitcast(fx.BFloat16)
                for j in range_constexpr(len(ops)):
                    accs[tm][j] = mfma_bf16(
                        ops[j][i][q].bitcast(fx.BFloat16),
                        xbf,
                        accs[tm][j],
                    )
    return accs


@traced
def stage_gemv(c, task, ops):
    """GEMV task (g, q) on `out`'s K part q (device scope): fp32 partials of
    its 32 rows -> FPART `[token][row][part]`; the head tasks add the parts."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    qr = qkv_rows(c["tp"])
    g, q = _task(task)
    if const_expr(c.get("y_pick", False)):
        # coalesced copy of `out` K-part (2048 bf16, 32 tokens: 128.5 KiB)
        # into idle `xq_lds`: 2x fewer barriers, 4x batched MALL loads, 0 VM_CNT stall!
        xrow = PART_K + gemv.LDS_PAD
        xl = c["xq_lds"]
        t_chunk = 32
        per, n = gemv.chunks(PART_K)
        lg = lane // ROWS
        for t0 in range_constexpr(0, s, t_chunk):
            c_cnt = min(t_chunk, s - t0)
            gemv.rows_to_lds(
                tid,
                c["args"]["out"],
                PART_K,
                c_cnt,
                xl,
                xrow,
                cm=CM_DEV,
                ldk=H,
                k0=q * PART_K,
                t0=t0,
                nbytes=s * H * 2,
            )
            for sub_t in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
                tl = sub_t * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
                acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
                acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
                for i in range_constexpr(per):
                    kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + lg * 8
                    for qq in range_constexpr(4):
                        xb = fx.Vector(
                            fx.ptr_load(
                                xl + (tl * xrow + kk + 32 * qq) // 2,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        xbf = xb.bitcast(fx.BFloat16)
                        acc0 = mfma_bf16(ops[0][i][qq].bitcast(fx.BFloat16), xbf, acc0)
                        acc1 = mfma_bf16(ops[1][i][qq].bitcast(fx.BFloat16), xbf, acc1)
                for j, acc in ((0, acc0), (1, acc1)):
                    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
                    lds_barrier()
                    if tid < ROWS * t_cnt:
                        r, ti = tid % ROWS, tid // ROWS
                        t = t0 + sub_t * L.TILE_M + ti
                        row = (g + j) * ROWS + r
                        c["put"](
                            c["fpart"], (t * qr + row) * PARTS + q, row_sum(red, r, ti)
                        )
                    lds_barrier()
        return
    accs = _mfmas(lane, wave, c["args"]["out"], q * PART_K, s, ops)
    red_stride = WAVES * 64 * 4
    if const_expr(s <= L.TILE_M):
        fx.ptr_store(accs[0][0], red + (wave * 64 + lane) * 4)
        fx.ptr_store(accs[0][1], red + (red_stride + (wave * 64 + lane) * 4))
        gpu.barrier()
        half_thr = ROWS * s
        if tid < 2 * half_thr:
            j = tid // half_thr
            rem = tid % half_thr
            r, ti = rem % ROWS, rem // ROWS
            row = (g + j) * ROWS + r
            val = row_sum(red + j * red_stride, r, ti)
            c["put"](c["fpart"], (ti * qr + row) * PARTS + q, val)
        gpu.barrier()
        return
    for tm in range_constexpr(len(accs)):
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        for j in range_constexpr(TASK_GROUPS):
            fx.ptr_store(accs[tm][j], red + (wave * 64 + lane) * 4)
            gpu.barrier()
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                row = (g + j) * ROWS + r
                c["put"](c["fpart"], (t * qr + row) * PARTS + q, row_sum(red, r, ti))
            gpu.barrier()


@traced
def stage_gemv_pair(c, task0, task1, ops0):
    """Fused 2-task front wqkv GEMV for tasks `(task0, task1)` sharing the SAME
    K-quarter `q = task0 % 4 == task1 % 4` (80 CTAs x 2 tasks = 160 tasks at TP8):
    copies each 32-token chunk of `out` into `xq_lds` ONCE for BOTH tasks, and
    issues `ops1` during `t0 == 0`'s `ops0` LDS MFMAs so `g0` starts with ZERO stall!"""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    qr = qkv_rows(c["tp"])
    g0, q = _task(task0)
    g1, _ = _task(task1)
    xrow = PART_K + gemv.LDS_PAD
    per, n = gemv.chunks(PART_K)
    lg = lane // ROWS
    xl = c["xq_lds"]
    t_chunk = 32
    for t0 in range_constexpr(0, s, t_chunk):
        sched_barrier()
        c_cnt = min(t_chunk, s - t0)
        gemv.rows_to_lds(
            tid,
            c["args"]["out"],
            PART_K,
            c_cnt,
            xl,
            xrow,
            cm=CM_DEV,
            ldk=H,
            k0=q * PART_K,
            t0=t0,
            nbytes=s * H * 2,
            batch=4,
            lds_only=True,
        )
        if const_expr(t0 == 0):
            ops1 = loads(c, task1)
        for g_t, ops in ((g0, ops0), (g1, ops1)):
            for sub_t in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
                tl = sub_t * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
                acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
                acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
                for i in range_constexpr(per):
                    kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + lg * 8
                    for qq in range_constexpr(4):
                        xb = fx.Vector(
                            fx.ptr_load(
                                xl + (tl * xrow + kk + 32 * qq) // 2,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        xbf = xb.bitcast(fx.BFloat16)
                        acc0 = mfma_bf16(ops[0][i][qq].bitcast(fx.BFloat16), xbf, acc0)
                        acc1 = mfma_bf16(ops[1][i][qq].bitcast(fx.BFloat16), xbf, acc1)
                for j, acc in ((0, acc0), (1, acc1)):
                    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
                    lds_barrier()
                    if tid < ROWS * t_cnt:
                        r, ti = tid % ROWS, tid // ROWS
                        t = t0 + sub_t * L.TILE_M + ti
                        row = (g_t + j) * ROWS + r
                        c["put"](
                            c["fpart"],
                            (t * qr + row) * PARTS + q,
                            row_sum(red, r, ti),
                        )
                    lds_barrier()


def gemv_start(blocks: int = BLOCKS, no_rearm: bool = False) -> int:
    """First CTA executing front wqkv GEMV tasks (64 at 256 CUs; 48 at 128 CUs
    when `no_rearm=True` so 80 CTAs execute 160 tasks = exactly 2 tasks/CTA!)."""
    if blocks != BLOCKS and no_rearm:
        return 48
    return F0


def gemv_ctas(blocks: int = BLOCKS, no_rearm: bool = False) -> int:
    """CTAs executing the front wqkv GEMV tasks (160 at 256 CUs, 80 at 128 CUs
    when `no_rearm=True`, else 64)."""
    if blocks == BLOCKS:
        return GEMV_CTAS
    return blocks - gemv_start(blocks, no_rearm)


def head_start(blocks: int = BLOCKS) -> int:
    """First CTA of the head tasks (224 at 256 CUs, 0 at 128 CUs)."""
    return N0 if blocks == BLOCKS else 0


def head_groups(
    s: int, tp: int = L.TP, blocks: int = BLOCKS, no_rearm: bool = False
) -> int:
    """Token groups the head tasks split a step into: one a token pass (WAVES
    tokens), as many as fit in the head CTA range."""
    if blocks == BLOCKS:
        avail = blocks - REARM_CTAS - N0
    elif no_rearm:
        avail = gemv_start(blocks, True)
    else:
        avail = L.NRED - REARM_CTAS
    return max(1, min(-(-s // WAVES), avail // heads(tp)))


def rearm_bounds(
    tp: int, hg: int, blocks: int = BLOCKS, no_rearm: bool = False
) -> tuple[int, int]:
    """[start, end) CTA range that re-arms INTER / INTERS (`stage_inter_rearm`)."""
    if no_rearm:
        return 0, 0
    if blocks == BLOCKS:
        return N0 + heads(tp) * hg, blocks
    return heads(tp) * hg, L.NRED


@traced
def stage_head(c, h, g, ng):
    """Head task h (q heads, then k heads, then v heads) over token group g of
    ng: tokens WAVES (g + ng p) + wave."""
    s, wave, tp = c["S"], c["wave"], c["tp"]
    # the folded launch is short of registers, the 256-CU one is not
    lane = c["lane"] if c["blocks"] == BLOCKS else fresh(c["lane"])
    a = c["args"]
    qh, kvh, qr = L.qh(tp), L.kvh(tp), qkv_rows(tp)
    is_q = h < qh
    is_k = (h >= qh) & (h < qh + kvh)
    kv_h = is_k.select(h - qh, h - (qh + kvh))
    w = is_q.select(a["q_norm_w"], a["k_norm_w"])
    w0, w1 = (v for v in ld(w, 2 * lane, fx.Float32, 2))
    rope = fx.Int32(a["rope"]) != 0
    np_ = -(-s // (WAVES * ng))
    tts = [wave + WAVES * (g + ng * p) for p in range(np_)]
    # every pass's FPART-independent loads first (they return under the wait)
    pre = []
    for p in range_constexpr(np_):
        tc = fx.min(tts[p], s - 1)
        pos = ld(a["positions"], 2 * tc, fx.Int32)
        cs = ld(a["cos_sin"], pos * D + lane, fx.Float32)
        sn = ld(a["cos_sin"], pos * D + D // 2 + lane, fx.Float32)
        pre.append((cs, sn, ld(a["slot_mapping"], 2 * tc, fx.Int32)))
    scale = ld(is_k.select(a["k_scale"], a["v_scale"]), 0, fx.Float32)
    for p in range_constexpr(np_):
        t = tts[p]
        if t < s:
            # the K parts of elements 2 lane, 2 lane + 1, added in part order
            e0 = (t * qr + h * D + 2 * lane) * PARTS
            got = c["poll"]([(c["fpart"], e0 + 2 * i, 2) for i in range(PARTS)])
            parts = [f32_of(got[i // 2][i % 2]) for i in range(2 * PARTS)]
            x0, x1 = parts[0], parts[PARTS]
            for i in range_constexpr(1, PARTS):
                x0, x1 = x0 + parts[i], x1 + parts[PARTS + i]
            x0, x1 = bf16_round(x0), bf16_round(x1)
            r = hw_rsq(
                wave_sum(x0 * x0 + x1 * x1) * fx.Float32(1.0 / D) + fx.Float32(c["eps"])
            )
            n0, n1 = bf16_round(x0 * r * w0), bf16_round(x1 * r * w1)
            cs, sn, slot = pre[p]
            cs, sn = rope.select(cs, fx.Float32(1.0)), rope.select(sn, fx.Float32(0.0))
            y0, y1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
            # v: the GEMV's bf16 values as they are
            y0, y1 = (is_q | is_k).select(y0, x0), (is_q | is_k).select(y1, x1)
            pair = bf16_pair(y0, y1).bitcast(fx.Int32)
            if is_q:
                st(a["q_out"], ((t * qh + h) * D + 2 * lane) // 2, pair)
            if is_k:
                st(a["k_out"], ((t * kvh + kv_h) * D + 2 * lane) // 2, pair)
            if ~(is_q | is_k):
                st(a["v_out"], ((t * kvh + kv_h) * D + 2 * lane) // 2, pair)
            if ~is_q:
                _kv_insert(
                    c,
                    a,
                    is_k,
                    kv_h,
                    lane,
                    pair,
                    bf16_round(y0),
                    bf16_round(y1),
                    slot,
                    scale,
                )


@traced
def _kv_insert(c, a, is_k, kv_h, lane, pair, y0, y1, slot, scale):
    """K or v of a token into the next layer's paged cache at `slot` (`kv`: 0
    none, 1 bf16, 2 fp8 per-tensor `scale`), as `reshape_and_cache_flash`:
    `[blocks, kvh, block_size, 2 D]`; padding slots are negative."""
    kv = fx.Int32(a["kv"])
    kvh = L.kvh(c["tp"])
    bs = c["kv_bs"]
    if const_expr(kvh == 1):
        slot_idx = slot
    else:
        blk = slot // bs
        off = slot % bs
        slot_idx = (blk * kvh + kv_h) * bs + off
    # the slot's row base in 64 bits: a cache view can pass 4 GiB, past a
    # buffer store's 32-bit offset; the offset within the row stays 32-bit
    row = fx.Int64(slot_idx) * fx.Int64(2 * D)
    e = is_k.select(fx.Int32(0), fx.Int32(D)) + 2 * (
        lane if c["blocks"] == BLOCKS else fresh(lane)
    )
    if (kv == 1) & (slot >= 0):
        st(fx.Int64(a["kv_cache"]) + row * 2, e // 2, pair)
    inv = fx.Float32(1.0) / scale
    code = fp8x2(y0 * inv, y1 * inv, fx.Int32(127))
    word = code | (xshfl(code, 1) << 16)
    if (kv == 2) & (slot >= 0) & (lane % 2 == 0):
        st(fx.Int64(a["kv_cache"]) + row, e // 4, word)
