# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This rank's routed experts (EP: whole experts, the union U of its picked
ones) on the scaled MFMA, MXFP8 activations x MXFP4 weights, with Ergo's
per-expert output RMSNorm, as amd-kernels' single-rank experts compute them:

    ug      (|U| x 128 tasks, every CTA): 32 intermediate columns of a slot's
            expert, K 8192 split over 4 wave pairs, against every token's
            MXFP8 x in LDS; relu2 in fp32, MXFP8 (a 32-column block) -> the
            pick's INTER row and e8m0 word (INTERS; INTER is its own ready tag)
    down    (512 x 16 hidden rows, two a CTA): every slot's w2 rows, K 4096
            split over the 8 waves, against its picks' INTER -> bf16 y in LDS;
            the CTA's partial sum of squares a pick -> SSQE
    enorm   (a CTA a pick): the 256 partials in CTA order -> RSTD
    combine (the CTA's rows): bf16(y rstd scale_e) x the route weight, summed
            in top-k order (fp32) -> bf16 partial -> every rank's AR3

A pick is a route (t, k) to this rank, numbered t TOPK + k."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import (
    BLOCKS,
    THREADS,
    WAVES,
    block_excl_scan,
    row_sum,
)
from vllm.models.ergo.amd.mono.common.ops import wait_vmem
from vllm.models.ergo.amd.mono.common.sync import _spin
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    atomic_add,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    lds_addr,
    lds_barrier,
    lds_signal,
    lds_wait_ge,
    rsrc,
    sched_barrier,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import front as F
from vllm.models.ergo.amd.mono.stages.boundary import e8m0, fp8x2
from vllm.models.ergo.amd.mono.stages.route import kof_load, pick_weight

H, I, TOPK = L.HIDDEN, L.INTER, L.TOPK  # noqa: E741
ROWS, TILE_M = L.ROWS, L.TILE_M
UG_COLS = 32  # intermediate columns an ug task: one MX block
UG_GROUPS = I // UG_COLS  # 128
UG_STEPS = H // L.FP4_STEP // 4  # 16: a wave's K quarter of w1
UG_HALF = UG_STEPS // 2  # 8: half-K chunk for tiled-LDS S > TILE_M (36 VGPRs)
DN_STEPS = I // L.FP4_STEP // WAVES  # 4: a wave's K eighth of w2
DOWN_TASKS = H // ROWS  # 512
XQ_PITCH = H + 16  # bytes of a token's MXFP8 x row in LDS
XQ_HALF_PITCH = (H // 2) + 16  # bytes of a token's half-K MXFP8 x row in LDS
INTERS_WORDS = I // 32  # e8m0 words of a pick's INTER row


def xq_lds_words(s, y_pick: bool = False):
    """LDS words of MXFP8 x: `s` tokens for s <= 16, or compacted LDS buffer
    (132.5 KiB, unioned with `YLds`) holding either 16 tokens full-K OR 32 tokens
    half-K for `y_pick` at S > 16."""
    if s > TILE_M:
        if y_pick:
            w16 = (TILE_M * XQ_PITCH + TILE_M * (H // 32)) // 4
            w32_half = (2 * TILE_M * XQ_HALF_PITCH + 2 * TILE_M * (H // 64)) // 4
            return max(w16, w32_half)
        return 1
    return (s * XQ_PITCH + s * (H // 32)) // 4


def down_per_cta(blocks: int = BLOCKS) -> int:
    """Hidden 16-row groups each CTA owns in down/combine (2 at 256 CUs, 4 at 128)."""
    return DOWN_TASKS // blocks


def y_lds_words(local: int = L.LOCAL, s_pad: int = TILE_M, blocks: int = BLOCKS):
    """LDS i32 words (bf16 pairs of rows 2 rp, 2 rp + 1) of the CTA's y:
    `[slot][row group down_per][ROWS / 2][s_pad]`."""
    return local * down_per_cta(blocks) * (ROWS // 2) * s_pad


def y_pick_lds_words(s: int, blocks: int = BLOCKS):
    """Pick-indexed LDS i32 words for S > TILE_M: `[k][part][t][ROWS / 2]`.
    Exact 1.0 KiB * S at 128 CUs (28 KiB at S=28, 36 KiB at S=36, 56 KiB at
    S=56, 64 KiB at S=64) with zero bank conflicts in `stage_combine`."""
    return TOPK * down_per_cta(blocks) * s * (ROWS // 2)


def mfma_a4b8(a, b, acc, sa, sb):
    """Acc + A B^T over 128 K: A a lane's 16 B of e2m1 (4 i32), B its 32 B of
    e4m3 (8 i32), `sa` / `sb` their e8m0 codes."""
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                fx.Vector(a).ir_value(),
                fx.Vector(b).ir_value(),
                fx.Vector(acc).ir_value(),
                4,
                0,
                0,
                fx.Int32(sa).ir_value(),
                0,
                fx.Int32(sb).ir_value(),
            ],
        )
    )


def _ld4(r, dword, cm=0, mask=None):
    return fx.Vector(
        bo.buffer_load(r, dword, vec_width=4, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _ld1(r, dword, cm=0, mask=None):
    return fx.Int32(
        bo.buffer_load(r, dword, vec_width=1, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _code(word, byte):
    return (word >> (8 * byte)) & 0xFF


# ---------------------------------------------------------------- x in LDS
@traced
def xq_to_lds(c):
    """Every token's MXFP8 x (XQ codes, XQS words; device scope) -> LDS."""
    s, tid, xl = c["S"], c["tid"], c["xq_lds"]
    n4 = s * H // 16
    r_x = rsrc(c["xq"], s * H)
    for i in range_constexpr((n4 + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n4 - 1)
        t, q = e // (H // 16), e % (H // 16)
        v = _ld4(r_x, t * (H // 4) + 4 * q, CM_DEV)
        if tid + THREADS * i < n4:
            fx.ptr_store(v, xl + (t * XQ_PITCH // 4 + 4 * q))
    ns = s * H // 32 // 4
    for i in range_constexpr((ns + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, ns - 1)
        v = _ld1(rsrc(c["xqs"], s * H // 32), e, CM_DEV)
        if tid + THREADS * i < ns:
            fx.ptr_store(v, xl + (s * XQ_PITCH // 4 + e))
    gpu.barrier()


# ---------------------------------------------------------------- ug
def _expert(rt, u, local):
    """Slot u's local expert, clamped into the rank's experts: a prefetch past
    the union (or into an empty one) still reads inside the weights."""
    u = fx.min(fx.max(u, 0), local - 1)
    return uniform(fx.min(fx.max(fx.ptr_load(rt["expert"] + u), 0), local - 1))


def _w_cm(c):
    """Cache modifier for streaming MXFP4 expert weights (`CM_NT` vs `0`)."""
    return CM_NT if c.get("weight_nt", True) else 0


def ug_loads(c, task, live=None):
    """Task `task`'s w1 operands for this wave (row group 2 g + wave % 2, K
    quarter wave / 2) and its scale words (a word two steps); none read
    unless `live`."""
    lane, wave, a, rt, local = c["lane"], c["wave"], c["args"], c["rt"], c["local"]
    u, g = task // UG_GROUPS, task % UG_GROUPS
    e = _expert(rt, u, local)
    nw = L.w1_expert_bytes()
    # bounded: a stray offset reads zeros, never past the weights
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], local * I * (H // 32))
    rg = 2 * g + wave % 2
    st0 = (wave // 2) * UG_STEPS
    wcm = _w_cm(c)
    tiles = [
        _ld4(r_w, L.fp4_tile_dword(rg, H, st0 + i, lane), wcm, live)
        for i in range(UG_STEPS)
    ]
    words = [
        _ld1(r_s, L.scale_dword(e, I, H, rg, st0 + 2 * i, lane), 0, live)
        for i in range(UG_STEPS // 2)
    ]
    return tiles, words


@traced
def ug_task(c, task, ops, half, close):
    """Task (slot u, column group g): the gate rows x every token's x ->
    relu2 -> MXFP8 -> INTER / INTERS of each pick of u's expert. At s <= 16 it
    reduces in `red` half `half`; the CTA's next task uses the other, so only
    its last task (`close`) ends with a barrier before `red` is reused."""
    s, tid, lane, wave, red, rt, sp = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
        c["s_pad"],
    )
    nt = L.ntiles(s)
    if const_expr(nt == 1):
        red = red + half * (WAVES * 64 * 4)
    tiles, words = ops
    u, g = task // UG_GROUPS, task % UG_GROUPS
    gg = lane // 16
    st0 = (wave // 2) * UG_STEPS
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)]
    if const_expr(s <= TILE_M):
        t = fx.min(lane % 16, s - 1)
        xl = c["xq_lds"]
        sbase = s * XQ_PITCH // 4
        for i in range_constexpr(UG_STEPS):
            st = st0 + i
            at = (t * XQ_PITCH + st * 128 + 16 * gg) // 4
            lo = fx.Vector(
                fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi = fx.Vector(
                fx.ptr_load(
                    xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32)
                )
            )
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sb = _code(fx.ptr_load(xl + (sbase + t * (H // 128) + st)), gg)
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            accs[0] = mfma_a4b8(tiles[i], xb, accs[0], sa, sb)
    else:
        r_x = rsrc(c["xq"], s * H)
        r_xs = rsrc(c["xqs"], s * H // 32)
        for i in range_constexpr(UG_STEPS):
            st = st0 + i
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            for tm in range_constexpr(nt):
                t = fx.min(tm * TILE_M + lane % 16, s - 1)
                at = (t * H + st * 128 + 16 * gg) // 4
                lo = _ld4(r_x, at, 0)
                hi = _ld4(r_x, at + 16, 0)
                xb = fx.Vector.from_elements(
                    [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                )
                sb = _code(_ld1(r_xs, t * (H // 128) + st, 0), gg)
                accs[tm] = mfma_a4b8(tiles[i], xb, accs[tm], sa, sb)
    # thread: token tid / 32, column tid % 32 (row group h = column / 16)
    ti = tid // 32
    col = tid % 32
    for tm in range_constexpr(nt):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        if const_expr(nt == 1):
            lds_barrier()
        else:
            gpu.barrier()
        t_cnt = min(TILE_M, s - tm * TILE_M)
        v = fx.Float32(0.0)
        for kq in range_constexpr(4):
            v = v + _red_at(red, 2 * kq + col // 16, col % 16, fx.min(ti, t_cnt - 1))
        v = fx.max(v, fx.Float32(0.0))
        v = v * v
        amax = v
        for off in range_constexpr(5):
            amax = xred(amax, 1 << off, fx.max)
        code = e8m0(amax)
        pair = fp8x2(v, xshfl(v, 1), code)
        # sign bits clear even for a NaN (`inter_ready`)
        word = (pair | (xshfl(pair, 2) << 16)) & 0x7F7F7F7F
        tg = tm * TILE_M + ti
        k = kof_load(rt, fx.min(u, c["local"] - 1) * sp + fx.min(tg, s - 1))
        if (ti < t_cnt) & (k >= 0):
            pick = tg * TOPK + k
            if col % 4 == 0:
                bo.buffer_store(
                    word,
                    rsrc(c["inter"], s * TOPK * I),
                    (pick * I + g * UG_COLS + col) // 4,
                    cache_modifier=CM_DEV,
                )
            if col == 0:
                bo.buffer_store(
                    code,
                    rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4),
                    pick * INTERS_WORDS + g,
                    cache_modifier=CM_DEV,
                )
        # no ready flag: INTER is its own (`inter_ready`)
        if const_expr(nt > 1 or close):
            gpu.barrier()


def _red_at(red, w, r, t):
    """Row r, token t of wave w's MFMA tile in `red`."""
    return fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))


@traced
def xq_tile_to_lds(c, tm, t_cnt):
    """Tile `tm`'s `t_cnt` (<= 16) tokens of MXFP8 x (XQ, XQS; device scope) -> LDS."""
    s, tid, xl = c["S"], c["tid"], c["xq_lds"]
    t0 = tm * TILE_M
    n4 = t_cnt * (H // 16)
    r_x = rsrc(c["xq"], s * H)
    for i in range_constexpr((n4 + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n4 - 1)
        ti, q = e // (H // 16), e % (H // 16)
        v = _ld4(r_x, (t0 + ti) * (H // 4) + 4 * q, CM_DEV)
        if tid + THREADS * i < n4:
            fx.ptr_store(v, xl + (ti * XQ_PITCH // 4 + 4 * q))
    ns = t_cnt * (H // 32 // 4)
    r_xs = rsrc(c["xqs"], s * H // 32)
    for i in range_constexpr((ns + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, ns - 1)
        v = _ld1(r_xs, t0 * (H // 128) + e, CM_DEV)
        if tid + THREADS * i < ns:
            fx.ptr_store(v, xl + (t_cnt * XQ_PITCH // 4 + e))
    gpu.barrier()


def _ut_expert_slot(rt, ut, max_ut):
    ut = fx.min(fx.max(ut, 0), max_ut - 1)
    return uniform(fx.ptr_load(rt["ut_u"] + ut))


def ug_loads_half_compact(c, task, half_k, live=None):
    """8-step K half (`half_k` in 0..1) of compacted tile task `task = ut*128 + g`."""
    lane, wave, a, rt, local = c["lane"], c["wave"], c["args"], c["rt"], c["local"]
    ut, g = task // UG_GROUPS, task % UG_GROUPS
    u = _ut_expert_slot(rt, ut, c["max_ut"])
    e = _expert(rt, u, local)
    nw = L.w1_expert_bytes()
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], local * I * (H // 32))
    rg = 2 * g + wave % 2
    st0 = (wave // 2) * UG_STEPS + half_k * UG_HALF
    wcm = _w_cm(c)
    tiles = [
        _ld4(r_w, L.fp4_tile_dword(rg, H, st0 + i, lane), wcm, live)
        for i in range(UG_HALF)
    ]
    words = [
        _ld1(r_s, L.scale_dword(e, I, H, rg, st0 + 2 * i, lane), 0, live)
        for i in range(UG_HALF // 2)
    ]
    return tiles, words


UG_G_CHUNK = 8  # consecutive g-groups sharing one compacted XqLds load


def ug_g_chunk(s: int) -> int:
    """4 g-groups per work item at S > 56 (32-token hot tiles, 0 VGPR spills,
    low ug_sync tail skew); 8 at S <= 56 (0 hot experts, minimal xq MALL traffic)."""
    return 4 if s > 56 else 8


@traced
def xq_compact_to_lds(c, base_p, m_rem):
    """Copy `m_rem` (<= 16) compacted tokens' MXFP8 x (`XQ`, `XQS`, device scope)
    into `xq_lds`: 4-row batched coalesced loads (512 threads x 16 B = 8192 B/row)
    + `lds_barrier()` (no VMEM drain!)."""
    s, tid, xl, rt = c["S"], c["tid"], c["xq_lds"], c["rt"]
    r_x = rsrc(c["xq"], s * H)
    r_xs = rsrc(c["xqs"], s * H // 32)
    sbase = TILE_M * XQ_PITCH // 4
    ti = fx.Int32(0)
    while ti < m_rem:
        has1 = (ti + 1) < m_rem
        has2 = (ti + 2) < m_rem
        has3 = (ti + 3) < m_rem
        t0 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + ti))) // TOPK
        t1 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti + 1, m_rem - 1)))) // TOPK
        t2 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti + 2, m_rem - 1)))) // TOPK
        t3 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti + 3, m_rem - 1)))) // TOPK
        v0 = _ld4(r_x, t0 * (H // 4) + 4 * tid, CM_DEV)
        v1 = _ld4(r_x, t1 * (H // 4) + 4 * tid, CM_DEV, has1)
        v2 = _ld4(r_x, t2 * (H // 4) + 4 * tid, CM_DEV, has2)
        v3 = _ld4(r_x, t3 * (H // 4) + 4 * tid, CM_DEV, has3)
        fx.ptr_store(v0, xl + (ti * XQ_PITCH // 4 + 4 * tid))
        if has1:
            fx.ptr_store(v1, xl + ((ti + 1) * XQ_PITCH // 4 + 4 * tid))
        if has2:
            fx.ptr_store(v2, xl + ((ti + 2) * XQ_PITCH // 4 + 4 * tid))
        if has3:
            fx.ptr_store(v3, xl + ((ti + 3) * XQ_PITCH // 4 + 4 * tid))
        if tid < H // 128:
            sv0 = _ld1(r_xs, t0 * (H // 128) + tid, CM_DEV)
            sv1 = _ld1(r_xs, t1 * (H // 128) + tid, CM_DEV, has1)
            sv2 = _ld1(r_xs, t2 * (H // 128) + tid, CM_DEV, has2)
            sv3 = _ld1(r_xs, t3 * (H // 128) + tid, CM_DEV, has3)
            fx.ptr_store(sv0, xl + (sbase + ti * (H // 128) + tid))
            if has1:
                fx.ptr_store(sv1, xl + (sbase + (ti + 1) * (H // 128) + tid))
            if has2:
                fx.ptr_store(sv2, xl + (sbase + (ti + 2) * (H // 128) + tid))
            if has3:
                fx.ptr_store(sv3, xl + (sbase + (ti + 3) * (H // 128) + tid))
        ti = ti + 4
    lds_barrier()


@traced
def _ug_reduce_store(c, acc, g, base_t, cnt_t):
    """Reduce one 16-token MFMA accumulator `acc` via `red`, apply ReLU^2 +
    MXFP8 quant, and store to `inter` / `inters` for `[base_t .. base_t + cnt_t)`."""
    s, tid, lane, wave, red, rt = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
    )
    ti = tid // 32
    col = tid % 32
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    lds_barrier()
    v = fx.Float32(0.0)
    for kq in range_constexpr(4):
        v = v + _red_at(red, 2 * kq + col // 16, col % 16, fx.min(ti, cnt_t - 1))
    v = fx.max(v, fx.Float32(0.0))
    v = v * v
    amax = v
    for off in range_constexpr(5):
        amax = xred(amax, 1 << off, fx.max)
    code = e8m0(amax)
    pair = fp8x2(v, xshfl(v, 1), code)
    word = (pair | (xshfl(pair, 2) << 16)) & 0x7F7F7F7F
    if ti < cnt_t:
        pick = fx.ptr_load(rt["u_pick"] + (base_t + ti))
        if col % 4 == 0:
            bo.buffer_store(
                word,
                rsrc(c["inter"], s * TOPK * I),
                (pick * I + g * UG_COLS + col) // 4,
                cache_modifier=CM_DEV,
            )
        if col == 0:
            bo.buffer_store(
                code,
                rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4),
                pick * INTERS_WORDS + g,
                cache_modifier=CM_DEV,
            )
    lds_barrier()


@traced
def ug_task_compact_lds(c, ut, g, base_p, m_rem, ops0, nxt_task=None):
    """One compacted 16-token ug task reading MXFP8 x from on-chip `xq_lds`
    (`LGKM_CNT`): `ops1` (K-half 1) and `nxt_ops` (next g's K-half 0) overlap
    100% with LDS-fed MFMAs with ZERO `VM_CNT` stall!"""
    lane, wave = c["lane"], c["wave"]
    task = ut * UG_GROUPS + g
    gg = lane // 16
    st0 = (wave // 2) * UG_STEPS
    ti_l = fx.min(lane % 16, m_rem - 1)
    xl = c["xq_lds"]
    sbase = TILE_M * XQ_PITCH // 4
    acc = fx.Vector.filled(4, 0.0, fx.Float32)

    # Prefetch K-half 1 before running K-half 0's LDS-fed MFMAs (zero VM_CNT stall!)
    ops1 = ug_loads_half_compact(c, task, 1)
    tiles0, words0 = ops0
    for i in range_constexpr(UG_HALF):
        st = st0 + i
        at = (ti_l * XQ_PITCH + st * 128 + 16 * gg) // 4
        lo = fx.Vector(
            fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        hi = fx.Vector(
            fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32))
        )
        xb = fx.Vector.from_elements(
            [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
        )
        sb = _code(fx.ptr_load(xl + (sbase + ti_l * (H // 128) + st)), gg)
        sa = _code(words0[i // 2], L.scale_byte(wave % 2, i % 2))
        acc = mfma_a4b8(tiles0[i], xb, acc, sa, sb)

    # Prefetch next g-group's K-half 0 before running K-half 1's LDS-fed MFMAs!
    if const_expr(nxt_task is not None):
        nxt_ops = ug_loads_half_compact(c, nxt_task, 0)
    else:
        nxt_ops = ops0
    tiles1, words1 = ops1
    for i in range_constexpr(UG_HALF):
        st = st0 + UG_HALF + i
        at = (ti_l * XQ_PITCH + st * 128 + 16 * gg) // 4
        lo = fx.Vector(
            fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
        )
        hi = fx.Vector(
            fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32))
        )
        xb = fx.Vector.from_elements(
            [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
        )
        sb = _code(fx.ptr_load(xl + (sbase + ti_l * (H // 128) + st)), gg)
        sa = _code(words1[i // 2], L.scale_byte(wave % 2, i % 2))
        acc = mfma_a4b8(tiles1[i], xb, acc, sa, sb)

    _ug_reduce_store(c, acc, g, base_p, m_rem)
    return nxt_ops


@traced
def xq_compact_half_to_lds(c, base_p, m_rem, half_k):
    """Copy `m_rem` (17..32) compacted tokens' K-half `half_k` (0 or 1; 4096 B
    of MXFP8 codes + 128 B of scales per token) coalesced into `xq_lds`
    (132.5 KiB total, 4 tokens/iter batched MALL loads, `lds_barrier()`)."""
    s, tid, xl, rt = c["S"], c["tid"], c["xq_lds"], c["rt"]
    r_x = rsrc(c["xq"], s * H)
    r_xs = rsrc(c["xqs"], s * H // 32)
    sbase_half = (2 * TILE_M) * (XQ_HALF_PITCH // 4)
    tok_in_pair = tid // 256  # 0 for waves 0..3, 1 for waves 4..7 (wave-uniform!)
    vec_in_tok = tid % 256
    wp = vec_in_tok // 64
    q_in_wp = vec_in_tok % 64
    half_off_dw = (wp * 2048 + half_k * 1024) // 4 + 4 * q_in_wp
    s_tok = tid // 32
    s_v = tid % 32
    s_wp = s_v // 8
    s_j = s_v % 8
    s_off_dw = s_wp * 16 + half_k * 8 + s_j
    ti = fx.Int32(0)
    while ti < m_rem:
        ti0 = ti + tok_in_pair
        has0 = ti0 < m_rem
        ti1 = ti + 2 + tok_in_pair
        has1 = ti1 < m_rem
        pick0 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti0, m_rem - 1))))
        t0 = pick0 // TOPK
        pick1 = uniform(fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti1, m_rem - 1))))
        t1 = pick1 // TOPK
        v0 = _ld4(r_x, t0 * (H // 4) + half_off_dw, CM_DEV, has0)
        v1 = _ld4(r_x, t1 * (H // 4) + half_off_dw, CM_DEV, has1)
        if has0:
            fx.ptr_store(v0, xl + (ti0 * (XQ_HALF_PITCH // 4) + 4 * vec_in_tok))
        if has1:
            fx.ptr_store(v1, xl + (ti1 * (XQ_HALF_PITCH // 4) + 4 * vec_in_tok))
        if tid < 64:
            sti0 = ti + s_tok
            shas0 = sti0 < m_rem
            sti1 = ti + 2 + s_tok
            shas1 = sti1 < m_rem
            st0 = fx.ptr_load(rt["u_pick"] + (base_p + fx.min(sti0, m_rem - 1))) // TOPK
            st1 = fx.ptr_load(rt["u_pick"] + (base_p + fx.min(sti1, m_rem - 1))) // TOPK
            sv0 = _ld1(r_xs, st0 * (H // 128) + s_off_dw, CM_DEV, shas0)
            sv1 = _ld1(r_xs, st1 * (H // 128) + s_off_dw, CM_DEV, shas1)
            if shas0:
                fx.ptr_store(sv0, xl + (sbase_half + sti0 * 32 + s_v))
            if shas1:
                fx.ptr_store(sv1, xl + (sbase_half + sti1 * 32 + s_v))
        ti = ti + 4
    lds_barrier()


@traced
def ug_chunk_32_lds(c, ut, g0, base_p, m_rem, g_chunk):
    """Exact 1.0x-`w1` 2-pass K-half dual-tile `ug` for hot experts (`17 <= m_rem <= 32`):
    loads each K-half of all `m_rem` tokens ONCE into `xq_lds` for all `g_chunk`
    g-groups, hoists `(e, r_w, r_s)` ONCE per expert, and shares every loaded `w1`
    register across BOTH 16-token tiles with `sched_barrier()` to bound live VGPRs
    (`0` VGPR spills!)."""
    lane, wave, xl, a, rt, local = (
        c["lane"],
        c["wave"],
        c["xq_lds"],
        c["args"],
        c["rt"],
        c["local"],
    )
    wp = wave // 2
    gg = lane // 16
    ti0 = lane % 16
    ti1 = fx.min(fx.Int32(TILE_M) + (lane % 16), m_rem - 1)
    sbase_half = (2 * TILE_M) * (XQ_HALF_PITCH // 4)
    u = _ut_expert_slot(rt, ut, c["max_ut"])
    e = _expert(rt, u, local)
    nw = L.w1_expert_bytes()
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], local * I * (H // 32))
    wcm = _w_cm(c)

    def _load_w(g_cur, half_k):
        rg = 2 * g_cur + wave % 2
        st0 = wp * UG_STEPS + half_k * UG_HALF
        ts = [
            _ld4(r_w, L.fp4_tile_dword(rg, H, st0 + j, lane), wcm)
            for j in range(UG_HALF)
        ]
        ws = [
            _ld1(r_s, L.scale_dword(e, I, H, rg, st0 + 2 * j, lane), 0)
            for j in range(UG_HALF // 2)
        ]
        return ts, ws

    acc0 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(g_chunk)]
    acc1 = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(g_chunk)]

    # --- Pass 0: K-half 0 ---
    xq_compact_half_to_lds(c, base_p, m_rem, 0)
    ops = _load_w(g0, 0)
    for sub in range_constexpr(g_chunk):
        if const_expr(sub + 1 < g_chunk):
            nxt_ops = _load_w(g0 + sub + 1, 0)
        sched_barrier()
        tiles, words = ops
        a0, a1 = acc0[sub], acc1[sub]
        for i in range_constexpr(UG_HALF):
            if const_expr(i == 4):
                sched_barrier()
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            at0 = ti0 * (XQ_HALF_PITCH // 4) + wp * 256 + i * 32 + 4 * gg
            lo0 = fx.Vector(
                fx.ptr_load(xl + at0, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi0 = fx.Vector(
                fx.ptr_load(xl + (at0 + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb0 = fx.Vector.from_elements(
                [lo0[d] for d in range(4)] + [hi0[d] for d in range(4)], fx.Int32
            )
            sb0 = _code(fx.ptr_load(xl + (sbase_half + ti0 * 32 + wp * 8 + i)), gg)
            a0 = mfma_a4b8(tiles[i], xb0, a0, sa, sb0)

            at1 = ti1 * (XQ_HALF_PITCH // 4) + wp * 256 + i * 32 + 4 * gg
            lo1 = fx.Vector(
                fx.ptr_load(xl + at1, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi1 = fx.Vector(
                fx.ptr_load(xl + (at1 + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb1 = fx.Vector.from_elements(
                [lo1[d] for d in range(4)] + [hi1[d] for d in range(4)], fx.Int32
            )
            sb1 = _code(fx.ptr_load(xl + (sbase_half + ti1 * 32 + wp * 8 + i)), gg)
            a1 = mfma_a4b8(tiles[i], xb1, a1, sa, sb1)
        acc0[sub], acc1[sub] = a0, a1
        if const_expr(sub + 1 < g_chunk):
            ops = nxt_ops
    lds_barrier()

    # --- Pass 1: K-half 1 + reduce/store both 16-token tiles ---
    xq_compact_half_to_lds(c, base_p, m_rem, 1)
    ops = _load_w(g0, 1)
    for sub in range_constexpr(g_chunk):
        if const_expr(sub + 1 < g_chunk):
            nxt_ops = _load_w(g0 + sub + 1, 1)
        sched_barrier()
        tiles, words = ops
        a0, a1 = acc0[sub], acc1[sub]
        for i in range_constexpr(UG_HALF):
            if const_expr(i == 4):
                sched_barrier()
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            at0 = ti0 * (XQ_HALF_PITCH // 4) + wp * 256 + i * 32 + 4 * gg
            lo0 = fx.Vector(
                fx.ptr_load(xl + at0, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi0 = fx.Vector(
                fx.ptr_load(xl + (at0 + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb0 = fx.Vector.from_elements(
                [lo0[d] for d in range(4)] + [hi0[d] for d in range(4)], fx.Int32
            )
            sb0 = _code(fx.ptr_load(xl + (sbase_half + ti0 * 32 + wp * 8 + i)), gg)
            a0 = mfma_a4b8(tiles[i], xb0, a0, sa, sb0)

            at1 = ti1 * (XQ_HALF_PITCH // 4) + wp * 256 + i * 32 + 4 * gg
            lo1 = fx.Vector(
                fx.ptr_load(xl + at1, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi1 = fx.Vector(
                fx.ptr_load(xl + (at1 + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb1 = fx.Vector.from_elements(
                [lo1[d] for d in range(4)] + [hi1[d] for d in range(4)], fx.Int32
            )
            sb1 = _code(fx.ptr_load(xl + (sbase_half + ti1 * 32 + wp * 8 + i)), gg)
            a1 = mfma_a4b8(tiles[i], xb1, a1, sa, sb1)
        _ug_reduce_store(c, a0, g0 + sub, base_p, fx.Int32(TILE_M))
        _ug_reduce_store(
            c, a1, g0 + sub, base_p + fx.Int32(TILE_M), m_rem - fx.Int32(TILE_M)
        )
        if const_expr(sub + 1 < g_chunk):
            ops = nxt_ops


@traced
def _ug_sync_and_w0_mb(c, n_items, use_ut=False):
    """Original zero-contention `ug_done` mailbox barrier for S <= 16."""
    wait_vmem()
    gpu.barrier()
    if c["tid"] == 0:
        c["put"](c["ug_done"], c["bid"], 1)
    if const_expr(use_ut):
        w0 = down_wloads_ut(c, fx.Int32(0), n_items > 0, pair=0)
    else:
        w0 = down_wloads(c, fx.Int32(0), n_items > 0, pair=0)
    if c["tid"] < c["blocks"]:
        c["poll"]([(c["ug_done"], c["tid"], 1)])
    gpu.barrier()
    return w0


@traced
def _ug_sync_and_w0(c, nu, my_done, total_items, use_ut=False, n_ut=None):
    """Drain INTER/INTERS stores from items executed by this CTA, atomically
    credit `ug_done_ctr` (`ug_ctr + 4`), prefetch expert 0's `w2`, and wait
    ONLY until all `total_items` ug items complete — decoupling slow `AR2`
    CTAs from blocking `down` on the other 112 compute CTAs!"""
    done_addr = c["ug_ctr"] + fx.Int64(4)
    if my_done > 0:
        wait_vmem()
        gpu.barrier()
        if c["tid"] == 0:
            atomic_add(done_addr, my_done)
    if const_expr(use_ut):
        w0 = down_wloads_ut(c, fx.Int32(0), n_ut > 0, pair=0)
    else:
        w0 = down_wloads(c, fx.Int32(0), nu > 0, pair=0)
    if total_items > 0:
        if c["tid"] == 0:
            _spin(
                lambda: fx.Int32(
                    bo.buffer_load(
                        rsrc(done_addr),
                        0,
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                ),
                lambda v: v < total_items,
            )
        gpu.barrier()
    return w0


@traced
def ug_chunk_16_lds(c, ut, g0, base_p, m_rem, g_chunk):
    """Compacted 16-token full-K pure-LDS `ug` chunk (`1 <= m_rem <= 16`) with
    `(e, r_w, r_s)` hoisted ONCE per expert across all `g_chunk` g-groups."""
    lane, wave, xl, a, rt, local = (
        c["lane"],
        c["wave"],
        c["xq_lds"],
        c["args"],
        c["rt"],
        c["local"],
    )
    xq_compact_to_lds(c, base_p, fx.min(m_rem, fx.Int32(TILE_M)))
    u = _ut_expert_slot(rt, ut, c["max_ut"])
    e = _expert(rt, u, local)
    nw = L.w1_expert_bytes()
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], local * I * (H // 32))
    wcm = _w_cm(c)
    wp = wave // 2
    gg = lane // 16
    st0 = wp * UG_STEPS
    ti_l = fx.min(lane % 16, m_rem - 1)
    sbase = TILE_M * XQ_PITCH // 4

    def _lw(g_cur, half_k):
        rg = 2 * g_cur + wave % 2
        sth = st0 + half_k * UG_HALF
        ts = [
            _ld4(r_w, L.fp4_tile_dword(rg, H, sth + j, lane), wcm)
            for j in range(UG_HALF)
        ]
        ws = [
            _ld1(r_s, L.scale_dword(e, I, H, rg, sth + 2 * j, lane), 0)
            for j in range(UG_HALF // 2)
        ]
        return ts, ws

    ops0 = _lw(g0, 0)
    for sub in range_constexpr(g_chunk):
        g_cur = g0 + sub
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        ops1 = _lw(g_cur, 1)
        tiles0, words0 = ops0
        for i in range_constexpr(UG_HALF):
            st = st0 + i
            at = (ti_l * XQ_PITCH + st * 128 + 16 * gg) // 4
            lo = fx.Vector(
                fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi = fx.Vector(
                fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sb = _code(fx.ptr_load(xl + (sbase + ti_l * (H // 128) + st)), gg)
            sa = _code(words0[i // 2], L.scale_byte(wave % 2, i % 2))
            acc = mfma_a4b8(tiles0[i], xb, acc, sa, sb)
        if const_expr(sub + 1 < g_chunk):
            nxt_ops = _lw(g_cur + 1, 0)
        tiles1, words1 = ops1
        for i in range_constexpr(UG_HALF):
            st = st0 + UG_HALF + i
            at = (ti_l * XQ_PITCH + st * 128 + 16 * gg) // 4
            lo = fx.Vector(
                fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi = fx.Vector(
                fx.ptr_load(xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32))
            )
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sb = _code(fx.ptr_load(xl + (sbase + ti_l * (H // 128) + st)), gg)
            sa = _code(words1[i // 2], L.scale_byte(wave % 2, i % 2))
            acc = mfma_a4b8(tiles1[i], xb, acc, sa, sb)
        _ug_reduce_store(c, acc, g_cur, base_p, m_rem)
        if const_expr(sub + 1 < g_chunk):
            ops0 = nxt_ops


@traced
def run_ug(c, nu, n_ut=None, n_hot=None):
    """The union's ug tasks over every CTA; in `y_pick` mode (S > 16) runs
    compacted 16-token (S <= 56) or 32-token (S > 56) expert tiles with
    coalesced `xq` LDS staging + dynamic work stealing + decoupled `ug_done_ctr`."""
    s, tid, rt, blocks = c["S"], c["tid"], c["rt"], c["blocks"]
    y_pick = c.get("y_pick", False)
    ug_synced = c.get("ug_synced", False)
    use_ug32 = s > 56
    if const_expr(y_pick):
        g_chunk = ug_g_chunk(s)
        chunks_per_ut = UG_GROUPS // g_chunk
        total_items = n_ut * chunks_per_ut
        if const_expr(ug_synced):
            ctr_addr = c["ug_ctr"]
            if tid == 0:
                fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"])
            gpu.barrier()
            item = uniform(fx.ptr_load(c["rs"]))
            rs_par = fx.Int32(0)
            my_done = fx.Int32(0)
            while item < total_items:
                ut = item // chunks_per_ut
                g0 = (item % chunks_per_ut) * g_chunk
                base_p = uniform(fx.ptr_load(rt["ut_base"] + ut))
                m_rem = uniform(fx.ptr_load(rt["ut_cnt"] + ut))
                # Issue next item's atomic claim BEFORE xq copy & g-chunk (0 stall!)
                if tid == 0:
                    fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"] + (1 - rs_par))
                if const_expr(use_ug32):
                    if m_rem > TILE_M:
                        ug_chunk_32_lds(c, ut, g0, base_p, m_rem, g_chunk)
                    else:
                        ug_chunk_16_lds(c, ut, g0, base_p, m_rem, g_chunk)
                else:
                    ug_chunk_16_lds(c, ut, g0, base_p, m_rem, g_chunk)
                my_done = my_done + 1
                rs_par = 1 - rs_par
                item = uniform(fx.ptr_load(c["rs"] + rs_par))
            if const_expr(c.get("prof_en", False)):
                if tid == 0:
                    from vllm.models.ergo.amd.mono.common.ops import clock as _clk
                    _t = _clk()
                    _off30 = (c["bid"] * c["prof_slots"] + 30) * 2
                    bo.buffer_store(fx.Int32(_t), rsrc(c["prof"]), _off30, cache_modifier=CM_DEV)
                    bo.buffer_store(fx.Int32(_t >> 32), rsrc(c["prof"]), _off30 + 1, cache_modifier=CM_DEV)
                    _off28 = (c["bid"] * c["prof_slots"] + 28) * 2
                    bo.buffer_store(fx.Int32(my_done), rsrc(c["prof"]), _off28, cache_modifier=CM_DEV)
                    bo.buffer_store(fx.Int32(0), rsrc(c["prof"]), _off28 + 1, cache_modifier=CM_DEV)
            return _ug_sync_and_w0(
                c, nu, my_done, total_items, use_ut=False, n_ut=n_ut
            )
        item = c["bid"]
        while item < total_items:
            ut = item // chunks_per_ut
            g0 = (item % chunks_per_ut) * g_chunk
            base_p = uniform(fx.ptr_load(rt["ut_base"] + ut))
            m_rem = uniform(fx.ptr_load(rt["ut_cnt"] + ut))
            if const_expr(use_ug32):
                if m_rem > TILE_M:
                    ug_chunk_32_lds(c, ut, g0, base_p, m_rem, g_chunk)
                else:
                    ug_chunk_16_lds(c, ut, g0, base_p, m_rem, g_chunk)
            else:
                ug_chunk_16_lds(c, ut, g0, base_p, m_rem, g_chunk)
            item = item + blocks
        w0 = down_wloads(c, fx.Int32(0), nu > 0, pair=0)
        gpu.barrier()
        return w0
    total = nu * UG_GROUPS
    last = total - 1
    if const_expr(ug_synced):
        ctr_addr = c["ug_ctr"]
        if tid == 0:
            t0_c = atomic_add(ctr_addr, 2)
            fx.ptr_store(t0_c, c["rs"])
            fx.ptr_store(t0_c + 1, c["rs"] + 1)
        gpu.barrier()
        task_s = uniform(fx.ptr_load(c["rs"]))
        nxt_s = uniform(fx.ptr_load(c["rs"] + 1))
        my_done = fx.Int32(0)
        if task_s < total:
            ops_s = ug_loads(c, task_s)
            if const_expr(s <= TILE_M):
                xq_to_lds(c)
            half_s = fx.Int32(0)
            while task_s < total:
                has_nxt = nxt_s < total
                # Issue atomic BEFORE nxt_ops so wave 0 never waits for nxt_ops!
                if (tid == 0) & has_nxt:
                    fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"] + (2 + half_s))
                nxt_ops = ug_loads(c, fx.min(nxt_s, last), has_nxt)
                ug_task(c, task_s, ops_s, half_s, close=False)
                my_done = my_done + 1
                claimed = uniform(fx.ptr_load(c["rs"] + (2 + half_s)))
                half_s = 1 - half_s
                ops_s = nxt_ops
                task_s = nxt_s
                nxt_s = claimed
        return _ug_sync_and_w0_mb(c, nu, use_ut=False)
    task = c["bid"]
    ops = ug_loads(c, fx.max(fx.min(task, last), 0), task < total)
    if const_expr(s <= TILE_M):
        xq_to_lds(c)
    half = fx.Int32(0)
    while task + blocks < total:
        nxt = ug_loads(c, task + blocks)
        ug_task(c, task, ops, half, close=False)
        half = 1 - half
        ops = nxt
        task = task + blocks
    w0 = down_wloads(c, fx.Int32(0), nu > 0)
    if task < total:
        ug_task(c, task, ops, half, close=True)
    return w0


# ---------------------------------------------------------------- down
def _load_inter_tile(c, u, tm, live_u=None):
    """Load `DN_STEPS` of INTER/INTERS for token tile `tm` of slot `u` (none
    read unless `live_u`)."""
    s, lane, wave, rt, sp = c["S"], c["lane"], c["wave"], c["rt"], c["s_pad"]
    st0 = wave * DN_STEPS
    gg = lane // 16
    ti = lane % 16
    tg = fx.min(tm * TILE_M + ti, s - 1)
    slots = c["slots"]
    k = kof_load(rt, fx.min(fx.max(u, 0), slots - 1) * sp + tg)
    live = (k >= 0) & (tm * TILE_M + ti < s)
    if const_expr(live_u is not None):
        live = live & live_u
    pick = tg * TOPK + fx.max(k, 0)
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)
    xs = []
    for i in range(DN_STEPS):
        at = (pick * I + (st0 + i) * 128 + 16 * gg) // 4
        cm = c["inter_cm"]
        lo = _ld4(r_i, at, cm, live)
        hi = _ld4(r_i, at + 16, cm, live)
        sb = _ld1(r_is, pick * INTERS_WORDS + 4 * (st0 + i) + gg, cm, live)
        xs.append((lo, hi, sb))
    return xs


# INTER is its own ready tag: ReLU² output is non-negative (`ug_task` clears the
# sign bit a NaN could carry), and a re-armed word has every bit set
TAG_DATA = -0x7F7F7F80  # 0x80808080: every e4m3 byte's sign bit
TAG_SENT = -1  # a re-armed INTER / INTERS word


def _inter_flat(xs):
    w = []
    for lo, hi, sb in xs:
        w += [lo[d] for d in range(4)] + [hi[d] for d in range(4)] + [sb]
    return fx.Vector.from_elements(w, fx.Int32)


def _inter_unflat(v, n):
    return [
        (
            fx.Vector.from_elements([v[9 * i + d] for d in range(4)], fx.Int32),
            fx.Vector.from_elements([v[9 * i + 4 + d] for d in range(4)], fx.Int32),
            v[9 * i + 8],
        )
        for i in range(n)
    ]


@traced
def _inter_tile_ready(c, u, tm, xs=None):
    """Slot u's INTER operands of token tile `tm` (`_load_inter_tile`; `xs`:
    loaded already) re-loaded until no byte carries the sentinel's sign bit
    and no scale word has bits above its e8m0 code: a wave waits only on the
    ug tasks that wrote its K eighth."""
    n = DN_STEPS

    def load_all():
        return _inter_flat(_load_inter_tile(c, u, tm))

    def pending(v):
        d = v[0]
        sbs = v[8]
        for i in range_constexpr(n):
            for e in range_constexpr(8):
                if const_expr(i or e):
                    d = d | v[9 * i + e]
            if const_expr(i):
                sbs = sbs | v[9 * i + 8]
        return ((d & fx.Int32(TAG_DATA)) != 0) | ((sbs & fx.Int32(-256)) != 0)

    v = _spin(load_all, pending, first=None if xs is None else _inter_flat(xs))
    return _inter_unflat(v, n)


def inter_ready(c, u, ops):
    """`down_loads`' `ops` of slot u with its INTER tile ready (at s > 16
    `down_slot` waits on each tile itself; skipped when `ug_synced=True`)."""
    if const_expr(c["S"] > TILE_M or c.get("ug_synced", False)):
        return ops
    return (*ops[:-1], _inter_tile_ready(c, u, 0, ops[-1]))


@traced
def stage_inter_rearm(c, k, n):
    """This rank's INTER / INTERS of the launch's picks := the sentinel, on CTA
    k of n, once `out` is complete on this rank (every down on this rank has
    read its INTER by then); the next writer runs in a later launch (TPX: a
    peer's, after this rank's next AR1 push)."""
    s, tid = c["S"], c["tid"]
    F.wait_out(c)
    sent = fx.Vector.filled(4, TAG_SENT, fx.Int32)
    for base, nbytes in (
        (c["inter"], s * TOPK * I),
        (c["inters"], s * TOPK * INTERS_WORDS * 4),
    ):
        n16 = nbytes // 16
        r = rsrc(base, nbytes)
        for q in range_constexpr(-(-n16 // (n * THREADS))):
            e = (q * n + k) * THREADS + tid
            if e < n16:
                bo.buffer_store(sent, r, e * 4, cache_modifier=c["inter_cm"])


def down_loads(c, u, live=None):
    """Slot u's operands for both row groups of this CTA (bid, bid + BLOCKS)
    in this wave's K eighth: w2 tiles + scale words, and for s <= 16 its picks'
    INTER loaded once and shared across both row groups (none read unless
    `live`)."""
    xs0 = _load_inter_tile(c, u, 0, live) if c["S"] <= TILE_M else ()
    return (*down_wloads(c, u, live), xs0)


def down_wloads(c, u, live=None, pair=0):
    """`down_loads`' w2 tiles and scale words for row-group pair `pair`
    (`bid + blocks * (2*pair)`, `bid + blocks * (2*pair + 1)`)."""
    bid, lane, wave, a, rt, local, blocks = (
        c["bid"],
        c["lane"],
        c["wave"],
        c["args"],
        c["rt"],
        c["local"],
        c["blocks"],
    )
    e = _expert(rt, u, local)
    nw = L.w2_expert_bytes()
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], local * H * (I // 32))
    st0 = wave * DN_STEPS
    rg0, rg1 = bid + blocks * (2 * pair), bid + blocks * (2 * pair + 1)
    wcm = _w_cm(c)
    tiles0 = [
        _ld4(r_w, L.fp4_tile_dword(rg0, I, st0 + i, lane), wcm, live)
        for i in range(DN_STEPS)
    ]
    tiles1 = [
        _ld4(r_w, L.fp4_tile_dword(rg1, I, st0 + i, lane), wcm, live)
        for i in range(DN_STEPS)
    ]
    words0 = [
        _ld1(r_s, L.scale_dword(e, H, I, rg0, st0 + 2 * i, lane), 0, live)
        for i in range(DN_STEPS // 2)
    ]
    words1 = [
        _ld1(r_s, L.scale_dword(e, H, I, rg1, st0 + 2 * i, lane), 0, live)
        for i in range(DN_STEPS // 2)
    ]
    return tiles0, tiles1, words0, words1


def down_wloads_ut(c, ut, live=None, pair=0):
    """`down_wloads` indexed by compacted tile `ut` (`u = rt["ut_u"][ut]`)."""
    u = _ut_expert_slot(c["rt"], ut, c["max_ut"])
    return down_wloads(c, u, live=live, pair=pair)


def _load_inter_tile_compact(c, base_p, m_rem):
    """Load `DN_STEPS` of INTER/INTERS for compacted tile `[base_p .. base_p + m_rem)`."""
    s, lane, wave, rt = c["S"], c["lane"], c["wave"], c["rt"]
    st0 = wave * DN_STEPS
    gg = lane // 16
    ti = lane % 16
    live = ti < m_rem
    pick = fx.ptr_load(rt["u_pick"] + (base_p + fx.min(ti, m_rem - 1)))
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)
    cm = c["inter_cm"]
    xs = []
    for i in range(DN_STEPS):
        at = (pick * I + (st0 + i) * 128 + 16 * gg) // 4
        lo = _ld4(r_i, at, cm, live)
        hi = _ld4(r_i, at + 16, cm, live)
        sb = _ld1(r_is, pick * INTERS_WORDS + 4 * (st0 + i) + gg, cm, live)
        xs.append((lo, hi, sb))
    return xs


@traced
def down_slot(c, u, ops, rgs=None, j=None, pair=0, pairs_per_slot=1):
    """One pair of row groups (`bid + blocks*(2*pair)`, `+blocks`; or `rgs`) of
    slot u on ONE read of INTER: w2 x INTER -> bf16 y (packed pairs) -> LDS
    `y[j][2*pair .. 2*pair+1]` (j = u by default); accumulates per-token sum of
    squares over all row groups into `ssq_lds`."""
    s, bid, tid, lane, wave, red, rt, sp, blocks = (
        c["S"],
        c["bid"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
        c["s_pad"],
        c["blocks"],
    )
    nt = L.ntiles(s)
    down_per = pairs_per_slot * 2
    y_pick = c.get("y_pick", False)
    tiles0, tiles1, words0, words1, xs0 = ops
    rg0, rg1 = (
        (bid + blocks * (2 * pair), bid + blocks * (2 * pair + 1))
        if rgs is None
        else rgs
    )
    xs_u = u
    u = u if j is None else j
    red_stride = WAVES * 64 * 4
    pairs = c["dn_pairs"]
    if const_expr(pairs):
        # consecutive pairs alternate two `red` pairs, and no barrier closes a
        # pair: each wave counts its partials in (arrivals of pair pidx % 2),
        # only the waves holding output rows wait for all of them and reduce,
        # then count out; a wave reuses a pair once its last reduction counted out
        nred = -(-ROWS * s // 64)
        pidx = u * pairs_per_slot + pair
        rnd = pidx // 2
        buf = pidx % 2
        red = red + buf * (2 * red_stride)
        arr = lds_addr(c["dnc"]) + buf * 4
        done = arr + 8
        nthr = 64 * nred  # the waves holding output rows
    else:
        nthr = ROWS * TILE_M
    for tm in range_constexpr(nt):
        xs = xs0 if const_expr(s <= TILE_M) else _inter_tile_ready(c, xs_u, tm)
        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(DN_STEPS):
            lo, hi, sb = xs[i]
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sa0 = _code(words0[i // 2], (i % 2) * 2 + rg0 % 2)
            sa1 = _code(words1[i // 2], (i % 2) * 2 + rg1 % 2)
            acc0 = mfma_a4b8(tiles0[i], xb, acc0, sa0, sb)
            acc1 = mfma_a4b8(tiles1[i], xb, acc1, sa1, sb)
        t_cnt = min(TILE_M, s - tm * TILE_M)
        if const_expr(s <= TILE_M):
            # Dual red buffer (16 KB): both row groups reduced in one pass
            if const_expr(pairs):
                lds_wait_ge(done, rnd * nred)
            fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
            fx.ptr_store(acc1, red + (red_stride + (wave * 64 + lane) * 4))
            if const_expr(pairs):
                if lane == 0:
                    lds_signal(arr)
                if wave < nred:
                    lds_wait_ge(arr, (rnd + 1) * WAVES)
            else:
                gpu.barrier()
            sq = fx.Float32(0.0)
            if tid < nthr:
                tt, r = tid // ROWS, tid % ROWS
                tc = fx.min(tt, t_cnt - 1)
                y0 = bf16_round(row_sum(red, r, tc))
                y0_hi = xshfl(y0, 1)
                y1 = bf16_round(row_sum(red + red_stride, r, tc))
                y1_hi = xshfl(y1, 1)
                if r % 2 == 0:
                    fx.ptr_store(
                        bf16_pair(y0, y0_hi).bitcast(fx.Int32),
                        c["y_lds"]
                        + (
                            ((u * down_per + 2 * pair + 0) * (ROWS // 2) + (r // 2))
                            * sp
                            + tm * TILE_M
                            + tt
                        ),
                    )
                    fx.ptr_store(
                        bf16_pair(y1, y1_hi).bitcast(fx.Int32),
                        c["y_lds"]
                        + (
                            ((u * down_per + 2 * pair + 1) * (ROWS // 2) + (r // 2))
                            * sp
                            + tm * TILE_M
                            + tt
                        ),
                    )
                sq = y0 * y0 + y1 * y1
            for off in range_constexpr(4):
                sq = xred(sq, 1 << off, lambda a, b: a + b)
            if (tid < nthr) & (tid % ROWS == 0):
                idx_s = u * sp + tm * TILE_M + tid // ROWS
                if const_expr(pair == 0):
                    fx.ptr_store(sq, c["ssq_lds"] + idx_s)
                else:
                    fx.ptr_store(fx.ptr_load(c["ssq_lds"] + idx_s) + sq, c["ssq_lds"] + idx_s)
            if const_expr(pairs):
                if (wave < nred) & (lane == 0):
                    lds_signal(done)
            else:
                gpu.barrier()
        else:
            if const_expr(y_pick):
                # Pick-indexed YLds (`[k][part][t][rp]` = 1 KiB*S) uses `red1`
                # (unioned with `XqLds`) for dual-red reduction!
                red1 = c["red1"]
                fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
                fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
                gpu.barrier()
                sq = fx.Float32(0.0)
                if tid < ROWS * TILE_M:
                    tt, r = tid // ROWS, tid % ROWS
                    tc = fx.min(tt, t_cnt - 1)
                    tg = tm * TILE_M + tt
                    k = kof_load(rt, xs_u * sp + fx.min(tg, s - 1))
                    y0 = bf16_round(row_sum(red, r, tc))
                    y0_hi = xshfl(y0, 1)
                    y1 = bf16_round(row_sum(red1, r, tc))
                    y1_hi = xshfl(y1, 1)
                    if (r % 2 == 0) & (tt < t_cnt) & (k >= 0):
                        rp = r // 2
                        fx.ptr_store(
                            bf16_pair(y0, y0_hi).bitcast(fx.Int32),
                            c["y_lds"]
                            + (
                                ((k * down_per + 2 * pair + 0) * s + tg) * (ROWS // 2)
                                + rp
                            ),
                        )
                        fx.ptr_store(
                            bf16_pair(y1, y1_hi).bitcast(fx.Int32),
                            c["y_lds"]
                            + (
                                ((k * down_per + 2 * pair + 1) * s + tg) * (ROWS // 2)
                                + rp
                            ),
                        )
                    sq = y0 * y0 + y1 * y1
                for off in range_constexpr(4):
                    sq = xred(sq, 1 << off, lambda a, b: a + b)
                if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
                    idx_s = u * sp + tm * TILE_M + tid // ROWS
                    if const_expr(pair == 0):
                        fx.ptr_store(sq, c["ssq_lds"] + idx_s)
                    else:
                        fx.ptr_store(
                            fx.ptr_load(c["ssq_lds"] + idx_s) + sq,
                            c["ssq_lds"] + idx_s,
                        )
                gpu.barrier()
            else:
                # Single red buffer (8 KB) fallback
                sq = fx.Float32(0.0)
                for part, acc in ((0, acc0), (1, acc1)):
                    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
                    gpu.barrier()
                    if tid < ROWS * TILE_M:
                        tt, r = tid // ROWS, tid % ROWS
                        y = bf16_round(row_sum(red, r, fx.min(tt, t_cnt - 1)))
                        y_hi = xshfl(y, 1)
                        if r % 2 == 0:
                            fx.ptr_store(
                                bf16_pair(y, y_hi).bitcast(fx.Int32),
                                c["y_lds"]
                                + (
                                    ((u * down_per + 2 * pair + part) * (ROWS // 2) + (r // 2))
                                    * sp
                                    + tm * TILE_M
                                    + tt
                                ),
                            )
                        sq = sq + y * y
                    gpu.barrier()
                for off in range_constexpr(4):
                    sq = xred(sq, 1 << off, lambda a, b: a + b)
                if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
                    idx_s = u * sp + tm * TILE_M + tid // ROWS
                    if const_expr(pair == 0):
                        fx.ptr_store(sq, c["ssq_lds"] + idx_s)
                    else:
                        fx.ptr_store(
                            fx.ptr_load(c["ssq_lds"] + idx_s) + sq,
                            c["ssq_lds"] + idx_s,
                        )


@traced
def _down_reduce_pair_store(c, acc0, acc1, base_p, m_rem, p_off, sq_in=None):
    """Dual-red reduce of one pair of row groups (`p_off`, `p_off+1`) -> `y_lds`
    and accumulate `sq_tot`."""
    s, tid, lane, wave, red, red1, rt = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["red1"],
        c["rt"],
    )
    down_per = 4
    fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
    fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
    lds_barrier()
    sq_tot = fx.Float32(0.0) if const_expr(sq_in is None) else sq_in
    if tid < ROWS * TILE_M:
        tt, r = tid // ROWS, tid % ROWS
        tc = fx.min(tt, m_rem - 1)
        pick = fx.ptr_load(rt["u_pick"] + (base_p + tc))
        tg, k = pick // TOPK, pick % TOPK
        y0 = bf16_round(row_sum(red, r, tc))
        y0_hi = xshfl(y0, 1)
        y1 = bf16_round(row_sum(red1, r, tc))
        y1_hi = xshfl(y1, 1)
        if (r % 2 == 0) & (tt < m_rem):
            rp = r // 2
            fx.ptr_store(
                bf16_pair(y0, y0_hi).bitcast(fx.Int32),
                c["y_lds"]
                + (((k * down_per + p_off) * s + tg) * (ROWS // 2) + rp),
            )
            fx.ptr_store(
                bf16_pair(y1, y1_hi).bitcast(fx.Int32),
                c["y_lds"]
                + (((k * down_per + p_off + 1) * s + tg) * (ROWS // 2) + rp),
            )
        sq_tot = sq_tot + y0 * y0 + y1 * y1
    lds_barrier()
    return sq_tot


@traced
def down_expert_fused4_compact(c, u, w0, nxt_u=None, has_nxt=None):
    """Exact 1.0x-`w2` fused 4-row-group down on ONE active local expert `u`:
    - loads `w0` (pair=0, already prefetched) & `w1` (pair=1) ONCE per expert
      regardless of how many tokens (`1..S`) routed to `u`,
    - loops over 16-token chunks `[p0 .. p1)` reading each pick's INTER ONCE
      for all 4 row groups,
    - prefetches `w_nxt` (expert `u+1`, pair=0) on the final chunk right after
      pair=0 MFMAs (reusing dead `w0` VGPRs -> ZERO extra VGPRs!)."""
    bid, tid, rt, blocks = c["bid"], c["tid"], c["rt"], c["blocks"]
    t0, t1, s0, s1 = w0
    rg0, rg1 = bid, bid + blocks
    rg2, rg3 = bid + 2 * blocks, bid + 3 * blocks
    p0 = uniform(fx.ptr_load(rt["u_off"] + u))
    p1 = uniform(fx.ptr_load(rt["u_off"] + (u + 1)))

    # Non-last full 16-token chunks (only executes for hot experts with > 16 picks!)
    # Issue chunk 0's INTER (`xs`, fast MALL) BEFORE `w1` (slow HBM) so CDNA4's
    # in-order VM_CNT lets pair=0 MFMAs start immediately while `w1` flies in HBM!
    has_multi = (p0 + TILE_M) < p1
    xs0 = _load_inter_tile_compact(c, p0, fx.min(fx.Int32(TILE_M), p1 - p0))
    w1 = down_wloads(c, u, pair=1)
    t2, t3, s2, s3 = w1

    base = p0
    xs_v = _inter_flat(xs0)
    if has_multi:
        # Chunk 0 uses already-issued `xs0`, subsequent non-last chunks load fresh `xs_c`
        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(DN_STEPS):
            lo, hi, sb = xs0[i]
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sa0 = _code(s0[i // 2], (i % 2) * 2 + rg0 % 2)
            sa1 = _code(s1[i // 2], (i % 2) * 2 + rg1 % 2)
            acc0 = mfma_a4b8(t0[i], xb, acc0, sa0, sb)
            acc1 = mfma_a4b8(t1[i], xb, acc1, sa1, sb)
        sq_c = _down_reduce_pair_store(c, acc0, acc1, base, fx.Int32(TILE_M), 0)

        acc2 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc3 = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(DN_STEPS):
            lo, hi, sb = xs0[i]
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sa2 = _code(s2[i // 2], (i % 2) * 2 + rg2 % 2)
            sa3 = _code(s3[i // 2], (i % 2) * 2 + rg3 % 2)
            acc2 = mfma_a4b8(t2[i], xb, acc2, sa2, sb)
            acc3 = mfma_a4b8(t3[i], xb, acc3, sa3, sb)
        sq_c = _down_reduce_pair_store(
            c, acc2, acc3, base, fx.Int32(TILE_M), 2, sq_in=sq_c
        )
        for off in range_constexpr(4):
            sq_c = xred(sq_c, 1 << off, lambda a, b: a + b)
        if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
            tt = tid // ROWS
            pick = fx.ptr_load(rt["u_pick"] + (base + tt))
            fx.ptr_store(sq_c, c["ssq_lds"] + pick)
        base = base + TILE_M
        while base + TILE_M < p1:
            xs_c = _load_inter_tile_compact(c, base, fx.Int32(TILE_M))
            acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(DN_STEPS):
                lo, hi, sb = xs_c[i]
                xb = fx.Vector.from_elements(
                    [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                )
                sa0 = _code(s0[i // 2], (i % 2) * 2 + rg0 % 2)
                sa1 = _code(s1[i // 2], (i % 2) * 2 + rg1 % 2)
                acc0 = mfma_a4b8(t0[i], xb, acc0, sa0, sb)
                acc1 = mfma_a4b8(t1[i], xb, acc1, sa1, sb)
            sq_c = _down_reduce_pair_store(c, acc0, acc1, base, fx.Int32(TILE_M), 0)

            acc2 = fx.Vector.filled(4, 0.0, fx.Float32)
            acc3 = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(DN_STEPS):
                lo, hi, sb = xs_c[i]
                xb = fx.Vector.from_elements(
                    [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                )
                sa2 = _code(s2[i // 2], (i % 2) * 2 + rg2 % 2)
                sa3 = _code(s3[i // 2], (i % 2) * 2 + rg3 % 2)
                acc2 = mfma_a4b8(t2[i], xb, acc2, sa2, sb)
                acc3 = mfma_a4b8(t3[i], xb, acc3, sa3, sb)
            sq_c = _down_reduce_pair_store(
                c, acc2, acc3, base, fx.Int32(TILE_M), 2, sq_in=sq_c
            )
            for off in range_constexpr(4):
                sq_c = xred(sq_c, 1 << off, lambda a, b: a + b)
            if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
                tt = tid // ROWS
                pick = fx.ptr_load(rt["u_pick"] + (base + tt))
                fx.ptr_store(sq_c, c["ssq_lds"] + pick)
            base = base + TILE_M
        xs_v = _inter_flat(_load_inter_tile_compact(c, base, p1 - base))

    # Final chunk `[base .. p1)` (1 <= m_rem <= 16); reuse `xs0` when single-chunk!
    m_rem = p1 - base
    xs = _inter_unflat(xs_v, DN_STEPS)
    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(DN_STEPS):
        lo, hi, sb = xs[i]
        xb = fx.Vector.from_elements(
            [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
        )
        sa0 = _code(s0[i // 2], (i % 2) * 2 + rg0 % 2)
        sa1 = _code(s1[i // 2], (i % 2) * 2 + rg1 % 2)
        acc0 = mfma_a4b8(t0[i], xb, acc0, sa0, sb)
        acc1 = mfma_a4b8(t1[i], xb, acc1, sa1, sb)

    if const_expr(nxt_u is not None):
        w_nxt = down_wloads(c, nxt_u, live=has_nxt, pair=0)
    else:
        w_nxt = w0

    sq_tot = _down_reduce_pair_store(c, acc0, acc1, base, m_rem, 0)

    acc2 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc3 = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range_constexpr(DN_STEPS):
        lo, hi, sb = xs[i]
        xb = fx.Vector.from_elements(
            [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
        )
        sa2 = _code(s2[i // 2], (i % 2) * 2 + rg2 % 2)
        sa3 = _code(s3[i // 2], (i % 2) * 2 + rg3 % 2)
        acc2 = mfma_a4b8(t2[i], xb, acc2, sa2, sb)
        acc3 = mfma_a4b8(t3[i], xb, acc3, sa3, sb)

    sq_tot = _down_reduce_pair_store(c, acc2, acc3, base, m_rem, 2, sq_in=sq_tot)

    for off in range_constexpr(4):
        sq_tot = xred(sq_tot, 1 << off, lambda a, b: a + b)
    if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
        tt = tid // ROWS
        if tt < m_rem:
            pick = fx.ptr_load(rt["u_pick"] + (base + tt))
            fx.ptr_store(sq_tot, c["ssq_lds"] + pick)
    return w_nxt


@traced
def _down_slots(c, nu, w0, fin, n_ut=None):
    """`run_down`'s slots: exact 1.0x-`w2` per-expert compacted down in `y_pick`
    mode with full `w2` pipelining, or per-slot pipelined down at S <= 16."""
    pairs_per_slot = down_per_cta(c["blocks"]) // 2
    y_pick = c.get("y_pick", False)
    u = fx.Int32(0)
    live = nu > 0
    if const_expr(y_pick and pairs_per_slot == 2):
        w_cur = w0
        last_u = nu - 1
        while u < nu:
            has_nxt = (u + 1) < nu
            w_cur = down_expert_fused4_compact(
                c, u, w_cur, nxt_u=fx.min(u + 1, last_u), has_nxt=has_nxt
            )
            u = u + 1
        return fin()
    ops = (*w0, _load_inter_tile(c, fx.Int32(0), 0, live) if c["S"] <= TILE_M else ())
    if const_expr(pairs_per_slot == 1):
        while u + 1 < nu:
            ops = inter_ready(c, u, ops)
            nxt = down_loads(c, u + 1)
            down_slot(c, u, ops)
            ops = nxt
            u = u + 1
        late = fin()
        if nu > 0:
            ops = inter_ready(c, u, ops)
            down_slot(c, u, ops)
        return late
    while u + 1 < nu:
        ops = inter_ready(c, u, ops)
        w1 = down_wloads(c, u, pair=1)
        down_slot(c, u, ops, pair=0, pairs_per_slot=2)
        nxt = down_loads(c, u + 1)
        down_slot(c, u, (*w1, ops[-1]), pair=1, pairs_per_slot=2)
        ops = nxt
        u = u + 1
    late = fin()
    if nu > 0:
        ops = inter_ready(c, u, ops)
        w1 = down_wloads(c, u, pair=1)
        down_slot(c, u, ops, pair=0, pairs_per_slot=2)
        down_slot(c, u, (*w1, ops[-1]), pair=1, pairs_per_slot=2)
    return late


@traced
def run_down(c, nu, w0, fin, n_ut=None):
    """All row groups of this CTA over every slot/tile; each pick's partial sum
    of squares over the CTA's rows -> `SSQE[pick][CTA]`."""
    s, tid, bid, rt, local, sp, blocks = (
        c["S"],
        c["tid"],
        c["bid"],
        c["rt"],
        c["local"],
        c["s_pad"],
        c["blocks"],
    )
    y_pick = c.get("y_pick", False)
    late = _down_slots(c, nu, w0, fin, n_ut=n_ut)
    gpu.barrier()
    if const_expr(y_pick):
        tot_picks = uniform(fx.ptr_load(rt["u_off"] + nu))
        for q in range_constexpr(-(-(s * TOPK) // THREADS)):
            idx = tid + THREADS * q
            if idx < tot_picks:
                pick = fx.ptr_load(rt["u_pick"] + idx)
                v = fx.ptr_load(c["ssq_lds"] + pick)
                c["put"](c["ssqe"], pick * blocks + bid, v)
        return late
    # every pick of a slot's tokens: its CTA partial -> SSQE
    for q in range_constexpr(-(-(local * sp) // THREADS)):
        jj = tid + THREADS * q
        u, tt = jj // sp, jj % sp
        if (jj < local * sp) & (u < nu) & (tt < s):
            k = kof_load(rt, u * sp + tt)
            if k >= 0:
                v = fx.ptr_load(c["ssq_lds"] + (u * sp + tt))
                c["put"](c["ssqe"], (tt * TOPK + k) * blocks + bid, v)
    return late


@traced
def stage_enorm(c):
    """CTA p < S TOPK (strided by `blocks` when S*TOPK > blocks): pick p's
    `blocks` partials in CTA order -> its rstd -> RSTD p (picks to other ranks
    skipped)."""
    s, tid, lane, wave, red, rt, local, blocks = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
        c["local"],
        c["blocks"],
    )
    for q in range_constexpr(-(-(s * TOPK) // blocks)):
        p = c["bid"] + blocks * q
        t, k = p // TOPK, p % TOPK
        le = (
            fx.ptr_load(rt["route"] + (fx.min(t, s - 1) * 2 * TOPK + k))
            - c["rank"] * local
        )
        if (p < s * TOPK) & (le >= 0) & (le < local):
            v = fx.Float32(0.0)
            if tid < blocks:
                v = c["poll"]([(c["ssqe"], p * blocks + tid, 1)])[0][0].bitcast(
                    fx.Float32
                )
            v = wave_sum(v)
            if lane == 0:
                fx.ptr_store(v, red + wave)
            lds_barrier()
            if tid == 0:
                tot = fx.ptr_load(red + 0)
                for w in range_constexpr(1, blocks // 64):
                    tot = tot + fx.ptr_load(red + w)
                c["put"](
                    c["rstd"],
                    p,
                    hw_rsq(tot * fx.Float32(1.0 / H) + fx.Float32(c["eps"])),
                )
            lds_barrier()


def _combine_load_scs(c, r_en, p0, parts_per_pass, half_thr, t0=0):
    """Issue `enorm` scale loads for `parts_per_pass` row-group parts starting
    at `p0` over tokens starting at `t0` (out of range, so not read, for
    another rank's picks)."""
    tid, bid, rt, local, blocks = (
        c["tid"],
        c["bid"],
        c["rt"],
        c["local"],
        c["blocks"],
    )
    act = tid < parts_per_pass * half_thr
    tc = fx.min(tid, parts_per_pass * half_thr - 1)
    part = p0 + tc // half_thr
    rem = tc % half_thr
    t, rp = t0 + rem // (ROWS // 2), rem % (ROWS // 2)
    rgd = bid + blocks * part
    scs = []
    for k in range_constexpr(TOPK):
        le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - c["rank"] * local
        mine = act & (le >= 0) & (le < local)
        sv = fx.Vector(
            bo.buffer_load(
                r_en,
                mine.select(le * H + rgd * ROWS + 2 * rp, fx.Int32(0x1FFFFFFE)),
                vec_width=2,
                dtype=T.f32,
            )
        )
        scs.append([sv[0], sv[1]])
    return act, part, t, rp, rgd, scs


@traced
def stage_combine(c):
    """The CTA's rows (2 row groups at 256 CUs, 4 at 128 CUs): bf16(y rstd
    scale_e) x the route weight, summed over each token's local picks in top-k
    order -> bf16 partials -> every rank's AR3 (zeros for a token with no local
    pick). Supports S > 64 (e.g., S=72/112) via 64-token passes."""
    s, tid, rt, local, sp, blocks = (
        c["S"],
        c["tid"],
        c["rt"],
        c["local"],
        c["s_pad"],
        c["blocks"],
    )
    a = c["args"]
    y_pick = c.get("y_pick", False)
    down_per = down_per_cta(blocks)
    t_chunk = min(s, THREADS // (ROWS // 2))
    first_half_thr = (ROWS // 2) * min(t_chunk, s)
    first_ppp = (
        down_per
        if down_per * first_half_thr <= THREADS
        else (2 if 2 * first_half_thr <= THREADS else 1)
    )
    r_en = rsrc(a["enorm"], local * H * 4)
    # pass 0's norm scales in flight before the RSTD poll
    act, part, t, rp, rgd, scs = _combine_load_scs(
        c, r_en, 0, first_ppp, first_half_thr, t0=0
    )
    # every local pick's rstd -> LDS
    for q in range_constexpr(-(-(s * TOPK) // THREADS)):
        idx = tid + THREADS * q
        if idx < s * TOPK:
            tt, k = idx // TOPK, idx % TOPK
            le = fx.ptr_load(rt["route"] + (tt * 2 * TOPK + k)) - c["rank"] * local
            if (le >= 0) & (le < local):
                r = c["poll"]([(c["rstd"], idx, 1)])[0][0]
                fx.ptr_store(r.bitcast(fx.Float32), c["rstd_lds"] + idx)
    gpu.barrier()
    for t0 in range_constexpr(0, s, t_chunk):
        t_cnt = min(t_chunk, s - t0)
        half_thr = (ROWS // 2) * t_cnt
        parts_per_pass = (
            down_per
            if down_per * half_thr <= THREADS
            else (2 if 2 * half_thr <= THREADS else 1)
        )
        for p0 in range_constexpr(0, down_per, parts_per_pass):
            if const_expr(t0 > 0 or p0 > 0):
                act, part, t, rp, rgd, scs = _combine_load_scs(
                    c, r_en, p0, parts_per_pass, half_thr, t0=t0
                )
            if act:
                acc = [fx.Float32(0.0), fx.Float32(0.0)]
                for k in range_constexpr(TOPK):
                    le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - c["rank"] * local
                    loc = (le >= 0) & (le < local)
                    if loc:
                        r = fx.ptr_load(c["rstd_lds"] + (t * TOPK + k))
                        wt = pick_weight(c, t, k)
                        if const_expr(y_pick):
                            yw = fx.ptr_load(
                                c["y_lds"]
                                + (((k * down_per + part) * s + t) * (ROWS // 2) + rp)
                            )
                        else:
                            u = fx.ptr_load(rt["flag"] + le)
                            yw = fx.ptr_load(
                                c["y_lds"]
                                + (((u * down_per + part) * (ROWS // 2) + rp) * sp + t)
                            )
                        ys = bf2_f32(yw)
                        for d in range_constexpr(2):
                            acc[d] = acc[d] + bf16_round(ys[d] * r * scs[k][d]) * wt
                v0, v1 = bf16_round(acc[0]), bf16_round(acc[1])
                AR.push(c, "ar3", t, rgd * ROWS + 2 * rp, [v0, v1])
            if const_expr(y_pick):
                sched_barrier()
            else:
                gpu.barrier()
