# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's sublayer boundaries inside the layer launch, on the boundary tasks
(CTAs 0 .. NRED - 1, 128 hidden columns each; a wave a token, two columns a
lane), and wo's GEMV with its all-reduce push.

`stage_attn_boundary`: the attention output's all-reduce (AR1, rank order,
bf16), `rms_norm` with post_attention_norm, the gated residual mix (fp32,
-> RES1) and ffn_norm -> the MoE input x (bf16 XBUF and its MXFP8 image XQ /
XQS, then XQF). `stage_ffn_boundary`: the shared expert's and the routed
experts' all-reduces (AR2, AR3), the shared expert's output norm, `rms_norm`
with post_ffn_norm, the residual mix (-> `res_out`, fp32) and the next
projection's norm (-> `out`, bf16). Every row-wide sum of squares is the
tasks' partials (MSQ*) summed in task order, so every task reads the same
rstd. The formulas are `ops/norm.py`'s."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common.ops import wait_vmem
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld,
    lds_barrier,
    mfma_bf16,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import gemv

H = L.HIDDEN
COLS = L.COLS
NRED = L.NRED


def token_passes(s):
    """Passes of a boundary task over s tokens, a wave a token."""
    return -(-s // WAVES)


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def _pair(a, b):
    return bf16_pair(a, b).bitcast(fx.Int32)


def _f2(addr, i):
    """fp32 elements i, i + 1 at `addr`."""
    v = ld(addr, i, fx.Float32, 2)
    return v[0], v[1]


# ---------------------------------------------------------------- MXFP8
def e8m0(amax):
    """The e8m0 code of ceil_pow2(amax / 448), at least 1 (amd-kernels'
    `quantize_mxfp8`, the stock MoE's activation quant)."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    e = (((u & 0x7FFFFF) != 0) & (e < 255)).select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def fp8x2(a, b, code):
    """(a, b) / 2^(code - 127) as two e4m3 in the low 16 bits (RNE,
    saturating)."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old = llvm.bitcast(ty, fx.Int32(0).ir_value())
    res = llvm.call_intrinsic(
        ty,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            old,
            fx.Float32(a).ir_value(),
            fx.Float32(b).ir_value(),
            (code << 23).bitcast(fx.Float32).ir_value(),
            fx.Boolean(False).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(llvm.bitcast(T.i32, res)) & 0xFFFF


# ---------------------------------------------------------------- wo
def o_loads(c, rg):
    """Wo rows 16 rg .. (K = CORE): this wave's weights."""
    return gemv.loads(c["lane"], c["wave"], c["args"]["w_o"], rg * L.ROWS, c["core"],
                      nt=c.get("weight_nt", True), packed=c["packed"]["w_o"])  # fmt: skip


@traced
def stage_o(c, rg, ops):
    """Wo rows 16 rg .. on the core rows (LDS for s <= 16, L2 global above)
    -> bf16 partials -> every rank's AR1, this rank's slot."""
    s, tid, lane, wave, red, core = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["core"],
    )
    if fx.const_expr(s <= L.TILE_M):
        xrow = core + gemv.LDS_PAD
        accs = [gemv.mfmas(lane, wave, c["xl"], xrow, core, s, ops)]
    else:
        accs = gemv.mfmas_global_tiles(
            lane, wave, c["args"]["core"], core, 0, core, s, ops
        )
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if tid < t_cnt * (L.ROWS // 2):
            i = tid // (L.ROWS // 2)
            rp = tid % (L.ROWS // 2)
            v0 = bf16_round(row_sum(red, 2 * rp, i))
            v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
            AR.push(c, "ar1", tm * L.TILE_M + i, rg * L.ROWS + 2 * rp, [v0, v1])
        gpu.barrier()


def o_issue(c):
    """The core rows (16 B a thread, when s <= 16) and this CTA's first pair of
    wo weights (rows 16 (bid + blocks j) ..), issued first: loads return in
    issue order, so a prefetch issued after them does not hold them back."""
    s, tid, core_k, blocks = c["S"], c["tid"], c["core"], c["blocks"]
    if s <= L.TILE_M:
        words = s * core_k // 8
        core = [
            fx.Vector(
                bo.buffer_load(
                    rsrc(c["args"]["core"]),
                    fx.min(tid + 512 * i, words - 1) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            for i in range(-(-words // 512))
        ]
    else:
        core = []
    return core, [o_loads(c, c["bid"] + blocks * j) for j in range(2)]


@traced
def run_oproj(c, issued):
    """This CTA's wo tasks on the core rows (`o_issue`'s loads); fused on one
    LDS read and dual `red` buffer at s <= 16 (2 row groups at 256 CUs, 4 at
    128 CUs in two pipelined pairs)."""
    s, tid, bid, lane, wave, red, core_k, blocks = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["core"],
        c["blocks"],
    )
    o_per = (H // L.ROWS) // blocks
    core, oops = issued
    if const_expr(s <= L.TILE_M):
        words = s * core_k // 8
        xrow = core_k + gemv.LDS_PAD
        for i in range_constexpr(len(core)):
            e = fx.min(tid + 512 * i, words - 1)
            if tid + 512 * i < words:
                fx.ptr_store(
                    core[i],
                    c["xl"] + (e // (core_k // 8) * xrow + e % (core_k // 8) * 8) // 2,
                )
        gpu.barrier()
        per, n = gemv.chunks(core_k)
        g = lane // L.ROWS
        t = fx.min(lane % L.ROWS, s - 1)
        red_stride = WAVES * 64 * 4
        half_thr = s * (L.ROWS // 2)
        cur = oops
        for p in range_constexpr(0, o_per, 2):
            if const_expr(p + 2 < o_per):
                nxt = [
                    o_loads(c, bid + blocks * (p + 2)),
                    o_loads(c, bid + blocks * (p + 3)),
                ]
            acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(per):
                ch = wave + WAVES * i
                live = ch < n
                kk = fx.min(ch, n - 1) * gemv.KCH + g * 8
                for q in range_constexpr(4):
                    xb = fx.Vector(
                        fx.ptr_load(
                            c["xl"] + (t * xrow + kk + 32 * q) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    if const_expr(gemv.const_live(per, n)):
                        xb = fx.Vector.from_elements(
                            [live.select(xb[d], fx.Int32(0)) for d in range(4)],
                            fx.Int32,
                        )
                    xbf = xb.bitcast(fx.BFloat16)
                    acc0 = mfma_bf16(cur[0][i][q].bitcast(fx.BFloat16), xbf, acc0)
                    acc1 = mfma_bf16(cur[1][i][q].bitcast(fx.BFloat16), xbf, acc1)
            fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
            fx.ptr_store(acc1, red + (red_stride + (wave * 64 + lane) * 4))
            gpu.barrier()
            if tid < 2 * half_thr:
                j = tid // half_thr
                rem = tid % half_thr
                i, rp = rem // (L.ROWS // 2), rem % (L.ROWS // 2)
                rg = bid + blocks * (p + j)
                rptr = red + j * red_stride
                v0 = bf16_round(row_sum(rptr, 2 * rp, i))
                v1 = bf16_round(row_sum(rptr, 2 * rp + 1, i))
                AR.push(c, "ar1", i, rg * L.ROWS + 2 * rp, [v0, v1])
            gpu.barrier()
            if const_expr(p + 2 < o_per):
                cur = nxt
        return
    if const_expr(c.get("y_pick", False)):
        # Fast L2-cached (`cm=0`) fused 2-row-group oproj with dual-red (`red`+`red1`)
        # — 2x fewer core loads, 4x fewer barriers, 0 VMEM-draining gpu.barriers!
        nt = L.ntiles(s)
        per, n = gemv.chunks(core_k)
        g = lane // L.ROWS
        r_x = rsrc(c["args"]["core"])
        red1 = c["red1"]
        cur = oops
        for p in range_constexpr(0, o_per, 2):
            for tm in range_constexpr(nt):
                t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
                tl = tm * L.TILE_M + fx.min(lane % L.ROWS, t_cnt - 1)
                if const_expr(p + 2 < o_per and tm == max(0, nt - 3)):
                    nxt = [
                        o_loads(c, bid + blocks * (p + 2)),
                        o_loads(c, bid + blocks * (p + 3)),
                    ]
                acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
                acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
                for i in range_constexpr(per):
                    ch = wave + WAVES * i
                    live = ch < n
                    kk = fx.min(ch, n - 1) * gemv.KCH + g * 8
                    xbs = [
                        fx.Vector(
                            bo.buffer_load(
                                r_x,
                                (tl * core_k + kk + 32 * q) // 2,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=0,
                            )
                        )
                        for q in range(4)
                    ]
                    for q in range_constexpr(4):
                        xb = xbs[q]
                        if const_expr(gemv.const_live(per, n)):
                            xb = fx.Vector.from_elements(
                                [live.select(xb[d], fx.Int32(0)) for d in range(4)],
                                fx.Int32,
                            )
                        xbf = xb.bitcast(fx.BFloat16)
                        acc0 = mfma_bf16(
                            cur[0][i][q].bitcast(fx.BFloat16), xbf, acc0
                        )
                        acc1 = mfma_bf16(
                            cur[1][i][q].bitcast(fx.BFloat16), xbf, acc1
                        )
                fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
                fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
                lds_barrier()
                half_thr = t_cnt * (L.ROWS // 2)
                if tid < half_thr:
                    i_t, rp = tid // (L.ROWS // 2), tid % (L.ROWS // 2)
                    rg = bid + blocks * p
                    v0 = bf16_round(row_sum(red, 2 * rp, i_t))
                    v1 = bf16_round(row_sum(red, 2 * rp + 1, i_t))
                    AR.push(
                        c,
                        "ar1",
                        tm * L.TILE_M + i_t,
                        rg * L.ROWS + 2 * rp,
                        [v0, v1],
                    )
                if (tid >= half_thr) & (tid < 2 * half_thr):
                    rem = tid - half_thr
                    i_t, rp = rem // (L.ROWS // 2), rem % (L.ROWS // 2)
                    rg = bid + blocks * (p + 1)
                    v0 = bf16_round(row_sum(red1, 2 * rp, i_t))
                    v1 = bf16_round(row_sum(red1, 2 * rp + 1, i_t))
                    AR.push(
                        c,
                        "ar1",
                        tm * L.TILE_M + i_t,
                        rg * L.ROWS + 2 * rp,
                        [v0, v1],
                    )
                lds_barrier()
            if const_expr(p + 2 < o_per):
                cur = nxt
        return
    for j in range_constexpr(o_per):
        op = oops[j] if j < 2 else o_loads(c, bid + blocks * j)
        stage_o(c, bid + blocks * j, op)


# ---------------------------------------------------------------- row sums
STAT_SLOTS = 12  # a (task, token)'s partial sums in a STAT region


@traced
def _put_stats(c, region, j, t, mine, vals):
    """This task's partial sums `vals` of token t (each over the wave's 128
    columns) -> STAT pairs (j, t)."""
    sums = [wave_sum(v) for v in vals]
    if mine & (c["lane"] == 0):
        # two pairs a store: a buffer store carries at most 4 dwords
        for q in range_constexpr(0, len(sums), 2):
            c["put_words"](
                region,
                (j * c["S"] + t) * STAT_SLOTS + q,
                [x.bitcast(fx.Int32) for x in sums[q : q + 2]],
            )


def folds(c):
    """At two-shot xGMI widths the column owner's task computes the row sums from
    the sum it broadcasts and pushes them to every rank (`push_stats`): no
    separate stats round. Under PCIe AR every rank already holds the full
    reduced tensor locally, so stats stay 100% local in scratch."""
    return (not c.get("pcie_ar", False)) and AR.two_shot(c["S"])


@traced
def _stage_stats(c, t, mine, vals):
    """`_put_stats`' sums of token t -> LDS `red` `[t][STAT_SLOTS]`."""
    sums = [wave_sum(v) for v in vals]
    if mine & (c["lane"] == 0):
        for q in range_constexpr(len(sums)):
            fx.ptr_store(sums[q], c["red"] + (t * STAT_SLOTS + q))


@traced
def push_stats(c, region, j, nv):
    """The owner task j's staged sums -> STAT pairs (j, t) of every rank's
    peer region `region`, wave p < TP to rank p (one descriptor a wave)."""
    s, lane = c["S"], c["lane"]
    gpu.barrier()
    mine = j * COLS // (H // c["tp"]) == c["rank"]
    if const_expr(c["tp"] < WAVES):
        mine = mine & (c["wave"] < c["tp"])
    if mine:
        npr = nv // 2
        peer = AR._peer_at(c["peer"][region], uniform(c["wave"]), c["tp"])
        for it in range_constexpr(-(-s * npr // 64)):
            e = lane + 64 * it
            if e < s * npr:
                t, q = e // npr, 2 * (e % npr)
                v = [fx.ptr_load(c["red"] + (t * STAT_SLOTS + q + d)) for d in range(2)]
                c["put_words"](
                    peer,
                    (j * s + t) * STAT_SLOTS + q,
                    [x.bitcast(fx.Int32) for x in v],
                )


@traced
def load_stats(c, region, nv):
    """Every boundary task's `nv` partial sums of each token -> their totals
    in LDS `stats` `[token][STAT_SLOTS]`, a lane a task, summed over the wave in
    one fixed order (the same on every task)."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    for p in range_constexpr(token_passes(s)):
        t = wave + WAVES * p
        if t < s:
            got = c["poll_masked"](
                [
                    (region, (lane * s + t) * STAT_SLOTS + q, min(2, nv - q))
                    for q in range(0, nv, 2)
                ]
            )
            for v in range_constexpr(nv):
                tot = wave_sum(f32_of(got[v // 2][v % 2]))
                if lane == 0:
                    fx.ptr_store(tot, c["stats"] + (t * STAT_SLOTS + v))
    gpu.barrier()


def _stat(c, t, v):
    return fx.ptr_load(c["stats"] + (t * STAT_SLOTS + v))


def _rsq(c, ssq):
    return hw_rsq(ssq * fx.Float32(1.0 / H) + fx.Float32(c["eps"]))


def _reduce_passes(c, regions, col):
    """Every token pass's `regions` words in one `AR.reduce_many` ->
    `[pass][region]` (lo, hi)."""
    s, tid = c["S"], c["tid"]
    items = []
    for p in range(token_passes(s)):
        tt = tid // 64 + WAVES * p
        items += [(r, fx.min(tt, s - 1), col, tt < s) for r in regions]
    got = AR.reduce_many(c, items)
    n = len(regions)
    return [got[p * n : (p + 1) * n] for p in range(token_passes(s))]


# ---------------------------------------------------------------- after attention
@traced
def stage_attn_boundary(c, j):
    """Columns 128 j .. (module docstring): AR1 -> branch b; one hand-off of
    the row sums that give both norms: with P = bc1 pw, Q = rc1 residual and
    z = r1 P b + Q, sum z^2 = r1^2 sum (P b)^2 + 2 r1 sum P b Q + sum Q^2; z ->
    RES1; x = bf16(z r2 ffn_w) -> XBUF, XQ, XQS; then XQF pair j."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    np_ = token_passes(s)
    col = j * COLS + 2 * lane
    pw0, pw1 = _f2(a["post_attn_w"], col)
    bc0, bc1 = _f2(a["attn_bc"], col)
    rc0, rc1 = _f2(a["attn_rc"], col)
    p0, p1 = bc0 * pw0, bc1 * pw1
    stream_pcie = c.get("pcie_ar", False) and np_ > 2
    br = []
    if const_expr(not stream_pcie):
        got = _reduce_passes(c, ("ar1",), col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        x0, x1 = _f2(a["residual"], t * H + col)
        if const_expr(stream_pcie):
            lo, hi = AR.reduce_many(c, [("ar1", t, col, tt < s)])[0]
        else:
            lo, hi = got[p][0]
        b0, b1 = bf16_round(lo), bf16_round(hi)
        q0, q1 = rc0 * x0, rc1 * x1
        if const_expr(not stream_pcie):
            br.append((b0, b1, x0, x1))
        sums = [b0 * b0 + b1 * b1, p0 * p0 * b0 * b0 + p1 * p1 * b1 * b1,
                p0 * b0 * q0 + p1 * b1 * q1, q0 * q0 + q1 * q1]  # fmt: skip
        if const_expr(folds(c)):
            _stage_stats(c, t, tt < s, sums)
        else:
            _put_stats(c, c["stat1"], j, t, tt < s, sums)
    if const_expr(folds(c)):
        push_stats(c, "st1", j, 4)
    load_stats(c, c["peer"]["st1_own"] if folds(c) else c["stat1"], 4)
    fw0, fw1 = _f2(a["ffn_w"], col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        r1 = _rsq(c, _stat(c, t, 0))
        r2 = _rsq(
            c,
            r1 * r1 * _stat(c, t, 1)
            + fx.Float32(2.0) * r1 * _stat(c, t, 2)
            + _stat(c, t, 3),
        )
        if const_expr(stream_pcie):
            lo, hi = AR.reduce_many(c, [("ar1", t, col, tt < s)])[0]
            b0, b1 = bf16_round(lo), bf16_round(hi)
            x0, x1 = _f2(a["residual"], t * H + col)
        else:
            b0, b1, x0, x1 = br[p]
        z0 = bc0 * (b0 * r1 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r1 * pw1) + rc1 * x1
        y0, y1 = bf16_round(z0 * r2 * fw0), bf16_round(z1 * r2 * fw1)
        # the MXFP8 block of 32 columns: 16 lanes
        amax = fx.max(fx.Float32(fmath.absf(y0)), fx.Float32(fmath.absf(y1)))
        for off in range_constexpr(4):
            amax = xred(amax, 1 << off, fx.max)
        code = e8m0(amax)
        h = fp8x2(y0, y1, code)
        word = h | (xshfl(h, 1) << 16)
        # the task's four block codes (lanes 0, 16, 32, 48) in one word, lane 0
        c16 = xshfl(code, 16)
        codes = code | (c16 << 8) | (xshfl(code, 32) << 16) | (xshfl(c16, 32) << 24)
        if tt < s:
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(c["res1"]),
                t * H + col,
            )
            bo.buffer_store(
                _pair(y0, y1),
                rsrc(c["xbuf"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )
            if lane % 2 == 0:
                bo.buffer_store(
                    word, rsrc(c["xq"]), (t * H + col) // 4, cache_modifier=CM_DEV
                )
            if lane == 0:
                bo.buffer_store(
                    codes, rsrc(c["xqs"]), t * (H // 128) + j, cache_modifier=CM_DEV
                )
    CP.publish(c, "xqf", j)


@traced
def wait_x(c):
    """Every boundary task's XQF: x (XBUF, XQ, XQS) is complete."""
    n = c["blocks"] if c.get("split_b", False) else NRED
    if c["tid"] < n:
        c["poll"]([(CP.mine(c, "xqf"), c["tid"], 1)])
    gpu.barrier()


def split_s0(s: int) -> int:
    """First half token count (WAVES-aligned) for 128-CTA split boundary."""
    return ((s // 2 + WAVES - 1) // WAVES) * WAVES


def split_max_passes(s: int) -> int:
    """Max WAVES-wide token passes owned by either half in 128-CTA split boundary."""
    s0 = split_s0(s)
    return max(s0 // WAVES, -(-(s - s0) // WAVES))


@traced
def load_stats_range(c, region, nv, t_start, t_end, np_max):
    """Poll `nv` partial sums for this CTA's token range `[t_start, t_end)`
    (2 passes batched per `poll_masked` call -> 2x fewer serialized MALL waits!)
    and store row totals into `stats[t][0..nv-1]`."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    step = 4 if nv <= 4 else 2
    for p0 in range_constexpr(0, np_max, step):
        cnt = min(step, np_max - p0)
        tts = [t_start + wave + WAVES * (p0 + q) for q in range(cnt)]
        ts = [fx.min(tt, s - 1) for tt in tts]
        lives = [tt < t_end for tt in tts]
        specs = [
            (region, (lane * s + ts[q]) * STAT_SLOTS + r0, min(2, nv - r0))
            for q in range(cnt)
            for r0 in range(0, nv, 2)
        ]
        got = c["poll_masked"](specs)
        n_groups = (nv + 1) // 2
        for q in range_constexpr(cnt):
            if lives[q]:
                base = q * n_groups
                for v in range_constexpr(nv):
                    tot = wave_sum(f32_of(got[base + v // 2][v % 2]))
                    if lane == 0:
                        fx.ptr_store(tot, c["stats"] + (ts[q] * STAT_SLOTS + v))
    gpu.barrier()


@traced
def stage_attn_boundary_split(c):
    """128-CTA token-split `stage_attn_boundary`: CTAs 0..63 own tokens
    `[0, s0)` and CTAs 64..127 own `[s0, s)`. Caches Pass-1 `(ar1, residual)`
    in `BLds.bcache` (on-chip LDS!) so Pass-2 does ZERO `CM_SYS` re-reads!"""
    s, tid, bid, lane, wave = c["S"], c["tid"], c["bid"], c["lane"], c["wave"]
    a = c["args"]
    s0 = split_s0(s)
    np_max = split_max_passes(s)
    is_hi = bid >= NRED
    j = bid % NRED
    t_start = is_hi.select(fx.Int32(s0), fx.Int32(0))
    t_end = is_hi.select(fx.Int32(s), fx.Int32(s0))
    col = j * COLS + 2 * lane
    pw0, pw1 = _f2(a["post_attn_w"], col)
    bc0, bc1 = _f2(a["attn_bc"], col)
    rc0, rc1 = _f2(a["attn_rc"], col)
    p0, p1 = bc0 * pw0, bc1 * pw1
    bcache = c["bcache"]
    for p in range_constexpr(np_max):
        tt = t_start + wave + WAVES * p
        t = fx.min(tt, s - 1)
        live = tt < t_end
        x0, x1 = _f2(a["residual"], t * H + col)
        lo, hi = AR.reduce_many(c, [("ar1", t, col, live)])[0]
        b0, b1 = bf16_round(lo), bf16_round(hi)
        fx.ptr_store(
            fx.Vector.from_elements(
                [_pair(b0, b1), fx.Int32(0), x0.bitcast(fx.Int32), x1.bitcast(fx.Int32)],
                fx.Int32,
            ),
            bcache + (p * THREADS + tid) * 4,
        )
        q0, q1 = rc0 * x0, rc1 * x1
        sums = [
            b0 * b0 + b1 * b1,
            p0 * p0 * b0 * b0 + p1 * p1 * b1 * b1,
            p0 * b0 * q0 + p1 * b1 * q1,
            q0 * q0 + q1 * q1,
        ]
        _put_stats(c, c["stat1"], j, t, live, sums)
    # CTA-parallel stat1 reduction: only CTAs 0..np_tot-1 poll stat1 (64x less MALL!)
    np_tot = -(-s // WAVES)
    r_bg = rsrc(c["bstat_g"], s * 4 * 4)
    if bid < np_tot:
        tt_r = bid * WAVES + wave
        t_r = fx.min(tt_r, s - 1)
        got = c["poll_masked"](
            [(c["stat1"], (lane * s + t_r) * STAT_SLOTS + r0, 2) for r0 in range(0, 4, 2)]
        )
        st_v = [wave_sum(f32_of(got[v // 2][v % 2])) for v in range(4)]
        r1_w = _rsq(c, st_v[0])
        r2_w = _rsq(
            c,
            r1_w * r1_w * st_v[1] + fx.Float32(2.0) * r1_w * st_v[2] + st_v[3],
        )
        if (lane == 0) & (tt_r < s):
            bo.buffer_store(
                fx.Vector.from_elements(
                    [r1_w, r2_w, fx.Float32(0.0), fx.Float32(0.0)], fx.Float32
                ),
                r_bg,
                tt_r * 4,
                cache_modifier=CM_DEV,
            )
        wait_vmem()
        gpu.barrier()
        if tid == 0:
            c["put"](c["bstat1_rdy"], bid, 1)
    if tid < np_tot:
        c["poll"]([(c["bstat1_rdy"], tid, 1)])
    gpu.barrier()
    # Broadcast `bstat_g` (s * 2 f32 <= 896 B) once into LDS `stats` -> 0 MALL stalls in Pass 2!
    if tid < s:
        _rv1 = fx.Vector(
            bo.buffer_load(
                r_bg, tid * 4, vec_width=2, dtype=T.f32, cache_modifier=CM_DEV
            )
        )
        fx.ptr_store(_rv1[0], c["stats"] + tid * 4)
        fx.ptr_store(_rv1[1], c["stats"] + (tid * 4 + 1))
    lds_barrier()
    fw0, fw1 = _f2(a["ffn_w"], col)
    for p in range_constexpr(np_max):
        tt = t_start + wave + WAVES * p
        t = fx.min(tt, s - 1)
        live = tt < t_end
        r1 = fx.ptr_load(c["stats"] + t * 4)
        r2 = fx.ptr_load(c["stats"] + (t * 4 + 1))
        cv = fx.Vector(
            fx.ptr_load(
                bcache + (p * THREADS + tid) * 4,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        b0, b1 = bf2_f32(cv[0])
        x0, x1 = cv[2].bitcast(fx.Float32), cv[3].bitcast(fx.Float32)
        z0 = bc0 * (b0 * r1 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r1 * pw1) + rc1 * x1
        y0, y1 = bf16_round(z0 * r2 * fw0), bf16_round(z1 * r2 * fw1)
        amax = fx.max(fx.Float32(fmath.absf(y0)), fx.Float32(fmath.absf(y1)))
        for off in range_constexpr(4):
            amax = xred(amax, 1 << off, fx.max)
        code = e8m0(amax)
        h = fp8x2(y0, y1, code)
        word = h | (xshfl(h, 1) << 16)
        c16 = xshfl(code, 16)
        codes = code | (c16 << 8) | (xshfl(code, 32) << 16) | (xshfl(c16, 32) << 24)
        if live:
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(c["res1"]),
                t * H + col,
            )
            bo.buffer_store(
                _pair(y0, y1),
                rsrc(c["xbuf"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )
            if lane % 2 == 0:
                bo.buffer_store(
                    word, rsrc(c["xq"]), (t * H + col) // 4, cache_modifier=CM_DEV
                )
            if lane == 0:
                bo.buffer_store(
                    codes, rsrc(c["xqs"]), t * (H // 128) + j, cache_modifier=CM_DEV
                )
    CP.publish(c, "xqf", bid)


@traced
def stage_ffn_boundary_split(c):
    """128-CTA token-split `stage_ffn_boundary`: CTAs 0..63 own `[0, s0)` and
    CTAs 64..127 own `[s0, s)`. Caches Pass-1 `(ar2, ar3, res1)` in `BLds.bcache`
    so Pass-2 does ZERO `CM_SYS` re-reads and ZERO `res1` re-reads.
    When `c['fused_ar2']` is True, `AR3` already folded
    `bf16(routed + bf16(shared * r3 * shared_scale))` before AG4, so Pass-1 reads
    only `ar3` (50% less `CM_SYS` traffic) and reduces only 4 stats instead of 10."""
    s, tid, bid, lane, wave = c["S"], c["tid"], c["bid"], c["lane"], c["wave"]
    a = c["args"]
    fused_ar2 = c.get("fused_ar2", False)
    s0 = split_s0(s)
    np_max = split_max_passes(s)
    is_hi = bid >= NRED
    j = bid % NRED
    t_start = is_hi.select(fx.Int32(s0), fx.Int32(0))
    t_end = is_hi.select(fx.Int32(s), fx.Int32(s0))
    col = j * COLS + 2 * lane
    if const_expr(not fused_ar2):
        ss0, ss1 = _f2(a["shared_scale"], col)
    pw0, pw1 = _f2(a["post_ffn_w"], col)
    bc0, bc1 = _f2(a["ffn_bc"], col)
    rc0, rc1 = _f2(a["ffn_rc"], col)
    p0, p1 = bc0 * pw0, bc1 * pw1
    pp0, pp1 = p0 * p0, p1 * p1
    bcache = c["bcache"]
    for p in range_constexpr(np_max):
        tt = t_start + wave + WAVES * p
        t = fx.min(tt, s - 1)
        live = tt < t_end
        x0, x1 = _f2(c["res1"], t * H + col)
        q0, q1 = rc0 * x0, rc1 * x1
        if const_expr(fused_ar2):
            b0, b1 = AR.reduce_many(c, [("ar3", t, col, live)])[0]
            b0, b1 = bf16_round(b0), bf16_round(b1)
            fx.ptr_store(
                fx.Vector.from_elements(
                    [
                        _pair(b0, b1),
                        fx.Int32(0),
                        x0.bitcast(fx.Int32),
                        x1.bitcast(fx.Int32),
                    ],
                    fx.Int32,
                ),
                bcache + (p * THREADS + tid) * 4,
            )
            sums = [
                b0 * b0 + b1 * b1,
                pp0 * b0 * b0 + pp1 * b1 * b1,
                p0 * b0 * q0 + p1 * b1 * q1,
                q0 * q0 + q1 * q1,
            ]
        else:
            (s0_v, s1_v), (g0, g1) = AR.reduce_many(
                c, [("ar2", t, col, live), ("ar3", t, col, live)]
            )
            s0_v, s1_v = bf16_round(s0_v), bf16_round(s1_v)
            g0, g1 = bf16_round(g0), bf16_round(g1)
            fx.ptr_store(
                fx.Vector.from_elements(
                    [
                        _pair(s0_v, s1_v),
                        _pair(g0, g1),
                        x0.bitcast(fx.Int32),
                        x1.bitcast(fx.Int32),
                    ],
                    fx.Int32,
                ),
                bcache + (p * THREADS + tid) * 4,
            )
            n0, n1 = s0_v * ss0, s1_v * ss1
            sums = [
                s0_v * s0_v + s1_v * s1_v,
                g0 * g0 + g1 * g1,
                g0 * n0 + g1 * n1,
                n0 * n0 + n1 * n1,
                pp0 * g0 * g0 + pp1 * g1 * g1,
                pp0 * g0 * n0 + pp1 * g1 * n1,
                pp0 * n0 * n0 + pp1 * n1 * n1,
                p0 * q0 * g0 + p1 * q1 * g1,
                p0 * q0 * n0 + p1 * q1 * n1,
                q0 * q0 + q1 * q1,
            ]
        _put_stats(c, c["stat2"], j, t, live, sums)
    # CTA-parallel stat2 reduction: only CTAs 0..np_tot-1 poll stat2 (64x less MALL!)
    np_tot = -(-s // WAVES)
    r_bg = rsrc(c["bstat_g"], s * 4 * 4)
    if bid < np_tot:
        tt_r = bid * WAVES + wave
        t_r = fx.min(tt_r, s - 1)
        if const_expr(fused_ar2):
            got = c["poll_masked"](
                [(c["stat2"], (lane * s + t_r) * STAT_SLOTS + r0, 2) for r0 in range(0, 4, 2)]
            )
            st_v = [wave_sum(f32_of(got[v // 2][v % 2])) for v in range(4)]
            r4_w = _rsq(c, st_v[0])
            r5_w = _rsq(
                c,
                r4_w * r4_w * st_v[1] + fx.Float32(2.0) * r4_w * st_v[2] + st_v[3],
            )
            if (lane == 0) & (tt_r < s):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [r4_w, r5_w, fx.Float32(0.0), fx.Float32(0.0)], fx.Float32
                    ),
                    r_bg,
                    tt_r * 4,
                    cache_modifier=CM_DEV,
                )
        else:
            got = c["poll_masked"](
                [(c["stat2"], (lane * s + t_r) * STAT_SLOTS + r0, 2) for r0 in range(0, 10, 2)]
            )
            st_v = [wave_sum(f32_of(got[v // 2][v % 2])) for v in range(10)]
            r3_w = _rsq(c, st_v[0])
            r4_w = _rsq(
                c,
                st_v[1] + fx.Float32(2.0) * r3_w * st_v[2] + r3_w * r3_w * st_v[3],
            )
            zz_w = (
                r4_w
                * r4_w
                * (st_v[4] + fx.Float32(2.0) * r3_w * st_v[5] + r3_w * r3_w * st_v[6])
                + fx.Float32(2.0) * r4_w * (st_v[7] + r3_w * st_v[8])
                + st_v[9]
            )
            r5_w = _rsq(c, zz_w)
            if (lane == 0) & (tt_r < s):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [r3_w, r4_w, r5_w, fx.Float32(0.0)], fx.Float32
                    ),
                    r_bg,
                    tt_r * 4,
                    cache_modifier=CM_DEV,
                )
        wait_vmem()
        gpu.barrier()
        if tid == 0:
            c["put"](c["bstat2_rdy"], bid, 1)
    if tid < np_tot:
        c["poll"]([(c["bstat2_rdy"], tid, 1)])
    gpu.barrier()
    # Broadcast `bstat_g` (s * 4 f32 <= 1792 B) once into LDS `stats` -> 0 MALL stalls in Pass 2!
    if tid < s:
        if const_expr(fused_ar2):
            _rv2 = fx.Vector(
                bo.buffer_load(
                    r_bg, tid * 4, vec_width=2, dtype=T.f32, cache_modifier=CM_DEV
                )
            )
            fx.ptr_store(_rv2[0], c["stats"] + tid * 4)
            fx.ptr_store(_rv2[1], c["stats"] + (tid * 4 + 1))
        else:
            _rv2 = fx.Vector(
                bo.buffer_load(
                    r_bg, tid * 4, vec_width=4, dtype=T.f32, cache_modifier=CM_DEV
                )
            )
            fx.ptr_store(_rv2, c["stats"] + tid * 4)
    lds_barrier()
    nw0, nw1 = _f2(a["next_w"], col)
    for p in range_constexpr(np_max):
        tt = t_start + wave + WAVES * p
        t = fx.min(tt, s - 1)
        live = tt < t_end
        cv = fx.Vector(
            fx.ptr_load(
                bcache + (p * THREADS + tid) * 4,
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        x0, x1 = cv[2].bitcast(fx.Float32), cv[3].bitcast(fx.Float32)
        if const_expr(fused_ar2):
            r4 = fx.ptr_load(c["stats"] + t * 4)
            r5 = fx.ptr_load(c["stats"] + (t * 4 + 1))
            b0, b1 = bf2_f32(cv[0])
        else:
            r3 = fx.ptr_load(c["stats"] + t * 4)
            r4 = fx.ptr_load(c["stats"] + (t * 4 + 1))
            r5 = fx.ptr_load(c["stats"] + (t * 4 + 2))
            s0_v, s1_v = bf2_f32(cv[0])
            g0, g1 = bf2_f32(cv[1])
            b0 = bf16_round(g0 + bf16_round(s0_v * r3 * ss0))
            b1 = bf16_round(g1 + bf16_round(s1_v * r3 * ss1))
        z0 = bc0 * (b0 * r4 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r4 * pw1) + rc1 * x1
        if live:
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(a["res_out"]),
                t * H + col,
            )
            bo.buffer_store(
                _pair(z0 * r5 * nw0, z1 * r5 * nw1),
                rsrc(a["out"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )


# ---------------------------------------------------------------- after the FFN
@traced
def stage_ffn_boundary(c, j):
    """Columns 128 j .. (module docstring): AR2 -> shared S, AR3 -> routed R;
    one hand-off of the row sums that give all three norms. With Sn = S
    shared_scale, the branch is R + r3 Sn, P = bc2 pw2, Q = rc2 RES1 and the
    residual z = r4 P (R + r3 Sn) + Q, so sum S^2, the branch's and z's sums
    of squares expand into sums known before r3 and r4 (the bf16 roundings of
    the shared term and the branch left out of the norms' sums). z ->
    `res_out`; the next input bf16(z r5 next_w) -> `out`."""
    s, tid, lane = c["S"], c["tid"], c["lane"]
    a = c["args"]
    np_ = token_passes(s)
    col = j * COLS + 2 * lane
    ss0, ss1 = _f2(a["shared_scale"], col)
    pw0, pw1 = _f2(a["post_ffn_w"], col)
    bc0, bc1 = _f2(a["ffn_bc"], col)
    rc0, rc1 = _f2(a["ffn_rc"], col)
    p0, p1 = bc0 * pw0, bc1 * pw1
    stream_pcie = c.get("pcie_ar", False) and np_ > 2
    vals = []
    if const_expr(not stream_pcie):
        got = _reduce_passes(c, ("ar2", "ar3"), col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        x0, x1 = _f2(c["res1"], t * H + col)
        if const_expr(stream_pcie):
            (s0, s1), (g0, g1) = AR.reduce_many(
                c, [("ar2", t, col, tt < s), ("ar3", t, col, tt < s)]
            )
        else:
            (s0, s1), (g0, g1) = got[p]
        s0, s1, g0, g1 = bf16_round(s0), bf16_round(s1), bf16_round(g0), bf16_round(g1)
        n0, n1 = s0 * ss0, s1 * ss1
        q0, q1 = rc0 * x0, rc1 * x1
        if const_expr(not stream_pcie):
            vals.append((s0, s1, g0, g1, x0, x1))
        pp0, pp1 = p0 * p0, p1 * p1
        sums = [s0 * s0 + s1 * s1, g0 * g0 + g1 * g1, g0 * n0 + g1 * n1,
                n0 * n0 + n1 * n1, pp0 * g0 * g0 + pp1 * g1 * g1,
                pp0 * g0 * n0 + pp1 * g1 * n1, pp0 * n0 * n0 + pp1 * n1 * n1,
                p0 * q0 * g0 + p1 * q1 * g1, p0 * q0 * n0 + p1 * q1 * n1,
                q0 * q0 + q1 * q1]  # fmt: skip
        if const_expr(folds(c)):
            _stage_stats(c, t, tt < s, sums)
        else:
            _put_stats(c, c["stat2"], j, t, tt < s, sums)
    if const_expr(folds(c)):
        push_stats(c, "st2", j, 10)
    load_stats(c, c["peer"]["st2_own"] if folds(c) else c["stat2"], 10)
    nw0, nw1 = _f2(a["next_w"], col)
    for p in range_constexpr(np_):
        tt = tid // 64 + WAVES * p
        t = fx.min(tt, s - 1)
        r3 = _rsq(c, _stat(c, t, 0))
        r4 = _rsq(
            c,
            _stat(c, t, 1)
            + fx.Float32(2.0) * r3 * _stat(c, t, 2)
            + r3 * r3 * _stat(c, t, 3),
        )
        zz = (
            r4
            * r4
            * (
                _stat(c, t, 4)
                + fx.Float32(2.0) * r3 * _stat(c, t, 5)
                + r3 * r3 * _stat(c, t, 6)
            )
            + fx.Float32(2.0) * r4 * (_stat(c, t, 7) + r3 * _stat(c, t, 8))
            + _stat(c, t, 9)
        )
        r5 = _rsq(c, zz)
        if const_expr(stream_pcie):
            (s0, s1), (g0, g1) = AR.reduce_many(
                c, [("ar2", t, col, tt < s), ("ar3", t, col, tt < s)]
            )
            s0, s1 = bf16_round(s0), bf16_round(s1)
            g0, g1 = bf16_round(g0), bf16_round(g1)
            x0, x1 = _f2(c["res1"], t * H + col)
        else:
            s0, s1, g0, g1, x0, x1 = vals[p]
        b0 = bf16_round(g0 + bf16_round(s0 * r3 * ss0))
        b1 = bf16_round(g1 + bf16_round(s1 * r3 * ss1))
        z0 = bc0 * (b0 * r4 * pw0) + rc0 * x0
        z1 = bc1 * (b1 * r4 * pw1) + rc1 * x1
        if tt < s:
            bo.buffer_store(
                fx.Vector.from_elements([z0, z1], fx.Float32),
                rsrc(a["res_out"]),
                t * H + col,
            )
            # device scope: the attention front's tasks read it (`stages.front`)
            bo.buffer_store(
                _pair(z0 * r5 * nw0, z1 * r5 * nw1),
                rsrc(a["out"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )
