# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The router and the route: the 256 fp32 logits (bf16 x . bf16 gate_kernel,
fp32 accumulation, K split 4), then on every CTA the sigmoid top-8 with the
score correction bias (the biased score picks, the unbiased scores weigh,
renormalized and scaled by the routed scaling factor) and the union U of this
rank's picked experts. Every rank computes the same logits from the same x,
so every rank routes alike."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS, WAVES, block_excl_scan, row_sum
from vllm.models.ergo.amd.mono.common.ops import popcount, wait_vmem
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    ballot,
    butterfly,
    ld,
    lds_barrier,
    readlane,
    rsrc,
    sched_barrier,
    sigmoid,
    traced,
    uniform,
    wave_max,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import gemv

E, TOPK = L.EXPERTS, L.TOPK
H, ROWS = L.HIDDEN, L.ROWS
R_PARTS = 4
R_K = H // R_PARTS
R_TASKS = E // ROWS * R_PARTS  # 64
NEG = -3.0e38


def router_loads(c, task):
    """Router task (row group i, K part q): this wave's gate rows."""
    i, q = task // R_PARTS, task % R_PARTS
    return gemv.loads(
        c["lane"], c["wave"], c["args"]["w_gate"], i * ROWS, R_K,
        nt=c.get("weight_nt", True), ldk=H, k0=q * R_K,
    )


@traced
def stage_router(c, task, ops):
    """Router task (i, q) on x's K part q (XBUF, device scope): parts q > 0
    put fp32 partials to RPART; part 0 adds them in part order -> RLOG."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    i, q = task // R_PARTS, task % R_PARTS
    if const_expr(c.get("y_pick", False)):
        xrow = R_K + gemv.LDS_PAD
        xl = c["xq_lds"]
        t_chunk = 32  # 32 * 2056 * 2 = 131,584 B <= 135,424 B (xq_lds)
        for t0 in range_constexpr(0, s, t_chunk):
            c_cnt = min(t_chunk, s - t0)
            gemv.rows_to_lds(
                tid,
                c["xbuf"],
                R_K,
                c_cnt,
                xl,
                xrow,
                cm=CM_DEV,
                ldk=H,
                k0=q * R_K,
                t0=t0,
                nbytes=s * H * 2,
                batch=4,
                lds_only=True,
            )
            for sub_t in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
                acc = gemv.mfmas(
                    lane,
                    wave,
                    xl + (sub_t * L.TILE_M * xrow) // 2,
                    xrow,
                    R_K,
                    t_cnt,
                    ops,
                )
                fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
                lds_barrier()
                if q > 0:  # noqa: SIM102
                    if tid < ROWS * t_cnt:
                        r, ti = tid % ROWS, tid // ROWS
                        t = t0 + sub_t * L.TILE_M + ti
                        c["put"](
                            c["rpart"],
                            ((i * R_PARTS + q) * s + t) * ROWS + r,
                            row_sum(red, r, ti),
                        )
                if q == 0:  # noqa: SIM102
                    if tid < ROWS * t_cnt:
                        r, ti = tid % ROWS, tid // ROWS
                        t = t0 + sub_t * L.TILE_M + ti
                        got = c["poll"](
                            [
                                (c["rpart"], ((i * R_PARTS + qq) * s + t) * ROWS + r, 1)
                                for qq in range(1, R_PARTS)
                            ]
                        )
                        v = row_sum(red, r, ti)
                        for qq in range_constexpr(R_PARTS - 1):
                            v = v + got[qq][0].bitcast(fx.Float32)
                        c["put"](c["rlog"], t * E + i * ROWS + r, v)
                lds_barrier()
        return
    accs = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, q * R_K, R_K, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if q > 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                c["put"](
                    c["rpart"],
                    ((i * R_PARTS + q) * s + t) * ROWS + r,
                    row_sum(red, r, ti),
                )
        if q == 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                got = c["poll"](
                    [
                        (c["rpart"], ((i * R_PARTS + qq) * s + t) * ROWS + r, 1)
                        for qq in range(1, R_PARTS)
                    ]
                )
                v = row_sum(red, r, ti)
                for qq in range_constexpr(R_PARTS - 1):
                    v = v + got[qq][0].bitcast(fx.Float32)
                c["put"](c["rlog"], t * E + i * ROWS + r, v)
        gpu.barrier()


@traced
def stage_router_split128(c, ops, s0):
    """128-CTA token-split router for `split_b`: CTAs 0..63 compute `[0, s0)` and
    CTAs 64..127 compute `[s0, s)` in parallel (2x faster router -> cuts rtU_c0
    and c64 start latency in half!)."""
    s, tid, bid, lane, wave, red = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["red"],
    )
    is_hi = bid >= L.NRED
    task = bid % L.NRED
    i, q = task // R_PARTS, task % R_PARTS
    t_start = is_hi.select(fx.Int32(s0), fx.Int32(0))
    t_end = is_hi.select(fx.Int32(s), fx.Int32(s0))
    max_n = max(s0, s - s0)
    xrow = R_K + gemv.LDS_PAD
    xl = c["xq_lds"]
    t_chunk = 32
    sched_barrier()
    for t_off in range_constexpr(0, max_n, t_chunk):
        c_cnt = min(t_chunk, max_n - t_off)
        gemv.rows_to_lds(
            tid,
            c["xbuf"],
            R_K,
            c_cnt,
            xl,
            xrow,
            cm=CM_DEV,
            ldk=H,
            k0=q * R_K,
            t0=t_start + t_off,
            nbytes=s * H * 2,
            batch=4,
            lds_only=True,
            max_t=s,
        )
        for sub_t in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
            t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
            acc = gemv.mfmas(
                lane,
                wave,
                xl + (sub_t * L.TILE_M * xrow) // 2,
                xrow,
                R_K,
                t_cnt,
                ops,
            )
            fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
            lds_barrier()
            if q > 0:  # noqa: SIM102
                if tid < ROWS * t_cnt:
                    r, ti = tid % ROWS, tid // ROWS
                    t = t_start + t_off + sub_t * L.TILE_M + ti
                    if t < t_end:
                        c["put"](
                            c["rpart"],
                            ((i * R_PARTS + q) * s + t) * ROWS + r,
                            row_sum(red, r, ti),
                        )
            if q == 0:  # noqa: SIM102
                if tid < ROWS * t_cnt:
                    r, ti = tid % ROWS, tid // ROWS
                    t = t_start + t_off + sub_t * L.TILE_M + ti
                    if t < t_end:
                        got = c["poll"](
                            [
                                (c["rpart"], ((i * R_PARTS + qq) * s + t) * ROWS + r, 1)
                                for qq in range(1, R_PARTS)
                            ]
                        )
                        v = row_sum(red, r, ti)
                        for qq in range_constexpr(R_PARTS - 1):
                            v = v + got[qq][0].bitcast(fx.Float32)
                        c["put"](c["rlog"], t * E + i * ROWS + r, v)
            lds_barrier()


def _cttz64(v):
    return fx.Int32(
        fx.Int64(
            llvm.call_intrinsic(
                T.i64,
                "llvm.cttz.i64",
                [fx.Int64(v).ir_value(), fx.Boolean(True).ir_value()],
                [],
                [],
            )
        )
    )


def _better(a, b):
    """Candidate a = (score, expert, weight) ahead of b: the higher score,
    the lower expert on a tie."""
    return (a[0] > b[0]) | ((a[0] == b[0]) & (a[1] < b[1]))


def _sorted4(cands):
    """A lane's candidates best first (`_better`), a 4-input network."""
    cs = list(cands)

    def cx(i, j):
        sw = _better(cs[j], cs[i])
        a, b = cs[i], cs[j]
        cs[i] = tuple(sw.select(y, x) for x, y in zip(a, b))
        cs[j] = tuple(sw.select(x, y) for x, y in zip(a, b))

    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        cx(i, j)
    return cs


@traced
def _top8_round(lane, cs):
    """One top-8 round on a token's lane-sorted candidates `cs`: the wave's
    best head (one wave max; the lowest expert among tied heads only when
    the max is tied) -> (expert, weight); the winning lane pops its head."""
    h, he, hw = cs[0]
    m = wave_max(h)
    ball = ballot(h == m)
    e = readlane(he, _cttz64(ball))
    if (ball & (ball - 1)) != 0:
        e = uniform(
            butterfly((h == m).select(he, fx.Int32(E)), (32, 16, 8, 4, 2, 1), fx.min)
        )
    g = readlane(hw, e % 64)
    pop = lane == e % 64
    nxt = cs[1:] + [(fx.Float32(NEG), fx.Int32(E), fx.Float32(0.0))]
    new = [tuple(pop.select(y, x) for x, y in zip(a, b)) for a, b in zip(cs, nxt)]
    return e, g, new


@traced
def local_route(c):
    """Every CTA routes the step's tokens itself: the top-8 of the biased
    scores (the higher score first, the lower expert on a tie) -> LDS route
    (`rt["route"]`: token t's experts at 2 TOPK t, its weights after them).
    Each lane sorts its 4 candidates once, a round is one wave max and a
    ballot; a wave's tokens (ceil(s / WAVES)) are polled together and their
    rounds interleaved."""
    s, lane, wave, rt = c["S"], c["lane"], c["wave"], c["rt"]
    per = E // 64
    bias = [ld(c["args"]["router_bias"], lane + 64 * i, fx.Float32) for i in range(per)]
    np_ = -(-s // WAVES)
    # Process 1 pass at a time when np_ > 2 (S > 16) to bound live VGPRs in `css`
    # (~12 VGPRs/pass); keep 2-pass interleaving for S <= 16.
    chunk = np_ if np_ <= 2 else 1
    for p0 in range_constexpr(0, np_, chunk):
        cnt = min(chunk, np_ - p0)
        tts = [wave + WAVES * (p0 + q) for q in range(cnt)]
        ts = [fx.min(tt, s - 1) for tt in tts]
        got = c["poll"](
            [(c["rlog"], t * E + lane + 64 * i, 1) for t in ts for i in range(per)]
        )
        css = []
        for q in range_constexpr(cnt):
            cands = []
            for i in range_constexpr(per):
                g = sigmoid(got[q * per + i][0].bitcast(fx.Float32))
                sc = g + bias[i]
                # a NaN score ranks below every real one, so the picks are valid
                # experts in the tie order and every expert hand-off completes
                sc = (sc == sc).select(sc, fx.Float32(NEG))
                cands.append((sc, fx.Int32(lane + 64 * i), g))
            css.append(_sorted4(cands))
        mine_e = [fx.Int32(0) for _ in range(cnt)]
        mine_w = [fx.Float32(0.0) for _ in range(cnt)]
        total = [fx.Float32(0.0) for _ in range(cnt)]
        for j in range_constexpr(TOPK):
            for q in range_constexpr(cnt):
                e, g, css[q] = _top8_round(lane, css[q])
                total[q] = total[q] + g
                sel = lane == j
                mine_e[q] = sel.select(e, mine_e[q])
                mine_w[q] = sel.select(g, mine_w[q])
        for q in range_constexpr(cnt):
            w = mine_w[q] / total[q] * fx.Float32(L.ROUTED_SCALE)
            if (lane < TOPK) & (tts[q] < s):
                fx.ptr_store(mine_e[q], rt["route"] + (ts[q] * 2 * TOPK + lane))
                fx.ptr_store(
                    w.bitcast(fx.Int32),
                    rt["route"] + (ts[q] * 2 * TOPK + TOPK + lane),
                )
    gpu.barrier()


@traced
def local_route_parallel(c):
    """CTA-parallel routing for S > 16 (`y_pick`): CTAs `0 .. np_-1` each route
    1 pass (8 tokens = 1 token/wave) from `rlog` -> `route_g` (7 KiB at S=112),
    signal `route_rdy[bid]`, and ALL CTAs load `route_g` -> LDS `rt["route"]`
    in a single coalesced `dwordx4` load (128x less `rlog` MALL traffic!)."""
    s, tid, bid, lane, wave, rt = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["rt"],
    )
    per = E // 64
    np_ = -(-s // WAVES)
    r_rg = rsrc(c["route_g"], s * 2 * TOPK * 4)
    if bid < np_:
        bias = [
            ld(c["args"]["router_bias"], lane + 64 * i, fx.Float32) for i in range(per)
        ]
        tt = bid * WAVES + wave
        t = fx.min(tt, s - 1)
        got = c["poll"]([(c["rlog"], t * E + lane + 64 * i, 1) for i in range(per)])
        cands = []
        for i in range_constexpr(per):
            g = sigmoid(got[i][0].bitcast(fx.Float32))
            sc = g + bias[i]
            sc = (sc == sc).select(sc, fx.Float32(NEG))
            cands.append((sc, fx.Int32(lane + 64 * i), g))
        cs = _sorted4(cands)
        mine_e = fx.Int32(0)
        mine_w = fx.Float32(0.0)
        total = fx.Float32(0.0)
        for j in range_constexpr(TOPK):
            e, g, cs = _top8_round(lane, cs)
            total = total + g
            sel = lane == j
            mine_e = sel.select(e, mine_e)
            mine_w = sel.select(g, mine_w)
        w = mine_w / total * fx.Float32(L.ROUTED_SCALE)
        if (lane < TOPK) & (tt < s):
            bo.buffer_store(mine_e, r_rg, tt * 2 * TOPK + lane, cache_modifier=CM_DEV)
            bo.buffer_store(
                w.bitcast(fx.Int32),
                r_rg,
                tt * 2 * TOPK + TOPK + lane,
                cache_modifier=CM_DEV,
            )
        wait_vmem()
        gpu.barrier()
        if tid == 0:
            c["put"](c["route_rdy"], bid, 1)
    if tid < np_:
        c["poll"]([(c["route_rdy"], tid, 1)])
    gpu.barrier()
    n4 = s * (2 * TOPK) // 4
    for i in range_constexpr((n4 + THREADS - 1) // THREADS):
        e = tid + THREADS * i
        if e < n4:
            v = fx.Vector(
                bo.buffer_load(
                    r_rg, e * 4, vec_width=4, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
            fx.ptr_store(v, rt["route"] + e * 4)
    gpu.barrier()


def kof_load(rt, idx):
    """Load signed int8 `kof[idx]` as Int32 (-1 or 0..TOPK-1)."""
    return fx.ptr_load(rt["kof"] + idx).to(fx.Int32)


def kof_store(rt, idx, val):
    """Store Int32 `val` (-1 or 0..TOPK-1) into int8 `kof[idx]`."""
    fx.ptr_store(fx.Int32(val).to(fx.Int8), rt["kof"] + idx)


@traced
def load_union(c, tpx=False):
    """The LDS route -> U, the union of this rank's picked experts in expert
    order: `expert[slot]` (local id), `kof[slot][t]` (token t's pick index of
    that expert, -1 if none). Returns |U|. `tpx`: the union of every picked
    expert (global ids)."""
    s, tid, lane, wave, rt, local, sp = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["rt"],
        c["local"],
        c["s_pad"],
    )
    off = c["rank"] * local
    slots = local
    if const_expr(tpx):
        local, off, slots = E, 0, min(E, s * TOPK)
    for i in range_constexpr((slots * sp + THREADS - 1) // THREADS):
        j = tid + THREADS * i
        if j < slots * sp:
            kof_store(rt, j, -1)
    if tid < local:
        fx.ptr_store(fx.Int32(0), rt["flag"] + tid)
    gpu.barrier()
    for i in range_constexpr(-(-(s * TOPK) // THREADS)):
        j = tid + THREADS * i
        if j < s * TOPK:
            le = fx.ptr_load(rt["route"] + ((j // TOPK) * 2 * TOPK + j % TOPK)) - off
            if (le >= 0) & (le < local):
                fx.ptr_store(fx.Int32(1), rt["flag"] + le)
    gpu.barrier()
    f = fx.Int32(0)
    if tid < local:
        f = fx.ptr_load(rt["flag"] + tid)
    slot, tot = block_excl_scan(f, lane, wave, rt["scan"])
    gpu.barrier()
    if (tid < local) & (f == 1):
        fx.ptr_store(slot, rt["flag"] + tid)
        fx.ptr_store(fx.Int32(tid), rt["expert"] + slot)
    gpu.barrier()
    for i in range_constexpr(-(-(s * TOPK) // THREADS)):
        j = tid + THREADS * i
        if j < s * TOPK:
            t, k = j // TOPK, j % TOPK
            le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - off
            if (le >= 0) & (le < local):
                sl = fx.ptr_load(rt["flag"] + le)
                kof_store(rt, sl * sp + t, k)
    gpu.barrier()
    return uniform(tot)


def max_ut_tiles(s: int, local: int = L.LOCAL) -> int:
    """Upper bound on compacted 16-token expert tiles across `local` experts."""
    return local + (s * TOPK) // L.TILE_M + 1


@traced
def load_union_compact(c):
    """Compacted per-expert token routing for `y_pick=True` (S > 16): packs
    every local expert's active picks `(t * TOPK + k)` contiguously into
    `u_pick` and builds 16-token compacted tiles `(ut_u, ut_base, ut_cnt)`.
    Returns `(nu, n_ut)` (wave-uniform Int32)."""
    s, tid, lane, wave, rt, local = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["rt"],
        c["local"],
    )
    if tid < local:
        fx.ptr_store(fx.Int32(0), rt["flag"] + tid)
    lds_barrier()

    # All 512 threads participate (2x faster!): waves 0..3 scan first half,
    # waves 4..7 scan second half and hand off via idle `red` (3 KiB).
    red = c["red"]
    half = tid // (local * TOPK)
    sub = tid % (local * TOPK)
    le = sub // TOPK
    k = sub % TOPK
    gid = c["rank"] * local + le
    cnt_k = fx.Int32(0)
    m0 = fx.Int64(0)
    m1 = fx.Int64(0)
    if const_expr(s > 64):
        if half == 0:
            t = fx.Int32(0)
            while t < 64:
                if fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) == gid:
                    cnt_k = cnt_k + 1
                    m0 = m0 | (fx.Int64(1) << fx.Int64(t))
                t = t + 1
        else:
            t = fx.Int32(64)
            while t < s:
                if fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) == gid:
                    cnt_k = cnt_k + 1
                    m1 = m1 | (fx.Int64(1) << fx.Int64(t - 64))
                t = t + 1
            fx.ptr_store(cnt_k.bitcast(fx.Float32), red + sub)
            fx.ptr_store(fx.Int32(m1).bitcast(fx.Float32), red + (256 + sub))
            fx.ptr_store(fx.Int32(m1 >> 32).bitcast(fx.Float32), red + (512 + sub))
        lds_barrier()
        if half == 0:
            cnt1 = fx.ptr_load(red + sub).bitcast(fx.Int32)
            lo1 = fx.ptr_load(red + (256 + sub)).bitcast(fx.Int32)
            hi1 = fx.ptr_load(red + (512 + sub)).bitcast(fx.Int32)
            cnt_k = cnt_k + cnt1
            m1 = (fx.Int64(hi1) << fx.Int64(32)) | fx.Int64(fx.Uint32(lo1))
    else:
        mid = s // 2
        if half == 0:
            t = fx.Int32(0)
            while t < mid:
                if fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) == gid:
                    cnt_k = cnt_k + 1
                    m0 = m0 | (fx.Int64(1) << fx.Int64(t))
                t = t + 1
        else:
            t = fx.Int32(mid)
            while t < s:
                if fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) == gid:
                    cnt_k = cnt_k + 1
                    m0 = m0 | (fx.Int64(1) << fx.Int64(t))
                t = t + 1
            fx.ptr_store(cnt_k.bitcast(fx.Float32), red + sub)
            fx.ptr_store(fx.Int32(m0).bitcast(fx.Float32), red + (256 + sub))
            fx.ptr_store(fx.Int32(m0 >> 32).bitcast(fx.Float32), red + (512 + sub))
        lds_barrier()
        if half == 0:
            cnt1 = fx.ptr_load(red + sub).bitcast(fx.Int32)
            lo1 = fx.ptr_load(red + (256 + sub)).bitcast(fx.Int32)
            hi1 = fx.ptr_load(red + (512 + sub)).bitcast(fx.Int32)
            cnt_k = cnt_k + cnt1
            m0 = m0 | ((fx.Int64(hi1) << fx.Int64(32)) | fx.Int64(fx.Uint32(lo1)))

    # 8-lane exclusive prefix sum & total across k = 0..7 within the same wave
    inc = cnt_k
    blk = cnt_k
    for off in range_constexpr(3):
        sh = 1 << off
        o = xshfl(blk, sh)
        inc = inc + ((k & sh) != 0).select(o, fx.Int32(0))
        blk = blk + o
    k_off = inc - cnt_k
    if (tid < local * TOPK) & (k == 0):
        fx.ptr_store(blk, rt["flag"] + le)
    lds_barrier()

    c_le = fx.Int32(0)
    if tid < local:
        c_le = fx.ptr_load(rt["flag"] + tid)
    act = (c_le > 0).select(fx.Int32(1), fx.Int32(0))
    u_slot, nu = block_excl_scan(act, lane, wave, rt["scan"])
    p_off, tot_picks = block_excl_scan(c_le, lane, wave, rt["scan"])
    if const_expr(s > 56):
        # 32-token compacted tiles ordered HOT (>16 picks) FIRST, then COLD (<=16)
        ut_tile = 2 * L.TILE_M
        n_t_le = (c_le + fx.Int32(ut_tile - 1)) // fx.Int32(ut_tile)
        n_hot_le = (c_le + fx.Int32(L.TILE_M - 1)) // fx.Int32(ut_tile)
        n_cold_le = n_t_le - n_hot_le
        hot_off, n_hot_tot = block_excl_scan(n_hot_le, lane, wave, rt["scan"])
        cold_off, n_cold_tot = block_excl_scan(n_cold_le, lane, wave, rt["scan"])
        n_ut = n_hot_tot + n_cold_tot
        lds_barrier()
        if (tid < local) & (act == 1):
            fx.ptr_store(fx.Int32(tid), rt["expert"] + u_slot)
            fx.ptr_store(p_off, rt["u_off"] + u_slot)
            fx.ptr_store(p_off, rt["flag"] + tid)
            lt = fx.Int32(0)
            while lt < n_t_le:
                rem = fx.min(fx.Int32(ut_tile), c_le - lt * ut_tile)
                dst_ut = (lt < n_hot_le).select(hot_off + lt, n_hot_tot + cold_off)
                fx.ptr_store(u_slot, rt["ut_u"] + dst_ut)
                fx.ptr_store(p_off + lt * ut_tile, rt["ut_base"] + dst_ut)
                fx.ptr_store(rem, rt["ut_cnt"] + dst_ut)
                lt = lt + 1
    else:
        ut_tile = L.TILE_M  # 16-token pure-LDS ug tiles at S <= 56 (0 hot experts!)
        n_t_le = (c_le + fx.Int32(ut_tile - 1)) // fx.Int32(ut_tile)
        t_off, n_ut = block_excl_scan(n_t_le, lane, wave, rt["scan"])
        n_hot_tot = fx.Int32(0)
        lds_barrier()
        if (tid < local) & (act == 1):
            fx.ptr_store(fx.Int32(tid), rt["expert"] + u_slot)
            fx.ptr_store(p_off, rt["u_off"] + u_slot)
            fx.ptr_store(p_off, rt["flag"] + tid)
            lt = fx.Int32(0)
            while lt < n_t_le:
                rem = fx.min(fx.Int32(ut_tile), c_le - lt * ut_tile)
                fx.ptr_store(u_slot, rt["ut_u"] + (t_off + lt))
                fx.ptr_store(p_off + lt * ut_tile, rt["ut_base"] + (t_off + lt))
                fx.ptr_store(rem, rt["ut_cnt"] + (t_off + lt))
                lt = lt + 1
    if tid == 0:
        fx.ptr_store(tot_picks, rt["u_off"] + nu)
        if n_ut == 0:
            fx.ptr_store(fx.Int32(0), rt["ut_u"])
    lds_barrier()

    if (tid < local * TOPK) & (cnt_k > 0):
        dst = fx.ptr_load(rt["flag"] + le) + k_off
        while m0 != fx.Int64(0):
            t_b = _cttz64(m0)
            fx.ptr_store(t_b * TOPK + k, rt["u_pick"] + dst)
            dst = dst + 1
            m0 = m0 & (m0 - fx.Int64(1))
        while m1 != fx.Int64(0):
            t_b = fx.Int32(64) + _cttz64(m1)
            fx.ptr_store(t_b * TOPK + k, rt["u_pick"] + dst)
            dst = dst + 1
            m1 = m1 & (m1 - fx.Int64(1))
    lds_barrier()
    return uniform(nu), uniform(n_ut), uniform(n_hot_tot)


def pick_weight(c, t, k):
    """Route (t, k)'s weight from the LDS route."""
    return fx.ptr_load(c["rt"]["route"] + (t * 2 * TOPK + TOPK + k)).bitcast(fx.Float32)


def sched_max_ut(s: int, local: int = L.LOCAL, m_tile: int = 64) -> int:
    """Upper bound (4-aligned) on compacted `m_tile`-token expert tiles."""
    raw = local + (s * TOPK) // m_tile + 1
    return ((raw + 3) // 4) * 4


def sched_offsets(s: int, local: int = L.LOCAL, m_tile: int = 64) -> dict:
    """Word (i32) offsets inside global `sched_g` for Split-Mono `HA -> HM`."""
    mut = sched_max_ut(s, local, m_tile)
    off_expert = 4
    off_u_off = off_expert + local
    off_ut_u = ((off_u_off + local + 1 + 3) // 4) * 4
    off_ut_base = off_ut_u + mut
    off_ut_cnt = off_ut_base + mut
    off_u_pick = off_ut_cnt + mut
    total_words = ((off_u_pick + s * TOPK + 3) // 4) * 4
    return {
        "max_ut": mut,
        "expert": off_expert,
        "u_off": off_u_off,
        "ut_u": off_ut_u,
        "ut_base": off_ut_base,
        "ut_cnt": off_ut_cnt,
        "u_pick": off_u_pick,
        "total_words": total_words,
    }


@traced
def build_expert_schedule_global(c, m_tile: int = 64):
    """Unlimited-S `ExpertSchedule` (LDS `atomic_or` + `ctpop`, supports S > 128
    up to S=224+) built on CTA 0 in `HA` and written to `c["sched_g"]` (`CM_DEV`)
    for `HM` to broadcast in < 1 us. Also zeroes `ug_ctr` and `ready_g`."""
    s, tid, lane, wave, rt, local = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["rt"],
        c["local"],
    )
    so = sched_offsets(s, local, m_tile)
    mut = so["max_ut"]
    mask_words = (s + 31) // 32
    n_mask = local * mask_words
    for r in range_constexpr((n_mask + THREADS - 1) // THREADS):
        idx = tid + THREADS * r
        if idx < n_mask:
            fx.ptr_store(fx.Int32(0), rt["mask"] + idx)
    # Zero `ug_ctr` (32 i32s) and `ready_g` (`mut` cache-line slots = `mut * 64` i32s)
    if tid < 32:
        bo.buffer_store(fx.Int32(0), rsrc(c["ug_ctr"]), tid, cache_modifier=CM_DEV)
    r_rdy = rsrc(c["ready_g"])
    for r in range_constexpr((mut + THREADS - 1) // THREADS):
        idx = tid + THREADS * r
        if idx < mut:
            bo.buffer_store(fx.Int32(0), r_rdy, idx * 64, cache_modifier=CM_DEV)
    lds_barrier()

    off = c["rank"] * local
    npk = s * TOPK
    for r in range_constexpr((npk + THREADS - 1) // THREADS):
        j = tid + THREADS * r
        if j < npk:
            t, k = j // TOPK, j % TOPK
            le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - off
            if (le >= 0) & (le < local):
                fx.llvm.atomic_or(
                    rt["mask"] + (le * mask_words + t // 32),
                    fx.Int32(1) << (t % 32),
                    syncscope="workgroup",
                )
    lds_barrier()

    c_le = fx.Int32(0)
    if tid < local:
        for w in range_constexpr(mask_words):
            c_le = c_le + popcount(fx.ptr_load(rt["mask"] + (tid * mask_words + w)))
    act = (c_le > 0).select(fx.Int32(1), fx.Int32(0))
    u_slot, nu = block_excl_scan(act, lane, wave, rt["scan"])
    p_off, tot_picks = block_excl_scan(c_le, lane, wave, rt["scan"])
    n_t_le = (c_le + fx.Int32(m_tile - 1)) // fx.Int32(m_tile)
    n_hot_le = (c_le > fx.Int32(L.TILE_M)).select(n_t_le, fx.Int32(0))
    n_cold_le = n_t_le - n_hot_le
    hot_off, n_hot_tot = block_excl_scan(n_hot_le, lane, wave, rt["scan"])
    cold_off, n_cold_tot = block_excl_scan(n_cold_le, lane, wave, rt["scan"])
    n_ut = n_hot_tot + n_cold_tot
    lds_barrier()

    r_sg = rsrc(c["sched_g"], so["total_words"] * 4)
    if (tid < local) & (act == 1):
        fx.ptr_store(p_off, rt["flag"] + tid)
        bo.buffer_store(fx.Int32(tid), r_sg, so["expert"] + u_slot, cache_modifier=CM_DEV)
        bo.buffer_store(p_off, r_sg, so["u_off"] + u_slot, cache_modifier=CM_DEV)
        base_ut = (c_le > fx.Int32(L.TILE_M)).select(hot_off, n_hot_tot + cold_off)
        lt = fx.Int32(0)
        while lt < n_t_le:
            rem = fx.min(fx.Int32(m_tile), c_le - lt * m_tile)
            dst_ut = base_ut + lt
            bo.buffer_store(u_slot, r_sg, so["ut_u"] + dst_ut, cache_modifier=CM_DEV)
            bo.buffer_store(
                p_off + lt * m_tile, r_sg, so["ut_base"] + dst_ut, cache_modifier=CM_DEV
            )
            bo.buffer_store(rem, r_sg, so["ut_cnt"] + dst_ut, cache_modifier=CM_DEV)
            lt = lt + 1
    if tid == 0:
        bo.buffer_store(nu, r_sg, 0, cache_modifier=CM_DEV)
        bo.buffer_store(n_ut, r_sg, 1, cache_modifier=CM_DEV)
        bo.buffer_store(tot_picks, r_sg, 2, cache_modifier=CM_DEV)
        bo.buffer_store(n_hot_tot, r_sg, 3, cache_modifier=CM_DEV)
        bo.buffer_store(tot_picks, r_sg, so["u_off"] + nu, cache_modifier=CM_DEV)
        if n_ut == 0:
            bo.buffer_store(fx.Int32(0), r_sg, so["expert"], cache_modifier=CM_DEV)
            bo.buffer_store(fx.Int32(0), r_sg, so["ut_u"], cache_modifier=CM_DEV)
            bo.buffer_store(fx.Int32(0), r_sg, so["ut_base"], cache_modifier=CM_DEV)
            bo.buffer_store(fx.Int32(0), r_sg, so["ut_cnt"], cache_modifier=CM_DEV)
    lds_barrier()

    for r in range_constexpr((npk + THREADS - 1) // THREADS):
        j = tid + THREADS * r
        if j < npk:
            t, k = j // TOPK, j % TOPK
            le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - off
            if (le >= 0) & (le < local):
                tw = t // 32
                tb = t % 32
                low_m = (fx.Int32(1) << tb) - fx.Int32(1)
                pos = fx.Int32(0)
                for w in range_constexpr(mask_words):
                    mw = fx.ptr_load(rt["mask"] + (le * mask_words + w))
                    bits = (tw > w).select(mw, (tw == w).select(mw & low_m, fx.Int32(0)))
                    pos = pos + popcount(bits)
                dst = fx.ptr_load(rt["flag"] + le) + pos
                bo.buffer_store(
                    fx.Int32(j), r_sg, so["u_pick"] + dst, cache_modifier=CM_DEV
                )
    lds_barrier()
