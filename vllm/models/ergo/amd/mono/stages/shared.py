# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP-sharded shared expert: `up` (this rank's 1024 rows, K 8192 in two
halves) -> bf16, relu2 in fp32 -> bf16 HS, then `down` (8192 rows, K 1024)
-> bf16 partial -> every rank's AR2. Its output norm runs after the
all-reduce (`boundary.stage_ffn_boundary`)."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf16_pair,
    bf16_round,
    lds_barrier,
    mfma_bf16,
    rsrc,
    traced,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import gemv

H, ROWS = L.HIDDEN, L.ROWS
UP_PARTS = 2
UP_K = H // UP_PARTS
DOWN_TASKS = H // ROWS  # 512
UP_CTAS = 128  # CTAs 128 .. 255


def up_groups(tp: int = L.TP) -> int:
    return L.si(tp) // ROWS  # 64 (TP8), 128 (TP4)


def up_ctas(blocks: int = BLOCKS) -> int:
    """CTAs executing shared_up (128 at 256 CUs, 64 folded after router at 128 CUs)."""
    return UP_CTAS if blocks == BLOCKS else L.NRED


def uses_spart(tp: int = L.TP, blocks: int = BLOCKS) -> bool:
    """Whether shared_up splits K across two CTAs via SPART."""
    return blocks == BLOCKS and up_groups(tp) != UP_CTAS


@traced
def stage_up_folded(c, cta_idx):
    """Self-contained shared_up on 64 CTAs (128-CU mode, CTAs 64..127 after router):
    each CTA runs `up_groups(tp) // 64` groups (1 at TP8, 2 at TP4), computing both
    K halves sequentially with zero SPART mailbox traffic."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    uctas = up_ctas(c["blocks"])
    ng = up_groups(c["tp"]) // uctas
    for g_idx in range_constexpr(ng):
        rg = cta_idx + g_idx * uctas
        if const_expr(s <= L.TILE_M):
            ops0 = _wloads(c, "w_su", si, rg * ROWS, UP_K, ldk=H, k0=0)
            ops1 = _wloads(c, "w_su", si, rg * ROWS, UP_K, ldk=H, k0=UP_K)
            ops0 = _bf(c, "w_su", ops0)
            accs0 = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, 0, UP_K, s, ops0)
            ops1 = _bf(c, "w_su", ops1)
            accs1 = gemv.mfmas_global_tiles(
                lane, wave, c["xbuf"], H, UP_K, UP_K, s, ops1
            )
            accs = [
                fx.Vector.from_elements(
                    [accs0[tm][d] + accs1[tm][d] for d in range(4)], fx.Float32
                )
                for tm in range(len(accs0))
            ]
        else:
            # Coalesced XBUF -> idle `xq_lds` (64.25 KiB per 16-token tile of
            # K-quarter 2048): eliminates 4x strided CM_DEV cache-line blowup!
            q_k = H // 4
            nt = L.ntiles(s)
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)]
            if const_expr(c.get("y_pick", False)):
                xrow = q_k + gemv.LDS_PAD
                xl = c["xq_lds"]
                t_chunk = 32
                cur = _wloads(c, "w_su", si, rg * ROWS, q_k, ldk=H, k0=0)
                for qp in range_constexpr(4):
                    cur_bf = _bf(c, "w_su", cur)
                    for t0 in range_constexpr(0, s, t_chunk):
                        c_cnt = min(t_chunk, s - t0)
                        gemv.rows_to_lds(
                            tid,
                            c["xbuf"],
                            q_k,
                            c_cnt,
                            xl,
                            xrow,
                            cm=CM_DEV,
                            ldk=H,
                            k0=qp * q_k,
                            t0=t0,
                            nbytes=s * H * 2,
                            batch=4,
                            lds_only=True,
                        )
                        if const_expr(qp + 1 < 4 and t0 == 0):
                            nxt_w = _wloads(
                                c, "w_su", si, rg * ROWS, q_k, ldk=H, k0=(qp + 1) * q_k
                            )
                        for sub_t in range_constexpr(
                            (c_cnt + L.TILE_M - 1) // L.TILE_M
                        ):
                            tm = t0 // L.TILE_M + sub_t
                            t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
                            accs[tm] = gemv.mfmas(
                                lane,
                                wave,
                                xl + (sub_t * L.TILE_M * xrow) // 2,
                                xrow,
                                q_k,
                                t_cnt,
                                cur_bf,
                                init_acc=accs[tm],
                            )
                        lds_barrier()
                    if const_expr(qp + 1 < 4):
                        cur = nxt_w
            else:
                accs = None
                for qp in range_constexpr(4):
                    cur = _wloads(c, "w_su", si, rg * ROWS, q_k, ldk=H, k0=qp * q_k)
                    cur_bf = _bf(c, "w_su", cur)
                    accs = gemv.mfmas_global_tiles(
                        lane,
                        wave,
                        c["xbuf"],
                        H,
                        qp * q_k,
                        q_k,
                        s,
                        cur_bf,
                        init_accs=accs,
                    )
        if const_expr(c.get("y_pick", False) and len(accs) >= 2):
            red1 = c["shdn_red1"]
            for tm0 in range_constexpr(0, len(accs), 2):
                if const_expr(tm0 + 1 < len(accs)):
                    fx.ptr_store(accs[tm0], red + (wave * 64 + lane) * 4)
                    fx.ptr_store(accs[tm0 + 1], red1 + (wave * 64 + lane) * 4)
                    lds_barrier()
                    tc0 = min(L.TILE_M, s - tm0 * L.TILE_M)
                    tc1 = min(L.TILE_M, s - (tm0 + 1) * L.TILE_M)
                    n0 = (ROWS // 2) * tc0
                    n1 = (ROWS // 2) * tc1
                    if tid < n0:
                        rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                        t = tm0 * L.TILE_M + ti
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                    if (tid >= n0) & (tid < n0 + n1):
                        rem = tid - n0
                        rp, ti = rem % (ROWS // 2), rem // (ROWS // 2)
                        t = (tm0 + 1) * L.TILE_M + ti
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red1, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                    lds_barrier()
                else:
                    fx.ptr_store(accs[tm0], red + (wave * 64 + lane) * 4)
                    lds_barrier()
                    t_cnt = min(L.TILE_M, s - tm0 * L.TILE_M)
                    if tid < (ROWS // 2) * t_cnt:
                        rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                        t = tm0 * L.TILE_M + ti
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                    lds_barrier()
        else:
            for tm in range_constexpr(len(accs)):
                fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
                lds_barrier()
                t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
                if tid < (ROWS // 2) * t_cnt:
                    rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                    t = tm * L.TILE_M + ti
                    vs = []
                    for d in range_constexpr(2):
                        v = bf16_round(row_sum(red, 2 * rp + d, ti))
                        v = fx.max(v, fx.Float32(0.0))
                        vs.append(v * v)
                    bo.buffer_store(
                        bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                        rsrc(c["hs"]),
                        (t * si + rg * ROWS + 2 * rp) // 2,
                        cache_modifier=CM_DEV,
                    )
                lds_barrier()
        CP.publish(c, "hsf", rg)
        gpu.barrier()


def up_loads(c, cta_idx):
    """Prefetch the first K half for this shared-up CTA (TP8: (rg, h) = (cta/2, cta%2);
    TP4: (rg, h=0) = (cta, 0), second half loaded in `stage_up`)."""
    if fx.const_expr(up_groups(c["tp"]) == UP_CTAS):
        rg, h = cta_idx, 0
    else:
        rg, h = cta_idx // UP_PARTS, cta_idx % UP_PARTS
    return _wloads(c, "w_su", c["si"], rg * ROWS, UP_K, ldk=H, k0=h * UP_K)


@traced
def stage_up(c, cta_idx, ops):
    """Shared up on x (XBUF) -> relu2 -> bf16 HS, then HSF rg.
    TP8 (64 groups on 128 CTAs): K split 2 via SPART.
    TP4 (128 groups on 128 CTAs): each CTA computes both K halves sequentially
    with half 1 prefetched before half 0's MFMAs and no SPART hand-off."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    if fx.const_expr(up_groups(c["tp"]) == UP_CTAS):
        rg = cta_idx
        ops1 = _wloads(c, "w_su", si, rg * ROWS, UP_K, ldk=H, k0=UP_K)
        ops = _bf(c, "w_su", ops)
        accs0 = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, 0, UP_K, s, ops)
        ops1 = _bf(c, "w_su", ops1)
        accs1 = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, UP_K, UP_K, s, ops1)
        for tm in range_constexpr(len(accs0)):
            acc = fx.Vector.from_elements(
                [accs0[tm][d] + accs1[tm][d] for d in range(4)], fx.Float32
            )
            fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
            gpu.barrier()
            t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
            if tid < (ROWS // 2) * t_cnt:
                rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                t = tm * L.TILE_M + ti
                vs = []
                for d in range_constexpr(2):
                    v = bf16_round(row_sum(red, 2 * rp + d, ti))
                    v = fx.max(v, fx.Float32(0.0))
                    vs.append(v * v)
                bo.buffer_store(
                    bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                    rsrc(c["hs"]),
                    (t * si + rg * ROWS + 2 * rp) // 2,
                    cache_modifier=CM_DEV,
                )
            gpu.barrier()
        CP.publish(c, "hsf", rg)
        gpu.barrier()
        return
    rg, h = cta_idx // UP_PARTS, cta_idx % UP_PARTS
    ops = _bf(c, "w_su", ops)
    accs = gemv.mfmas_global_tiles(lane, wave, c["xbuf"], H, h * UP_K, UP_K, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if h > 0:  # noqa: SIM102
            if tid < ROWS * t_cnt:
                r, ti = tid % ROWS, tid // ROWS
                t = tm * L.TILE_M + ti
                c["put"](c["spart"], (rg * s + t) * ROWS + r, row_sum(red, r, ti))
        if h == 0:  # noqa: SIM102
            if tid < (ROWS // 2) * t_cnt:
                rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                t = tm * L.TILE_M + ti
                got = c["poll"](
                    [
                        (c["spart"], (rg * s + t) * ROWS + 2 * rp + d, 1)
                        for d in range(2)
                    ]
                )
                vs = []
                for d in range_constexpr(2):
                    v = bf16_round(
                        row_sum(red, 2 * rp + d, ti) + got[d][0].bitcast(fx.Float32)
                    )
                    v = fx.max(v, fx.Float32(0.0))
                    vs.append(v * v)
                bo.buffer_store(
                    bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                    rsrc(c["hs"]),
                    (t * si + rg * ROWS + 2 * rp) // 2,
                    cache_modifier=CM_DEV,
                )
        gpu.barrier()
    if h == 0:
        CP.publish(c, "hsf", rg)
    gpu.barrier()


def pack_mxfp8(w):
    """(host) bf16 `[rows, K]` -> MXFP8 (vLLM's quantizer) in the uint8 layout
    `gemv.loads_mx` reads."""
    import torch

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    m, k = w.shape
    codes, sc = mxfp8_e4m3_quantize(w.contiguous())
    perm = codes.view(torch.uint8).reshape(m, k // 128, 4, 4, 8).transpose(2, 3)
    return torch.cat([perm.reshape(-1), sc.view(torch.uint8).reshape(-1)])


def _wloads(c, name, rows, row0, k, ldk=None, k0=0):
    """`gemv.loads` of the shared weight `name` (`w_su`, `w_sd`); MXFP8-packed
    ones (`c["mx"]`, see `pack_mxfp8`) through `gemv.loads_mx`."""
    w = c["args"][name]
    if c["mx"][name]:
        return gemv.loads_mx(c["lane"], c["wave"], w, rows, row0, k, ldk=ldk, k0=k0)
    return gemv.loads(
        c["lane"], c["wave"], w, row0, k, nt=c.get("weight_nt", True), ldk=ldk, k0=k0
    )


def _bf(c, name, ops):
    """`_wloads`' operands as bf16 (MXFP8 dequantized in registers)."""
    return gemv.deq_mx(ops) if c["mx"][name] else ops


def down_loads(c, rgd):
    return _wloads(c, "w_sd", H, rgd * ROWS, c["si"])


@traced
def wait_hs(c):
    if c["tid"] < up_groups(c["tp"]):
        c["poll"]([(CP.mine(c, "hsf"), c["tid"], 1)])
    gpu.barrier()


@traced
def stage_down_pair(c, rg0, rg1, dops, nxt_rgs=None):
    """Both shared-down row groups (rg0, rg1) on ONE batched read of HS -> bf16
    partials -> every rank's AR2. If `nxt_rgs=(n0, n1)` is given, prefetches
    the next pair's `w_sd` RIGHT AFTER the `hs` MFMAs (so `nxt` never stalls
    `hs` loads in `VM_CNT`, while flying 100% under the LDS reduction!)."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    nt = L.ntiles(s)
    per, n = gemv.chunks(si)
    g = lane // ROWS
    r_x = rsrc(c["hs"])
    dops = [_bf(c, "w_sd", dops[0]), _bf(c, "w_sd", dops[1])]
    accs = [[fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)] for _ in range(nt)]
    for i in range_constexpr(per):
        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
        for q in range_constexpr(4):
            w0 = dops[0][i][q].bitcast(fx.BFloat16)
            w1 = dops[1][i][q].bitcast(fx.BFloat16)
            xbs = [
                fx.Vector(
                    bo.buffer_load(
                        r_x,
                        (fx.min(tm * L.TILE_M + lane % ROWS, s - 1) * si + kk + 32 * q)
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
                accs[tm][0] = mfma_bf16(w0, xbf, accs[tm][0])
                accs[tm][1] = mfma_bf16(w1, xbf, accs[tm][1])
    nxt_ops = (
        [down_loads(c, nxt_rgs[0]), down_loads(c, nxt_rgs[1])]
        if const_expr(nxt_rgs is not None)
        else None
    )
    red_stride = WAVES * 64 * 4
    if const_expr(s <= L.TILE_M):
        fx.ptr_store(accs[0][0], red + (wave * 64 + lane) * 4)
        fx.ptr_store(accs[0][1], red + (red_stride + (wave * 64 + lane) * 4))
        lds_barrier()
        half_thr = s * (ROWS // 2)
        if tid < 2 * half_thr:
            j = tid // half_thr
            rem = tid % half_thr
            i, rp = rem // (ROWS // 2), rem % (ROWS // 2)
            rgd = (j == 0).select(rg0, rg1)
            rptr = red + j * red_stride
            v0 = bf16_round(row_sum(rptr, 2 * rp, i))
            v1 = bf16_round(row_sum(rptr, 2 * rp + 1, i))
            AR.push(c, "ar2", i, rgd * ROWS + 2 * rp, [v0, v1])
        lds_barrier()
        return nxt_ops
    for tm in range_constexpr(nt):
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        for j, rgd in ((0, rg0), (1, rg1)):
            fx.ptr_store(accs[tm][j], red + (wave * 64 + lane) * 4)
            lds_barrier()
            if tid < t_cnt * (ROWS // 2):
                i, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                v0 = bf16_round(row_sum(red, 2 * rp, i))
                v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
                AR.push(c, "ar2", tm * L.TILE_M + i, rgd * ROWS + 2 * rp, [v0, v1])
            lds_barrier()
    return nxt_ops


@traced
def run_down_folded64(c, cta_idx, dops):
    """All 8 shared-down row groups of CTA `cta_idx` in 64-CTA early-AR2 mode.
    For S > 16 (`y_pick`), copies `hs` coalesced into idle `xq_lds` (64 tokens
    = 129 KiB <= 132.25 KiB!) so ALL 8 row groups read `hs` from on-chip LDS
    (32x less MALL traffic, 0 VM_CNT stall, 8x fewer VGPRs!)."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    if const_expr(c.get("y_pick", False) and si == 1024):
        xrow = si + gemv.LDS_PAD
        per, n = gemv.chunks(si)
        g = lane // ROWS
        # Exact 1.0x `w_sd` (4 row groups held across t0 chunks, 64 VGPRs) +
        # 56-token `ShDnLds` with dual-red (`red` + `shdn_red1`, 2x fewer barriers)!
        xl = c["shdn_hs"]
        red1 = c["shdn_red1"]
        t_chunk = 56
        blk0 = dops
        for p_blk in range_constexpr(0, 8, 4):
            w0_bf = [_bf(c, "w_sd", blk0[0]), _bf(c, "w_sd", blk0[1])]
            for t0 in range_constexpr(0, s, t_chunk):
                c_cnt = min(t_chunk, s - t0)
                if const_expr(p_blk == 0 or s > t_chunk):
                    gemv.rows_to_lds(
                        tid,
                        c["hs"],
                        si,
                        c_cnt,
                        xl,
                        xrow,
                        cm=CM_DEV,
                        t0=t0,
                        nbytes=s * si * 2,
                        batch=4,
                        lds_only=True,
                    )
                if const_expr(t0 == 0):
                    blk1 = [
                        down_loads(c, cta_idx + 64 * (p_blk + 2)),
                        down_loads(c, cta_idx + 64 * (p_blk + 3)),
                    ]
                for tm in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                    t_cnt = min(L.TILE_M, c_cnt - tm * L.TILE_M)
                    tl = tm * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
                    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
                    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
                    for i in range_constexpr(per):
                        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
                        for q in range_constexpr(4):
                            xb = fx.Vector(
                                fx.ptr_load(
                                    xl + (tl * xrow + kk + 32 * q) // 2,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            xbf = xb.bitcast(fx.BFloat16)
                            acc0 = mfma_bf16(
                                w0_bf[0][i][q].bitcast(fx.BFloat16), xbf, acc0
                            )
                            acc1 = mfma_bf16(
                                w0_bf[1][i][q].bitcast(fx.BFloat16), xbf, acc1
                            )
                    fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
                    fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
                    lds_barrier()
                    half_thr = t_cnt * (ROWS // 2)
                    if tid < half_thr:
                        i_t, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                        rgd = cta_idx + 64 * p_blk
                        v0 = bf16_round(row_sum(red, 2 * rp, i_t))
                        v1 = bf16_round(row_sum(red, 2 * rp + 1, i_t))
                        AR.push(
                            c,
                            "ar2",
                            t0 + tm * L.TILE_M + i_t,
                            rgd * ROWS + 2 * rp,
                            [v0, v1],
                        )
                    if (tid >= half_thr) & (tid < 2 * half_thr):
                        rem = tid - half_thr
                        i_t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
                        rgd = cta_idx + 64 * (p_blk + 1)
                        v0 = bf16_round(row_sum(red1, 2 * rp, i_t))
                        v1 = bf16_round(row_sum(red1, 2 * rp + 1, i_t))
                        AR.push(
                            c,
                            "ar2",
                            t0 + tm * L.TILE_M + i_t,
                            rgd * ROWS + 2 * rp,
                            [v0, v1],
                        )
                    lds_barrier()
                if const_expr(t0 == 0):
                    w1_bf = [_bf(c, "w_sd", blk1[0]), _bf(c, "w_sd", blk1[1])]
                if const_expr(p_blk == 0 and t0 + t_chunk >= s):
                    nxt_blk0 = [
                        down_loads(c, cta_idx + 64 * 4),
                        down_loads(c, cta_idx + 64 * 5),
                    ]
                for tm in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                    t_cnt = min(L.TILE_M, c_cnt - tm * L.TILE_M)
                    tl = tm * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
                    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
                    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
                    for i in range_constexpr(per):
                        kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
                        for q in range_constexpr(4):
                            xb = fx.Vector(
                                fx.ptr_load(
                                    xl + (tl * xrow + kk + 32 * q) // 2,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                            xbf = xb.bitcast(fx.BFloat16)
                            acc0 = mfma_bf16(
                                w1_bf[0][i][q].bitcast(fx.BFloat16), xbf, acc0
                            )
                            acc1 = mfma_bf16(
                                w1_bf[1][i][q].bitcast(fx.BFloat16), xbf, acc1
                            )
                    fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
                    fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
                    lds_barrier()
                    half_thr = t_cnt * (ROWS // 2)
                    if tid < half_thr:
                        i_t, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                        rgd = cta_idx + 64 * (p_blk + 2)
                        v0 = bf16_round(row_sum(red, 2 * rp, i_t))
                        v1 = bf16_round(row_sum(red, 2 * rp + 1, i_t))
                        AR.push(
                            c,
                            "ar2",
                            t0 + tm * L.TILE_M + i_t,
                            rgd * ROWS + 2 * rp,
                            [v0, v1],
                        )
                    if (tid >= half_thr) & (tid < 2 * half_thr):
                        rem = tid - half_thr
                        i_t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
                        rgd = cta_idx + 64 * (p_blk + 3)
                        v0 = bf16_round(row_sum(red1, 2 * rp, i_t))
                        v1 = bf16_round(row_sum(red1, 2 * rp + 1, i_t))
                        AR.push(
                            c,
                            "ar2",
                            t0 + tm * L.TILE_M + i_t,
                            rgd * ROWS + 2 * rp,
                            [v0, v1],
                        )
                    lds_barrier()
            if const_expr(p_blk == 0):
                blk0 = nxt_blk0
        return
    cur = dops
    for p in range_constexpr(0, 8, 2):
        nxt_rgs = (cta_idx + 64 * (p + 2), cta_idx + 64 * (p + 3)) if const_expr(p + 2 < 8) else None
        cur = stage_down_pair(c, cta_idx + 64 * p, cta_idx + 64 * (p + 1), cur, nxt_rgs=nxt_rgs)


@traced
def run_down_groups(c, dops):
    """All shared-down row groups of this CTA (2 at 256 CUs, 4 at 128 CUs in
    two pipelined pairs) -> bf16 partials -> every rank's AR2."""
    bid, blocks, s = c["bid"], c["blocks"], c["S"]
    n_groups = DOWN_TASKS // blocks
    if const_expr(s > L.TILE_M):
        # Avoid holding `nxt` (32 VGPRs) across stage_down_pair's hs VMEM loads
        stage_down_pair(c, bid, bid + blocks, dops)
        for p in range_constexpr(2, n_groups, 2):
            nxt = [
                down_loads(c, bid + blocks * p),
                down_loads(c, bid + blocks * (p + 1)),
            ]
            stage_down_pair(c, bid + blocks * p, bid + blocks * (p + 1), nxt)
        return
    cur = dops
    for p in range_constexpr(0, n_groups, 2):
        if const_expr(p + 2 < n_groups):
            nxt = [
                down_loads(c, bid + blocks * (p + 2)),
                down_loads(c, bid + blocks * (p + 3)),
            ]
            stage_down_pair(c, bid + blocks * p, bid + blocks * (p + 1), cur)
            cur = nxt
        else:
            stage_down_pair(c, bid + blocks * p, bid + blocks * (p + 1), cur)


@traced
def stage_down(c, rgd, ops):
    """Down rows 16 rgd .. on HS -> bf16 partials -> every rank's AR2."""
    s, tid, lane, wave, red, si = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["si"],
    )
    ops = _bf(c, "w_sd", ops)
    accs = gemv.mfmas_global_tiles(lane, wave, c["hs"], si, 0, si, s, ops)
    for tm in range_constexpr(len(accs)):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        gpu.barrier()
        t_cnt = min(L.TILE_M, s - tm * L.TILE_M)
        if tid < t_cnt * (ROWS // 2):
            i, rp = tid // (ROWS // 2), tid % (ROWS // 2)
            v0 = bf16_round(row_sum(red, 2 * rp, i))
            v1 = bf16_round(row_sum(red, 2 * rp + 1, i))
            AR.push(c, "ar2", tm * L.TILE_M + i, rgd * ROWS + 2 * rp, [v0, v1])
        gpu.barrier()


@traced
def stage_up_split128(c):
    """128-CTA token-split `shared_up` for Split-Mono `HA`: CTAs 0..63 compute
    tokens `[0, s0)` and CTAs 64..127 compute `[s0, s)` across all 64 groups
    (2x faster than 64-CTA `stage_up_folded`, 0 SPART mailbox traffic!)."""
    s, tid, bid, lane, wave, red, red1, si = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["red1"],
        c["si"],
    )
    s0 = ((s // 2 + L.TILE_M - 1) // L.TILE_M) * L.TILE_M
    is_hi = bid >= L.NRED
    rg = bid % L.NRED
    t_start = is_hi.select(fx.Int32(s0), fx.Int32(0))
    t_end = is_hi.select(fx.Int32(s), fx.Int32(s0))
    max_n = max(s0, s - s0)
    q_k = H // 4
    xrow = q_k + gemv.LDS_PAD
    xl = c["xq_lds"]
    t_chunk = 32
    # Cap per-pass live `accs` to <= 4 tiles (16 VGPRs) so S=168/224 stay at 0 VGPR spills!
    pass_n = 64
    for p_off in range_constexpr(0, max_n, pass_n):
        p_cnt = min(pass_n, max_n - p_off)
        nt = (p_cnt + L.TILE_M - 1) // L.TILE_M
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)]
        cur = _wloads(c, "w_su", si, rg * ROWS, q_k, ldk=H, k0=0)
        for qp in range_constexpr(4):
            cur_bf = _bf(c, "w_su", cur)
            for t_off in range_constexpr(0, p_cnt, t_chunk):
                c_cnt = min(t_chunk, p_cnt - t_off)
                gemv.rows_to_lds(
                    tid,
                    c["xbuf"],
                    q_k,
                    c_cnt,
                    xl,
                    xrow,
                    cm=CM_DEV,
                    ldk=H,
                    k0=qp * q_k,
                    t0=t_start + p_off + t_off,
                    nbytes=s * H * 2,
                    batch=4,
                    lds_only=True,
                    max_t=s,
                )
                if const_expr(qp + 1 < 4 and t_off == 0):
                    nxt_w = _wloads(
                        c, "w_su", si, rg * ROWS, q_k, ldk=H, k0=(qp + 1) * q_k
                    )
                for sub_t in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
                    tm = t_off // L.TILE_M + sub_t
                    t_cnt = min(L.TILE_M, c_cnt - sub_t * L.TILE_M)
                    accs[tm] = gemv.mfmas(
                        lane,
                        wave,
                        xl + (sub_t * L.TILE_M * xrow) // 2,
                        xrow,
                        q_k,
                        t_cnt,
                        cur_bf,
                        init_acc=accs[tm],
                    )
                lds_barrier()
            if const_expr(qp + 1 < 4):
                cur = nxt_w
        for tm0 in range_constexpr(0, nt, 2):
            if const_expr(tm0 + 1 < nt):
                fx.ptr_store(accs[tm0], red + (wave * 64 + lane) * 4)
                fx.ptr_store(accs[tm0 + 1], red1 + (wave * 64 + lane) * 4)
                lds_barrier()
                tc0 = min(L.TILE_M, p_cnt - tm0 * L.TILE_M)
                tc1 = min(L.TILE_M, p_cnt - (tm0 + 1) * L.TILE_M)
                n0 = (ROWS // 2) * tc0
                n1 = (ROWS // 2) * tc1
                if tid < n0:
                    rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                    t = t_start + p_off + tm0 * L.TILE_M + ti
                    if t < t_end:
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                if (tid >= n0) & (tid < n0 + n1):
                    rem = tid - n0
                    rp, ti = rem % (ROWS // 2), rem // (ROWS // 2)
                    t = t_start + p_off + (tm0 + 1) * L.TILE_M + ti
                    if t < t_end:
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red1, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                lds_barrier()
            else:
                fx.ptr_store(accs[tm0], red + (wave * 64 + lane) * 4)
                lds_barrier()
                tc0 = min(L.TILE_M, p_cnt - tm0 * L.TILE_M)
                if tid < (ROWS // 2) * tc0:
                    rp, ti = tid % (ROWS // 2), tid // (ROWS // 2)
                    t = t_start + p_off + tm0 * L.TILE_M + ti
                    if t < t_end:
                        vs = []
                        for d in range_constexpr(2):
                            v = bf16_round(row_sum(red, 2 * rp + d, ti))
                            v = fx.max(v, fx.Float32(0.0))
                            vs.append(v * v)
                        bo.buffer_store(
                            bf16_pair(vs[0], vs[1]).bitcast(fx.Int32),
                            rsrc(c["hs"]),
                            (t * si + rg * ROWS + 2 * rp) // 2,
                            cache_modifier=CM_DEV,
                        )
                lds_barrier()
    CP.publish(c, "hsf", bid)
    gpu.barrier()


@traced
def run_down_split128(c):
    """128-CTA `shared_down` for Split-Mono `HA`: each CTA owns 4 row groups
    (`bid + 128 * p`, p = 0..3; 2x faster than 64-CTA `run_down_folded64`!),
    prefetching pair 0 before the `hsf` wait and staging `hs` in LDS ONCE
    for all 4 row groups."""
    s, tid, bid, lane, wave, red, red1, si = (
        c["S"],
        c["tid"],
        c["bid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["red1"],
        c["si"],
    )
    blk0 = [down_loads(c, bid), down_loads(c, bid + 128)]
    if tid < c["blocks"]:
        c["poll"]([(CP.mine(c, "hsf"), tid, 1)])
    gpu.barrier()
    xrow = si + gemv.LDS_PAD
    per, n = gemv.chunks(si)
    g = lane // ROWS
    xl = c["shdn_hs"]
    t_chunk = 56
    w0_bf = [_bf(c, "w_sd", blk0[0]), _bf(c, "w_sd", blk0[1])]
    for t0 in range_constexpr(0, s, t_chunk):
        c_cnt = min(t_chunk, s - t0)
        gemv.rows_to_lds(
            tid,
            c["hs"],
            si,
            c_cnt,
            xl,
            xrow,
            cm=CM_DEV,
            t0=t0,
            nbytes=s * si * 2,
            batch=4,
            lds_only=True,
        )
        if const_expr(t0 == 0):
            blk1 = [down_loads(c, bid + 256), down_loads(c, bid + 384)]
        for tm in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
            t_cnt = min(L.TILE_M, c_cnt - tm * L.TILE_M)
            tl = tm * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
            acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(per):
                kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
                for q in range_constexpr(4):
                    xb = fx.Vector(
                        fx.ptr_load(
                            xl + (tl * xrow + kk + 32 * q) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    xbf = xb.bitcast(fx.BFloat16)
                    acc0 = mfma_bf16(
                        w0_bf[0][i][q].bitcast(fx.BFloat16), xbf, acc0
                    )
                    acc1 = mfma_bf16(
                        w0_bf[1][i][q].bitcast(fx.BFloat16), xbf, acc1
                    )
            fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
            fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
            lds_barrier()
            half_thr = t_cnt * (ROWS // 2)
            if tid < half_thr:
                i_t, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                v0 = bf16_round(row_sum(red, 2 * rp, i_t))
                v1 = bf16_round(row_sum(red, 2 * rp + 1, i_t))
                AR.push(
                    c, "ar2", t0 + tm * L.TILE_M + i_t, bid * ROWS + 2 * rp, [v0, v1]
                )
            if (tid >= half_thr) & (tid < 2 * half_thr):
                rem = tid - half_thr
                i_t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
                v0 = bf16_round(row_sum(red1, 2 * rp, i_t))
                v1 = bf16_round(row_sum(red1, 2 * rp + 1, i_t))
                AR.push(
                    c,
                    "ar2",
                    t0 + tm * L.TILE_M + i_t,
                    (bid + 128) * ROWS + 2 * rp,
                    [v0, v1],
                )
            lds_barrier()
        if const_expr(t0 == 0):
            w1_bf = [_bf(c, "w_sd", blk1[0]), _bf(c, "w_sd", blk1[1])]
        for tm in range_constexpr((c_cnt + L.TILE_M - 1) // L.TILE_M):
            t_cnt = min(L.TILE_M, c_cnt - tm * L.TILE_M)
            tl = tm * L.TILE_M + fx.min(lane % ROWS, t_cnt - 1)
            acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
            acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
            for i in range_constexpr(per):
                kk = fx.min(wave + WAVES * i, n - 1) * gemv.KCH + g * 8
                for q in range_constexpr(4):
                    xb = fx.Vector(
                        fx.ptr_load(
                            xl + (tl * xrow + kk + 32 * q) // 2,
                            result_type=fx.Vector.make_type(4, fx.Int32),
                        )
                    )
                    xbf = xb.bitcast(fx.BFloat16)
                    acc0 = mfma_bf16(
                        w1_bf[0][i][q].bitcast(fx.BFloat16), xbf, acc0
                    )
                    acc1 = mfma_bf16(
                        w1_bf[1][i][q].bitcast(fx.BFloat16), xbf, acc1
                    )
            fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
            fx.ptr_store(acc1, red1 + (wave * 64 + lane) * 4)
            lds_barrier()
            half_thr = t_cnt * (ROWS // 2)
            if tid < half_thr:
                i_t, rp = tid // (ROWS // 2), tid % (ROWS // 2)
                v0 = bf16_round(row_sum(red, 2 * rp, i_t))
                v1 = bf16_round(row_sum(red, 2 * rp + 1, i_t))
                AR.push(
                    c,
                    "ar2",
                    t0 + tm * L.TILE_M + i_t,
                    (bid + 256) * ROWS + 2 * rp,
                    [v0, v1],
                )
            if (tid >= half_thr) & (tid < 2 * half_thr):
                rem = tid - half_thr
                i_t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
                v0 = bf16_round(row_sum(red1, 2 * rp, i_t))
                v1 = bf16_round(row_sum(red1, 2 * rp + 1, i_t))
                AR.push(
                    c,
                    "ar2",
                    t0 + tm * L.TILE_M + i_t,
                    (bid + 384) * ROWS + 2 * rp,
                    [v0, v1],
                )
            lds_barrier()
