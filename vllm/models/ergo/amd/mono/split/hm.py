# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-Mono Kernel 2 (`HM`): High-ILP 4-Wave (256-Thread) 512-Reg AGPR MoE Engine.

Launch: 128 CTAs x 256 threads (4 waves = 1 wave/SIMD, `rocdl.waves_per_eu=1`),
unlocking ALL 512 vector registers/wave (256 Arch VGPR + 256 AGPR, 0 spills!)
with <= 112 KiB LDS all the way to `S = 224` (`c32`).

Architecture:
  1. Broadcast `route_g` + `sched_g` into LDS + build `p_idx_of[S*8]` (< 1 us).
  2. Overlapped early-RS-only `AR2` (`rs_only_ssq=fused_ar2`, skipping
     `AG4(shared)`!) on 16 fast-IOD XCD `{0, 2}` CTAs via SPI-proof atomic
     claim + per-XCD `_stage_sync` + 0 `ar2_rdy` polling -> 100% hidden inside
     `ug_4w`.
  3. `ug_4w`: per-XCD HOT-first work queues (`ug_ctr[0..3]`), `N_TILE_UG = 256`
     (16 items/ut, expert-ID column rotation), 2-stage XOR-swizzled
     `raw_ptr_buffer_load_lds` ping-pong (`66 KiB` inside 72 KiB `pp`) with
     masked `r < m_rem` OOB DMA skip + 4-step (`K=512`) double-buffered `w1`
     + 0-LDS in-register ReLU2->MXFP8 + per-block `READY[ut]` atomic credit.
  4. `down_4w`: Dynamic `N_TILE_DN = 128` (`2` rgs/wave = `8` rgs/CTA = `64` col
     blocks) with per-XCD queues (`ug_ctr[4..7]` matching `ug_4w`'s XCD slices):
     - `mt=1`: FULL-K RESIDENT `INTER` (72 KiB, 1 single barrier) + 8 x 4-step `w2`.
     - `mt=2`: `K_DN=1024` (4 stages) ping-pong + 2 x 4-step `w2` sub-batches/stage.
     - `mt=4`: `K_DN=512` (8 stages) ping-pong + 4-step `w2`.
     - Compact pick-indexed `y_scr[p_idx, H/2]` + 64-partial `ssqe[pick * 64 + cb]`.
  5. `enorm_4w`: 1-wave (64 partials, 0 LDS, 0 barriers) -> `rstd`.
  6. `combine_4w`: Batched parallel `k=0..7` `y_scr` + `enorm` loads -> `ar23_in[S..2S)`.
"""

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.common import guard
from vllm.models.ergo.amd.mono.common.ops import wait_vmem
from vllm.models.ergo.amd.mono.common.plan import kernel_sources, key_tuple
from vllm.models.ergo.amd.mono.common.sync import Mailbox, _spin, sreg
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    atomic_add,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld_ptr64,
    lds_barrier,
    read_xcd_id,
    rsrc,
    sched_barrier,
    traced,
    uniform,
    wave_sum,
    xred,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE
from vllm.models.ergo.amd.mono.stages import route as R
from vllm.models.ergo.amd.mono.stages.boundary import e8m0, fp8x2
from vllm.models.ergo.amd.mono.stages.experts import INTERS_WORDS, mfma_a4b8
from vllm.models.ergo.amd.mono.stages.route import pick_weight

SOURCES = kernel_sources(__name__)
H, I, TOPK = L.HIDDEN, L.INTER, L.TOPK
ROWS, TILE_M = L.ROWS, L.TILE_M
S_MAX = L.MAX_TOKENS
FLAGS_OFF = 0
LDS_BYTES = 160 * 1024

THREADS_M = 256
WAVES_M = 4
M_TILE = 64
N_TILE_UG = 256  # 4 waves x 2 g_blks (64 cols/wave) = 256 cols/CTA
UG_NB = I // N_TILE_UG  # 16 column blocks per ut tile
N_TILE_DN = 128  # 4 waves x 2 rgs (32 hidden rows/wave) = 128 hidden rows/CTA
DN_NB = H // N_TILE_DN  # 64 column blocks per ut tile

# 72 KiB shared ping-pong / resident staging buffer (`18,432` i32 words)
PP_WORDS = 18432
UG_STAGE_BYTES = 33792  # 32768 codes + 1024 scales
UG_STAGE_WORDS = UG_STAGE_BYTES // 4  # 8448
DN_STAGE_BYTES = 36864  # 32768 codes + 4096 scales
DN_STAGE_WORDS = DN_STAGE_BYTES // 4  # 9216
OOB_OFF = 0x40000000  # Out-of-bounds offset: hardware drops DMA with 0 HBM traffic

_STREAM = fx.Stream(None)

HM_ABI = (
    "w13",
    "w13s",
    "w2",
    "w2s",
    "enorm",
    "scratch",
    "peers",
    "rank",
    "epoch",
    "layer",
)


def _ld4(r, dword, cm=0):
    return fx.Vector(bo.buffer_load(r, dword, vec_width=4, dtype=T.i32, cache_modifier=cm))


def _ld1(r, dword, cm=0):
    return fx.Int32(bo.buffer_load(r, dword, vec_width=1, dtype=T.i32, cache_modifier=cm))


def _code(word, byte):
    return (word >> (8 * byte)) & 0xFF


def _add(a, b):
    return a + b


def _dma_lds(rsrc_val, lds_byte_addr, size_bytes, voff_bytes, cm):
    """Direct global -> LDS async DMA (`raw_ptr_buffer_load_lds`, wave-uniform LDS base)."""
    lds_u = uniform(fx.Int32(lds_byte_addr))
    lds_p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), lds_u.ir_value()).result
    rocdl.raw_ptr_buffer_load_lds(
        rsrc_val,
        lds_p,
        fx.Int32(size_bytes),
        fx.Int32(voff_bytes),
        fx.Int32(0),
        fx.Int32(0),
        cm,
    )


def _load_w1_4step(r_w, r_s, e, g0, g1, k_step0, lane, wcm):
    """Load 4 K-steps (K=512, 16 dwordx4 + 4 scale dwords = 68 VGPRs) of `w13` + `w13s`."""
    rg0, rg1 = 2 * g0, 2 * g0 + 1
    rg2, rg3 = 2 * g1, 2 * g1 + 1
    ws = []
    for sk in range(4):
        st = k_step0 + sk
        ws.append(
            (
                _ld4(r_w, L.fp4_tile_dword(rg0, H, st, lane), wcm),
                _ld4(r_w, L.fp4_tile_dword(rg1, H, st, lane), wcm),
                _ld4(r_w, L.fp4_tile_dword(rg2, H, st, lane), wcm),
                _ld4(r_w, L.fp4_tile_dword(rg3, H, st, lane), wcm),
            )
        )
    sw0_a = _ld1(r_s, L.scale_dword(e, I, H, rg0, k_step0, lane), 0)
    sw1_a = _ld1(r_s, L.scale_dword(e, I, H, rg2, k_step0, lane), 0)
    sw0_b = _ld1(r_s, L.scale_dword(e, I, H, rg0, k_step0 + 2, lane), 0)
    sw1_b = _ld1(r_s, L.scale_dword(e, I, H, rg2, k_step0 + 2, lane), 0)
    return ws, (sw0_a, sw1_a, sw0_b, sw1_b)


def _load_w2_4step_pair(r_w, r_s, e, rg0, k_step0, lane, wcm):
    """Load 4 K-steps (K=512) of `w2` + `w2s` for adjacent even/odd pair `(rg0, rg0+1)`:
    8 dwordx4 tiles + 2 scale dwords (both rgs share the same scale word) = 34 VGPRs."""
    rg1 = rg0 + 1
    ws = []
    for sk in range(4):
        st = k_step0 + sk
        ws.append(
            (
                _ld4(r_w, L.fp4_tile_dword(rg0, I, st, lane), wcm),
                _ld4(r_w, L.fp4_tile_dword(rg1, I, st, lane), wcm),
            )
        )
    sw_a = _ld1(r_s, L.scale_dword(e, H, I, rg0, k_step0, lane), 0)
    sw_b = _ld1(r_s, L.scale_dword(e, H, I, rg0, k_step0 + 2, lane), 0)
    return ws, (sw_a, sw_b)


@traced
def _ug_4w_mt(c, e, g0, g1, base_p, m_rem, mt):
    """High-ILP `ug_4w` (`mt * 16` tokens x 256 cols) with masked `r < m_rem` OOB DMA."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    a, rt = c["args"], c["rt"]
    pp = c["pp_lds"]
    pp_addr = fx.Int32(fx.ptrtoint(pp))
    tok_lds = c["tok_lds"]
    wcm = CM_NT if c.get("weight_nt", True) else 0

    n_k = 16 // mt
    n_stages = 64 // n_k
    n_sub = n_k // 4
    rows_mt = mt * 16

    nw = L.w1_expert_bytes()
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], c["local"] * I * (H // 32))
    r_x = rsrc(c["xq"], s * H)
    r_xs = rsrc(c["xqs"], s * H // 32)

    cc = lane % 8
    rr_w = lane // 8
    if const_expr(mt == 1):
        dma_sub = wave // 2
        dma_r = (wave % 2) * 8 + rr_w
        dma_live0 = dma_r < m_rem
        dma_src_c = cc ^ (((dma_r >> 2) & 3) << 1)
        tok_dma0 = fx.ptr_load(tok_lds + dma_r)
        dma_dst_w = (wave % 2) * 1024
        tok_dma1 = tok_dma0
        dma_src_c1 = dma_src_c
        dma_live1 = dma_live0
        sc_r = lane % 16
        sc_sk = wave * 4 + (lane // 16)
    elif const_expr(mt == 2):
        dma_r = wave * 8 + rr_w
        dma_live0 = dma_r < m_rem
        dma_src_c = cc ^ (((dma_r >> 2) & 3) << 1)
        tok_dma0 = fx.ptr_load(tok_lds + dma_r)
        dma_dst_w = wave * 1024
        tok_dma1 = tok_dma0
        dma_src_c1 = dma_src_c
        dma_live1 = dma_live0
        sc_r = lane % 32
        sc_sk = wave * 2 + (lane // 32)
    else:
        dma_r0 = wave * 8 + rr_w
        dma_r1 = 32 + wave * 8 + rr_w
        dma_live0 = dma_r0 < m_rem
        dma_live1 = dma_r1 < m_rem
        dma_src_c = cc ^ (((dma_r0 >> 2) & 3) << 1)
        dma_src_c1 = cc ^ (((dma_r1 >> 2) & 3) << 1)
        tok_dma0 = fx.ptr_load(tok_lds + dma_r0)
        tok_dma1 = fx.ptr_load(tok_lds + dma_r1)
        dma_dst_w = wave * 1024
        sc_r = lane
        sc_sk = wave
    sc_live = sc_r < m_rem
    tok_sc = fx.ptr_load(tok_lds + sc_r)

    def _issue_xq_stage(buf_c, j_st_c):
        sb = pp_addr + buf_c * UG_STAGE_BYTES
        k_st_base = j_st_c * n_k
        oob = fx.Int32(OOB_OFF)
        if const_expr(mt == 1):
            for kp in range_constexpr(8):
                sk = 2 * kp + dma_sub
                voff = dma_live0.select(
                    tok_dma0 * H + (k_st_base + sk) * 128 + dma_src_c * 16, oob
                )
                _dma_lds(r_x, sb + sk * 2048 + dma_dst_w, 16, voff, CM_DEV)
        elif const_expr(mt == 2):
            for sk in range_constexpr(8):
                voff = dma_live0.select(
                    tok_dma0 * H + (k_st_base + sk) * 128 + dma_src_c * 16, oob
                )
                _dma_lds(r_x, sb + sk * 4096 + dma_dst_w, 16, voff, CM_DEV)
        else:
            for sk in range_constexpr(4):
                voff0 = dma_live0.select(
                    tok_dma0 * H + (k_st_base + sk) * 128 + dma_src_c * 16, oob
                )
                voff1 = dma_live1.select(
                    tok_dma1 * H + (k_st_base + sk) * 128 + dma_src_c1 * 16, oob
                )
                _dma_lds(r_x, sb + sk * 8192 + dma_dst_w, 16, voff0, CM_DEV)
                _dma_lds(r_x, sb + sk * 8192 + 4096 + dma_dst_w, 16, voff1, CM_DEV)
        sc_voff = sc_live.select((tok_sc * 64 + k_st_base + sc_sk) * 4, oob)
        _dma_lds(r_xs, sb + 32768 + wave * 256, 4, sc_voff, CM_DEV)

    _issue_xq_stage(0, 0)
    cur_w = _load_w1_4step(r_w, r_s, e, g0, g1, 0, lane, wcm)
    wait_vmem()
    lds_barrier()

    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
        for _ in range(mt)
    ]
    ti = lane % 16
    gg = lane // 16
    swz = ((ti >> 2) & 3) << 1
    lo_c = (gg ^ swz) * 4
    hi_c = ((gg + 4) ^ swz) * 4
    vec4_i32 = fx.Vector.make_type(4, fx.Int32)
    step_words = mt * 512

    for j_st in range_constexpr(n_stages):
        buf = j_st & 1
        nxt_buf = 1 - buf
        st_w_base = buf * UG_STAGE_WORDS
        s_w_base = st_w_base + 8192

        for sb_i in range_constexpr(n_sub):
            if const_expr(sb_i == 0 and j_st + 1 < n_stages):
                _issue_xq_stage(nxt_buf, j_st + 1)
            nxt_k = j_st * n_k + (sb_i + 1) * 4
            if const_expr(nxt_k < 64):
                nxt_w = _load_w1_4step(r_w, r_s, e, g0, g1, nxt_k, lane, wcm)
            sched_barrier()

            ws, (sw0_a, sw1_a, sw0_b, sw1_b) = cur_w
            for sk_l in range_constexpr(4):
                sk = sb_i * 4 + sk_l
                x_b = st_w_base + sk * step_words
                s_b = s_w_base + sk * rows_mt
                sw0 = sw0_a if const_expr(sk_l < 2) else sw0_b
                sw1 = sw1_a if const_expr(sk_l < 2) else sw1_b
                b_off = (sk_l % 2) * 2
                sa0 = _code(sw0, b_off)
                sa1 = _code(sw0, b_off + 1)
                sa2 = _code(sw1, b_off)
                sa3 = _code(sw1, b_off + 1)
                w_step = ws[sk_l]
                for tm in range_constexpr(mt):
                    r = tm * 16 + ti
                    lo = fx.Vector(fx.ptr_load(pp + (x_b + r * 32 + lo_c), result_type=vec4_i32))
                    hi = fx.Vector(fx.ptr_load(pp + (x_b + r * 32 + hi_c), result_type=vec4_i32))
                    xb = fx.Vector.from_elements(
                        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                    )
                    sb = _code(fx.ptr_load(pp + (s_b + r)), gg)
                    accs[tm][0] = mfma_a4b8(w_step[0], xb, accs[tm][0], sa0, sb)
                    accs[tm][1] = mfma_a4b8(w_step[1], xb, accs[tm][1], sa1, sb)
                    accs[tm][2] = mfma_a4b8(w_step[2], xb, accs[tm][2], sa2, sb)
                    accs[tm][3] = mfma_a4b8(w_step[3], xb, accs[tm][3], sa3, sb)

            if const_expr(nxt_k < 64):
                cur_w = nxt_w

        if const_expr(j_st + 1 < n_stages):
            wait_vmem()
            lds_barrier()

    r_inter = rsrc(c["inter"], s * TOPK * I)
    r_inters = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)
    zero = fx.Float32(0.0)
    for tm in range_constexpr(mt):
        r = tm * 16 + ti
        live = r < m_rem
        pick = fx.ptr_load(rt["u_pick"] + (base_p + fx.min(r, m_rem - 1)))
        for pair, g_cur in ((0, g0), (1, g1)):
            a0 = accs[tm][2 * pair]
            a1 = accs[tm][2 * pair + 1]
            v0 = [fx.max(a0[d], zero) for d in range(4)]
            v0 = [x * x for x in v0]
            v1 = [fx.max(a1[d], zero) for d in range(4)]
            v1 = [x * x for x in v1]
            amax = fx.max(
                fx.max(fx.max(v0[0], v0[1]), fx.max(v0[2], v0[3])),
                fx.max(fx.max(v1[0], v1[1]), fx.max(v1[2], v1[3])),
            )
            amax = xred(xred(amax, 16, fx.max), 32, fx.max)
            code = e8m0(amax)
            w_lo = (fp8x2(v0[0], v0[1], code) | (fp8x2(v0[2], v0[3], code) << 16)) & 0x7F7F7F7F
            w_hi = (fp8x2(v1[0], v1[1], code) | (fp8x2(v1[2], v1[3], code) << 16)) & 0x7F7F7F7F
            if live:
                bo.buffer_store(
                    w_lo, r_inter, (pick * I + g_cur * 32) // 4 + gg, cache_modifier=CM_DEV
                )
                bo.buffer_store(
                    w_hi,
                    r_inter,
                    (pick * I + g_cur * 32 + 16) // 4 + gg,
                    cache_modifier=CM_DEV,
                )
                if gg == 0:
                    bo.buffer_store(
                        code, r_inters, pick * INTERS_WORDS + g_cur, cache_modifier=CM_DEV
                    )


@traced
def run_ug_4w(c, n_ut):
    """Balanced HOT-first per-XCD `ug_4w` queues (`ut = qx + 4 * k`): every XCD
    gets 1/4 of HOT tiles FIRST and 1/4 of tiny COLD tiles LAST while keeping
    all 16 `nb` items of each expert on ONE XCD's 4 MiB L2."""
    tid, wave, rt = c["tid"], c["wave"], c["rt"]
    my_xcd = uniform(read_xcd_id() & 3)
    for q_step in range_constexpr(4):
        qx = (my_xcd + q_step) & 3
        n_q_ut = (n_ut - qx + 3) // 4
        q_tot = (n_q_ut > 0).select(n_q_ut * UG_NB, fx.Int32(0))
        ctr_addr = c["ug_ctr"] + fx.Int64(qx) * 4
        if q_tot > 0:
            if tid == 0:
                fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"])
            gpu.barrier()
            loc_item = uniform(fx.ptr_load(c["rs"]))
            rs_par = fx.Int32(0)
            while loc_item < q_tot:
                ut = qx + 4 * (loc_item // UG_NB)
                nb = loc_item % UG_NB
                u = uniform(fx.ptr_load(rt["ut_u"] + ut))
                e = uniform(fx.ptr_load(rt["expert"] + u))
                base_p = uniform(fx.ptr_load(rt["ut_base"] + ut))
                m_rem = uniform(fx.ptr_load(rt["ut_cnt"] + ut))
                if tid == 0:
                    fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"] + (1 - rs_par))
                if tid < M_TILE:
                    p = fx.ptr_load(rt["u_pick"] + (base_p + fx.min(tid, m_rem - 1)))
                    fx.ptr_store(p // TOPK, c["tok_lds"] + tid)
                lds_barrier()
                nb_rot = (nb + e) & (UG_NB - 1)
                g_base = nb_rot * 8
                g0 = g_base + 2 * wave
                g1 = g0 + 1
                if m_rem <= TILE_M:
                    _ug_4w_mt(c, e, g0, g1, base_p, m_rem, 1)
                else:
                    if m_rem <= 2 * TILE_M:
                        _ug_4w_mt(c, e, g0, g1, base_p, m_rem, 2)
                    else:
                        _ug_4w_mt(c, e, g0, g1, base_p, m_rem, 4)
                wait_vmem()
                gpu.barrier()
                if tid == 0:
                    atomic_add(c["ready_g"] + fx.Int64(ut) * 256, 1)
                rs_par = 1 - rs_par
                loc_item = uniform(fx.ptr_load(c["rs"] + rs_par))


@traced
def _down_epilogue_4w_n128(c, accs, cb, rg0, base_p, m_rem, mt):
    """0-LDS BF16 epilogue for 2 rgs/wave (`rg0`, `rg0+1`) -> compact global
    `y_scr[p_idx, H/2]` (`CM_DEV`) + deterministic wave-order `ssqe[pick * 64 + cb]`."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    ti = lane % 16
    gg = lane // 16
    pick_lds = c["tok_lds"]
    r_y = rsrc(c["y_scr"], s * TOPK * (H // 2) * 4)
    ssq_w = c["ssq_w"]
    rg1 = rg0 + 1
    for tm in range_constexpr(mt):
        r = tm * 16 + ti
        live = r < m_rem
        p_idx = base_p + r
        a0, a1 = accs[tm][0], accs[tm][1]
        y0, y1, y2, y3 = (
            bf16_round(a0[0]),
            bf16_round(a0[1]),
            bf16_round(a0[2]),
            bf16_round(a0[3]),
        )
        z0, z1, z2, z3 = (
            bf16_round(a1[0]),
            bf16_round(a1[1]),
            bf16_round(a1[2]),
            bf16_round(a1[3]),
        )
        if live:
            bo.buffer_store(
                fx.Vector.from_elements(
                    [bf16_pair(y0, y1).bitcast(fx.Int32), bf16_pair(y2, y3).bitcast(fx.Int32)],
                    fx.Int32,
                ),
                r_y,
                p_idx * (H // 2) + rg0 * 8 + 2 * gg,
                cache_modifier=CM_DEV,
            )
            bo.buffer_store(
                fx.Vector.from_elements(
                    [bf16_pair(z0, z1).bitcast(fx.Int32), bf16_pair(z2, z3).bitcast(fx.Int32)],
                    fx.Int32,
                ),
                r_y,
                p_idx * (H // 2) + rg1 * 8 + 2 * gg,
                cache_modifier=CM_DEV,
            )
        sq = (
            (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3)
            + (z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3)
        )
        sq = xred(xred(sq, 16, _add), 32, _add)
        if (gg == 0) & live:
            fx.ptr_store(sq, ssq_w + (wave * M_TILE + r))
    wait_vmem()
    gpu.barrier()
    if tid < m_rem:
        pick = fx.ptr_load(pick_lds + tid)
        sq_tot = (
            fx.ptr_load(ssq_w + tid)
            + fx.ptr_load(ssq_w + (M_TILE + tid))
            + fx.ptr_load(ssq_w + (2 * M_TILE + tid))
            + fx.ptr_load(ssq_w + (3 * M_TILE + tid))
        )
        c["put"](c["ssqe"], pick * DN_NB + cb, sq_tot)


@traced
def _down_4w_mt1_resident(c, e, cb, rg0, w2_b0, base_p, m_rem):
    """FULL-K RESIDENT `INTER` (`I=4096` = 72 KiB, 1 barrier, masked `r < m_rem` OOB DMA)
    + 8 x 4-step (`K=512`) double-buffered `w2` pair batches (`N_TILE_DN = 128`)."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    pp = c["pp_lds"]
    pp_addr = fx.Int32(fx.ptrtoint(pp))
    pick_lds = c["tok_lds"]
    wcm = CM_NT if c.get("weight_nt", True) else 0

    nw = L.w2_expert_bytes()
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], c["local"] * H * (I // 32))
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)

    cc = lane % 8
    rr_w = lane // 8
    dma_sub = wave // 2
    dma_r = (wave % 2) * 8 + rr_w
    dma_live = dma_r < m_rem
    dma_src_c = cc ^ (((dma_r >> 2) & 3) << 1)
    pk_dma0 = fx.ptr_load(pick_lds + dma_r)
    dma_dst_w = (wave % 2) * 1024
    sc_r = lane % 16
    sc_live = sc_r < m_rem
    pk_sc = fx.ptr_load(pick_lds + sc_r)
    oob = fx.Int32(OOB_OFF)

    for kp in range_constexpr(16):
        sk = 2 * kp + dma_sub
        voff = dma_live.select(pk_dma0 * I + sk * 128 + dma_src_c * 16, oob)
        _dma_lds(r_i, pp_addr + sk * 2048 + dma_dst_w, 16, voff, CM_DEV)
    for sr in range_constexpr(2):
        sk = sr * 16 + wave * 4 + (lane // 16)
        svoff = sc_live.select((pk_sc * INTERS_WORDS + sk * 4) * 4, oob)
        _dma_lds(r_is, pp_addr + 65536 + sr * 4096 + wave * 1024, 16, svoff, CM_DEV)
    wait_vmem()
    lds_barrier()

    acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
    acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
    ti = lane % 16
    gg = lane // 16
    swz = ((ti >> 2) & 3) << 1
    lo_c = (gg ^ swz) * 4
    hi_c = ((gg + 4) ^ swz) * 4
    vec4_i32 = fx.Vector.make_type(4, fx.Int32)

    cur_w = w2_b0
    for b in range_constexpr(8):
        if const_expr(b + 1 < 8):
            nxt_w = _load_w2_4step_pair(r_w, r_s, e, rg0, (b + 1) * 4, lane, wcm)
        sched_barrier()
        ws, (sw_a, sw_b) = cur_w
        for sk_l in range_constexpr(4):
            sk = b * 4 + sk_l
            x_b = sk * 512 + ti * 32
            lo = fx.Vector(fx.ptr_load(pp + (x_b + lo_c), result_type=vec4_i32))
            hi = fx.Vector(fx.ptr_load(pp + (x_b + hi_c), result_type=vec4_i32))
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sb = fx.ptr_load(pp + (16384 + (sk * 16 + ti) * 4 + gg))
            sw = sw_a if const_expr(sk_l < 2) else sw_b
            b_off = (sk_l % 2) * 2
            sa0 = _code(sw, b_off)
            sa1 = _code(sw, b_off + 1)
            acc0 = mfma_a4b8(ws[sk_l][0], xb, acc0, sa0, sb)
            acc1 = mfma_a4b8(ws[sk_l][1], xb, acc1, sa1, sb)
        if const_expr(b + 1 < 8):
            cur_w = nxt_w

    _down_epilogue_4w_n128(c, [[acc0, acc1]], cb, rg0, base_p, m_rem, 1)


@traced
def _down_4w_mt_pingpong(c, e, cb, rg0, w2_b0, base_p, m_rem, mt):
    """High-ILP 2-stage ping-pong `down_4w` (`N_TILE_DN = 128`) for `mt=2` (K_DN=1024,
    4 stages) and `mt=4` (K_DN=512, 8 stages) with masked `r < m_rem` OOB DMA."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    a = c["args"]
    pp = c["pp_lds"]
    pp_addr = fx.Int32(fx.ptrtoint(pp))
    pick_lds = c["tok_lds"]
    wcm = CM_NT if c.get("weight_nt", True) else 0

    n_k = 16 // mt
    n_stages = 32 // n_k
    n_sub = n_k // 4
    rows_mt = mt * 16
    step_words = mt * 512

    nw = L.w2_expert_bytes()
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], c["local"] * H * (I // 32))
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)

    cc = lane % 8
    rr_w = lane // 8
    if const_expr(mt == 2):
        dma_r = wave * 8 + rr_w
        dma_live0 = dma_r < m_rem
        dma_src_c = cc ^ (((dma_r >> 2) & 3) << 1)
        pk_dma0 = fx.ptr_load(pick_lds + dma_r)
        pk_dma1 = pk_dma0
        dma_src_c1 = dma_src_c
        dma_live1 = dma_live0
        sc_r = lane % 32
        sc_sk = wave * 2 + (lane // 32)
    else:
        dma_r0 = wave * 8 + rr_w
        dma_r1 = 32 + wave * 8 + rr_w
        dma_live0 = dma_r0 < m_rem
        dma_live1 = dma_r1 < m_rem
        dma_src_c = cc ^ (((dma_r0 >> 2) & 3) << 1)
        dma_src_c1 = cc ^ (((dma_r1 >> 2) & 3) << 1)
        pk_dma0 = fx.ptr_load(pick_lds + dma_r0)
        pk_dma1 = fx.ptr_load(pick_lds + dma_r1)
        sc_r = lane
        sc_sk = wave
    sc_live = sc_r < m_rem
    pk_sc = fx.ptr_load(pick_lds + sc_r)

    def _issue_inter_stage(buf_c, j_st_c):
        sb = pp_addr + buf_c * DN_STAGE_BYTES
        k_st_base = j_st_c * n_k
        oob = fx.Int32(OOB_OFF)
        if const_expr(mt == 2):
            for sk in range_constexpr(8):
                voff = dma_live0.select(
                    pk_dma0 * I + (k_st_base + sk) * 128 + dma_src_c * 16, oob
                )
                _dma_lds(r_i, sb + sk * 4096 + wave * 1024, 16, voff, CM_DEV)
        else:
            for sk in range_constexpr(4):
                voff0 = dma_live0.select(
                    pk_dma0 * I + (k_st_base + sk) * 128 + dma_src_c * 16, oob
                )
                voff1 = dma_live1.select(
                    pk_dma1 * I + (k_st_base + sk) * 128 + dma_src_c1 * 16, oob
                )
                _dma_lds(r_i, sb + sk * 8192 + wave * 1024, 16, voff0, CM_DEV)
                _dma_lds(r_i, sb + sk * 8192 + 4096 + wave * 1024, 16, voff1, CM_DEV)
        svoff = sc_live.select(
            (pk_sc * INTERS_WORDS + (k_st_base + sc_sk) * 4) * 4, oob
        )
        _dma_lds(r_is, sb + 32768 + wave * 1024, 16, svoff, CM_DEV)

    _issue_inter_stage(0, 0)
    cur_w = w2_b0
    wait_vmem()
    lds_barrier()

    accs = [
        [fx.Vector.filled(4, 0.0, fx.Float32), fx.Vector.filled(4, 0.0, fx.Float32)]
        for _ in range(mt)
    ]
    ti = lane % 16
    gg = lane // 16
    swz = ((ti >> 2) & 3) << 1
    lo_c = (gg ^ swz) * 4
    hi_c = ((gg + 4) ^ swz) * 4
    vec4_i32 = fx.Vector.make_type(4, fx.Int32)

    for j_st in range_constexpr(n_stages):
        buf = j_st & 1
        nxt_buf = 1 - buf
        st_w_base = buf * DN_STAGE_WORDS
        s_w_base = st_w_base + 8192
        for sb_i in range_constexpr(n_sub):
            if const_expr(sb_i == 0 and j_st + 1 < n_stages):
                _issue_inter_stage(nxt_buf, j_st + 1)
            nxt_k = j_st * n_k + (sb_i + 1) * 4
            if const_expr(nxt_k < 32):
                nxt_w = _load_w2_4step_pair(r_w, r_s, e, rg0, nxt_k, lane, wcm)
            sched_barrier()

            ws, (sw_a, sw_b) = cur_w
            for sk_l in range_constexpr(4):
                sk = sb_i * 4 + sk_l
                x_b = st_w_base + sk * step_words
                sw = sw_a if const_expr(sk_l < 2) else sw_b
                b_off = (sk_l % 2) * 2
                sa0 = _code(sw, b_off)
                sa1 = _code(sw, b_off + 1)
                t0_k, t1_k = ws[sk_l]
                for tm in range_constexpr(mt):
                    r = tm * 16 + ti
                    lo = fx.Vector(fx.ptr_load(pp + (x_b + r * 32 + lo_c), result_type=vec4_i32))
                    hi = fx.Vector(fx.ptr_load(pp + (x_b + r * 32 + hi_c), result_type=vec4_i32))
                    xb = fx.Vector.from_elements(
                        [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                    )
                    sb = fx.ptr_load(pp + (s_w_base + (sk * rows_mt + r) * 4 + gg))
                    accs[tm][0] = mfma_a4b8(t0_k, xb, accs[tm][0], sa0, sb)
                    accs[tm][1] = mfma_a4b8(t1_k, xb, accs[tm][1], sa1, sb)

            if const_expr(nxt_k < 32):
                cur_w = nxt_w

        if const_expr(j_st + 1 < n_stages):
            wait_vmem()
            lds_barrier()

    _down_epilogue_4w_n128(c, accs, cb, rg0, base_p, m_rem, mt)


@traced
def run_down_4w(c, n_ut):
    """Dynamic `N_TILE_DN = 128` (`64` col blocks) `down_4w` with balanced HOT-first
    per-XCD queues (`ug_ctr[4..7]`) + `READY[ut]` overlap."""
    tid, lane, wave, rt = c["tid"], c["lane"], c["wave"], c["rt"]
    a = c["args"]
    wcm = CM_NT if c.get("weight_nt", True) else 0
    nw = L.w2_expert_bytes()
    r_s = rsrc(a["w2s"], c["local"] * H * (I // 32))
    r_rdy = rsrc(c["ready_g"])
    my_xcd = uniform(read_xcd_id() & 3)

    for q_step in range_constexpr(4):
        qx = (my_xcd + q_step) & 3
        n_q_ut = (n_ut - qx + 3) // 4
        q_tot = (n_q_ut > 0).select(n_q_ut * DN_NB, fx.Int32(0))
        ctr_addr = c["ug_ctr"] + fx.Int64(4 + qx) * 4
        if q_tot > 0:
            if tid == 0:
                fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"])
            gpu.barrier()
            loc_item = uniform(fx.ptr_load(c["rs"]))
            rs_par = fx.Int32(0)
            while loc_item < q_tot:
                ut = qx + 4 * (loc_item // DN_NB)
                cb_raw = loc_item % DN_NB
                u = uniform(fx.ptr_load(rt["ut_u"] + ut))
                e = uniform(fx.ptr_load(rt["expert"] + u))
                base_p = uniform(fx.ptr_load(rt["ut_base"] + ut))
                m_rem = uniform(fx.ptr_load(rt["ut_cnt"] + ut))
                if tid == 0:
                    fx.ptr_store(atomic_add(ctr_addr, 1), c["rs"] + (1 - rs_par))
                cb = (cb_raw + e) & (DN_NB - 1)
                rg0 = cb * 8 + wave * 2
                r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
                w2_b0 = _load_w2_4step_pair(r_w, r_s, e, rg0, 0, lane, wcm)

                if tid < M_TILE:
                    fx.ptr_store(
                        fx.ptr_load(rt["u_pick"] + (base_p + fx.min(tid, m_rem - 1))),
                        c["tok_lds"] + tid,
                    )
                if tid == 0:
                    _spin(
                        lambda: fx.Int32(
                            bo.buffer_load(
                                r_rdy,
                                ut * 64,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=CM_DEV,
                            )
                        ),
                        lambda v: v < UG_NB,
                    )
                gpu.barrier()

                if m_rem <= TILE_M:
                    _down_4w_mt1_resident(c, e, cb, rg0, w2_b0, base_p, m_rem)
                else:
                    if m_rem <= 2 * TILE_M:
                        _down_4w_mt_pingpong(c, e, cb, rg0, w2_b0, base_p, m_rem, 2)
                    else:
                        _down_4w_mt_pingpong(c, e, cb, rg0, w2_b0, base_p, m_rem, 4)

                rs_par = 1 - rs_par
                loc_item = uniform(fx.ptr_load(c["rs"] + rs_par))


@traced
def stage_enorm_4w(c):
    """1-wave per-expert output RMSNorm (`DN_NB = 64` partials -> 0 LDS, 0 barriers)."""
    s, tid, rt, local, blocks = c["S"], c["tid"], c["rt"], c["local"], c["blocks"]
    if tid < DN_NB:
        for q in range_constexpr(-(-(s * TOPK) // blocks)):
            p = c["bid"] + blocks * q
            t, k = p // TOPK, p % TOPK
            le = (
                fx.ptr_load(rt["route"] + (fx.min(t, s - 1) * 2 * TOPK + k))
                - c["rank"] * local
            )
            if (p < s * TOPK) & (le >= 0) & (le < local):
                v = c["poll"]([(c["ssqe"], p * DN_NB + tid, 1)])[0][0].bitcast(
                    fx.Float32
                )
                tot = wave_sum(v)
                if tid == 0:
                    c["put"](
                        c["rstd"],
                        p,
                        hw_rsq(tot * fx.Float32(1.0 / H) + fx.Float32(c["eps"])),
                    )


def _combine_load_batch_4w(c, r_en, r_y, p0, parts_per_pass, half_thr, t0=0):
    """Batch ALL `k=0..7` `enorm` AND `y_scr` loads in parallel (7/8 remote picks
    hardware-dropped via OOB offset)."""
    tid, bid, rt, local, blocks = c["tid"], c["bid"], c["rt"], c["local"], c["blocks"]
    p_idx_lds = c["p_idx_lds"]
    act = tid < parts_per_pass * half_thr
    tc = fx.min(tid, parts_per_pass * half_thr - 1)
    part = p0 + tc // half_thr
    rem = tc % half_thr
    t, rp = t0 + rem // (ROWS // 2), rem % (ROWS // 2)
    rgd = bid + blocks * part
    oob = fx.Int32(0x1FFFFFFE)
    scs = []
    yws = []
    p_idxs = []
    for k in range_constexpr(TOPK):
        le = fx.ptr_load(rt["route"] + (t * 2 * TOPK + k)) - c["rank"] * local
        p_idx = fx.ptr_load(p_idx_lds + (t * TOPK + k))
        mine = act & (p_idx >= 0)
        sv = fx.Vector(
            bo.buffer_load(
                r_en,
                mine.select(le * H + rgd * ROWS + 2 * rp, oob),
                vec_width=2,
                dtype=T.f32,
            )
        )
        yw = fx.Int32(
            bo.buffer_load(
                r_y,
                mine.select(p_idx * (H // 2) + rgd * 8 + rp, oob),
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        scs.append([sv[0], sv[1]])
        yws.append(yw)
        p_idxs.append(p_idx)
    return act, part, t, rp, rgd, scs, yws, p_idxs


@traced
def stage_combine_4w(c):
    """4-wave batched combine reading compact `y_scr[p_idx, H/2]` -> `ar23_in[S..2S)`."""
    s, tid, local, blocks = c["S"], c["tid"], c["local"], c["blocks"]
    a = c["args"]
    down_per = 4
    t_chunk = min(s, THREADS_M // (ROWS // 2))  # 32 tokens/pass
    r_en = rsrc(a["enorm"], local * H * 4)
    r_y = rsrc(c["y_scr"], s * TOPK * (H // 2) * 4)

    # Poll every local pick's rstd -> LDS (all 4 waves)
    for q in range_constexpr(-(-(s * TOPK) // THREADS_M)):
        idx = tid + THREADS_M * q
        if idx < s * TOPK:
            if fx.ptr_load(c["p_idx_lds"] + idx) >= 0:
                r = c["poll"]([(c["rstd"], idx, 1)])[0][0]
                fx.ptr_store(r.bitcast(fx.Float32), c["rstd_lds"] + idx)
    gpu.barrier()

    for t0 in range_constexpr(0, s, t_chunk):
        t_cnt = min(t_chunk, s - t0)
        half_thr = (ROWS // 2) * t_cnt
        parts_per_pass = (
            down_per
            if down_per * half_thr <= THREADS_M
            else (2 if 2 * half_thr <= THREADS_M else 1)
        )
        for p0 in range_constexpr(0, down_per, parts_per_pass):
            act, part, t, rp, rgd, scs, yws, p_idxs = _combine_load_batch_4w(
                c, r_en, r_y, p0, parts_per_pass, half_thr, t0=t0
            )
            if act:
                acc0 = fx.Float32(0.0)
                acc1 = fx.Float32(0.0)
                for k in range_constexpr(TOPK):
                    if p_idxs[k] >= 0:
                        r = fx.ptr_load(c["rstd_lds"] + (t * TOPK + k))
                        wt = pick_weight(c, t, k)
                        y0, y1 = bf2_f32(yws[k])
                        acc0 = acc0 + bf16_round(y0 * r * scs[k][0]) * wt
                        acc1 = acc1 + bf16_round(y1 * r * scs[k][1]) * wt
                AR.push(
                    c,
                    "ar3",
                    t,
                    rgd * ROWS + 2 * rp,
                    [bf16_round(acc0), bf16_round(acc1)],
                )
            sched_barrier()


_BUILT_HM: dict = {}


def build_hm(key):
    if key in _BUILT_HM:
        return _BUILT_HM[key]
    from vllm.models.ergo.amd.mono.layer import (
        BUFFERS,
        MAILBOXES,
        PCIE_BUFFERS,
        PCIE_MAILBOXES,
        PROF_SLOTS,
        SPLIT_BUFFERS,
        _prof_mark,
        scratch_layout,
        step_tag,
        use_fused_ar2,
    )

    s, tp, blocks = key.tokens, key.tp, key.blocks
    L.need(
        key.pcie_ar and tp == 8 and blocks == 128 and not key.tpx,
        "Split-Mono HM requires 128-CU TP8 PCIe AR without TPX",
    )
    L.need(1 <= s <= S_MAX, f"HM tokens {s} out of range 1..{S_MAX}")

    local = L.local(tp)
    sp = L.s_pad(s)
    scr = scratch_layout(s, tp, blocks, pcie_ar=True, split_mono=True)
    so = R.sched_offsets(s, local, M_TILE)
    mut = so["max_ut"]

    @fx.struct
    class PpLdsM:
        pp: fx.Array[fx.Int32, PP_WORDS, 16]

    @fx.struct
    class ArLdsM:
        ar: fx.Array[fx.Float32, PP_WORDS, 16]

    @fx.union
    class PpUnion:
        pp: PpLdsM
        ar: ArLdsM

    @fx.struct
    class SmemM:
        hdr: fx.Array[fx.Int32, 4, 16]
        rs: fx.Array[fx.Int32, 16, 16]
        tok_lds: fx.Array[fx.Int32, M_TILE, 16]
        ssq_w: fx.Array[fx.Float32, WAVES_M * M_TILE, 16]
        route: fx.Array[fx.Int32, sp * 2 * TOPK, 16]
        expert: fx.Array[fx.Int32, local, 16]
        u_off: fx.Array[fx.Int32, local + 4, 16]
        ut_u: fx.Array[fx.Int32, mut, 16]
        ut_base: fx.Array[fx.Int32, mut, 16]
        ut_cnt: fx.Array[fx.Int32, mut, 16]
        u_pick: fx.Array[fx.Int32, s * TOPK, 16]
        p_idx_of: fx.Array[fx.Int32, s * TOPK, 16]
        rstd: fx.Array[fx.Float32, s * TOPK, 16]

    lds_need = dsl_size_of(SmemM) + dsl_size_of(PpUnion)
    L.need(lds_need <= LDS_BYTES, f"HM LDS {lds_need} B exceeds {LDS_BYTES} B")

    xcd_mask = (
        (0b0101 if s > L.TILE_M else 15)
        if key.pcie_ar_xcd_mask == 0
        else key.pcie_ar_xcd_mask
    )
    fused_ar2 = use_fused_ar2(key)

    keyed = key_tuple(key, SOURCES)
    name = f"ergo_split_hm_4w_tp{tp}_s{s}_b{blocks}"
    name += "_ar2bf16" if key.pcie_ar2_bf16 else ""
    name += "_nont" if not key.weight_nt else ""
    name += "_prof" if key.profile_stages else ""
    name += "_noxcdrel" if not key.pcie_ar_xcd_release else ""
    name += f"_xm{xcd_mask}" if xcd_mask != 15 else ""
    name += "_far2" if fused_ar2 else ""

    @flyc.kernel(name=name, known_block_size=[THREADS_M, 1, 1])
    def khm(
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        enorm: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(SmemM).peek()
        st_pp = alloc.allocate(PpUnion)
        mb = Mailbox(step_tag(epoch, layer))
        own = ld_ptr64(peers, rank)
        with guard.scope(
            guard.Guard(
                epoch,
                own=own,
                peers=peers,
                rank=rank,
                npes=tp,
                flags_offset=FLAGS_OFF,
            )
        ):
            c: dict[str, Any] = {
                "S": s,
                "s_pad": sp,
                "threads": THREADS_M,
                "tp": tp,
                "blocks": blocks,
                "pcie_ar": True,
                "pcie_ar2_bf16": key.pcie_ar2_bf16,
                "pcie_ar_xcd_release": key.pcie_ar_xcd_release,
                "pcie_ar_xcd_mask": xcd_mask,
                "fused_ar2": fused_ar2,
                "weight_nt": key.weight_nt,
                "pcie_ar_cap": key.pcie_ar_cap,
                "prof_en": False,
                "prof_slots": PROF_SLOTS,
                "local": local,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rank": rank,
                "eps": key.eps,
                "put": mb.put,
                "poll": mb.poll,
                "rs": lds.rs.ptr,
                "tok_lds": lds.tok_lds.ptr,
                "ssq_w": lds.ssq_w.ptr,
                "p_idx_lds": lds.p_idx_of.ptr,
                "rstd_lds": lds.rstd.ptr,
                "pp_lds": st_pp.pp.peek().pp.ptr,
                "ar_lds": st_pp.ar.peek().ar.ptr,
                "ar_lds_words": PP_WORDS,
                "rt": {
                    "route": lds.route.ptr,
                    "expert": lds.expert.ptr,
                    "u_off": lds.u_off.ptr,
                    "ut_u": lds.ut_u.ptr,
                    "ut_base": lds.ut_base.ptr,
                    "ut_cnt": lds.ut_cnt.ptr,
                    "u_pick": lds.u_pick.ptr,
                },
                "args": {
                    "w13": w13,
                    "w13s": w13s,
                    "w2": w2,
                    "w2s": w2s,
                    "enorm": enorm,
                },
            }
            for region in MAILBOXES + PCIE_MAILBOXES:
                c[region] = sreg(scratch, scr[region][0], region)
            for buf in BUFFERS + PCIE_BUFFERS + SPLIT_BUFFERS:
                c[buf] = scratch + fx.Int64(scr[buf][0])
            c["peers_tab"] = peers
            c["epoch"] = epoch
            c["pcie_ctr_idx"] = guard.GUARD_WORDS + blocks
            c["pcie_slot_bytes"] = AR_PCIE.slot_bytes(2 * S_MAX)
            seq0 = AR_PCIE.read_seq(c)

            prof = key.profile_stages
            _prof_mark(c, prof, 8)

            # 1. Bulk-load `route_g` + `sched_g` into LDS & build `p_idx_of` (< 1 us)
            r_rg = rsrc(c["route_g"], s * 2 * TOPK * 4)
            n4_r = s * (2 * TOPK) // 4
            for i in range_constexpr((n4_r + THREADS_M - 1) // THREADS_M):
                e = tid + THREADS_M * i
                if e < n4_r:
                    fx.ptr_store(_ld4(r_rg, e * 4, CM_DEV), lds.route.ptr + e * 4)
            r_sg = rsrc(c["sched_g"], so["total_words"] * 4)
            if tid < 4:
                fx.ptr_store(_ld1(r_sg, tid, CM_DEV), lds.hdr.ptr + tid)
            if tid < local:
                fx.ptr_store(_ld1(r_sg, so["expert"] + tid, CM_DEV), lds.expert.ptr + tid)
            if tid < local + 1:
                fx.ptr_store(_ld1(r_sg, so["u_off"] + tid, CM_DEV), lds.u_off.ptr + tid)
            for i in range_constexpr((mut + THREADS_M - 1) // THREADS_M):
                e = tid + THREADS_M * i
                if e < mut:
                    fx.ptr_store(_ld1(r_sg, so["ut_u"] + e, CM_DEV), lds.ut_u.ptr + e)
                    fx.ptr_store(_ld1(r_sg, so["ut_base"] + e, CM_DEV), lds.ut_base.ptr + e)
                    fx.ptr_store(_ld1(r_sg, so["ut_cnt"] + e, CM_DEV), lds.ut_cnt.ptr + e)
            n4_p = (s * TOPK) // 4
            neg4 = fx.Vector.filled(4, -1, fx.Int32)
            for i in range_constexpr((n4_p + THREADS_M - 1) // THREADS_M):
                e = tid + THREADS_M * i
                if e < n4_p:
                    fx.ptr_store(
                        _ld4(r_sg, so["u_pick"] + e * 4, CM_DEV),
                        lds.u_pick.ptr + e * 4,
                    )
                    fx.ptr_store(neg4, lds.p_idx_of.ptr + e * 4)
            gpu.barrier()
            n_ut = uniform(fx.ptr_load(lds.hdr.ptr + 1))
            tot_picks = uniform(fx.ptr_load(lds.hdr.ptr + 2))
            for i in range_constexpr((s * TOPK + THREADS_M - 1) // THREADS_M):
                idx = tid + THREADS_M * i
                if idx < tot_picks:
                    pk = fx.ptr_load(lds.u_pick.ptr + idx)
                    fx.ptr_store(fx.Int32(idx), lds.p_idx_of.ptr + pk)
            lds_barrier()
            _prof_mark(c, prof, 9)

            # Zero HA's claim slot (slot 0) safely after HA exited
            AR_PCIE.zero_claim_slot(c, 0)
            # 2. Overlapped early-RS-only AR2 on 16 fast-IOD XCD {0, 2} CTAs
            AR_PCIE.run_addr(
                c,
                c["ar23_in"],
                c["ar23_out"],
                None,
                None,
                s,
                seq0 + 1,
                zero_copy=True,
                ar_cap=16,
                rs_only_ssq=fused_ar2,
                skip_rdy_wait=True,
                atomic_claim_slot=1,
            )
            _prof_mark(c, prof, 10)

            # 3. High-ILP 4-wave 512-reg AGPR `ug_4w` + dynamic `N=128` `down_4w`
            run_ug_4w(c, n_ut)
            _prof_mark(c, prof, 11)
            run_down_4w(c, n_ut)
            _prof_mark(c, prof, 12)

            # 4. 1-wave `enorm_4w` + batched `combine_4w` -> ar23_in[S..2S)
            stage_enorm_4w(c)
            _prof_mark(c, prof, 13)
            stage_combine_4w(c)
            _prof_mark(c, prof, 14)

    @flyc.jit
    def launch_hm(
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        enorm: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        khm(
            w13,
            w13s,
            w2,
            w2s,
            enorm,
            scratch,
            peers,
            rank,
            epoch,
            layer,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{THREADS_M},{THREADS_M}",
            },
        ).launch(grid=(blocks,), block=(THREADS_M,), stream=stream)

    _BUILT_HM[key] = launch_hm
    return launch_hm
