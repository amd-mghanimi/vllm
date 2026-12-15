"""Activation-sparse MoE stage 2 for Ergo on gfx950 in FlyDSL, v3 = v2 + P micro-steps in flight.

v2 (wave split-K, dwordx4 loads), measured: still ~2 TB/s, because each wave has ONE micro-step of loads
in flight (4 KB of W2 per wave, ~4 MB across the GPU at T = 9; Little: ~12 MB needed for 8 TB/s at ~1.5 us).
v3 issues the index loads, then every W2 / scale / A load of P consecutive micro-steps of the wave, then
computes them: 2 memory latencies per round of P steps instead of per step. P = ERGO_SPARSE_DOWN_P.

v2 text follows.


Why v2. v0/v1 spend a whole work-group on one 128-pair K tile at a time: index load -> weight load ->
convert -> MFMA is a dependent chain with nothing to overlap it, and with only ~4 tiles per work-group
(a block keeps ~20-40% of 2048 pairs) latency, not bandwidth, sets the time (v1 cut load instructions
5x and gained 6%).

v2 gives each of the 4 waves its own slice of the K walk instead of its own slice of N:

* The compact pair list of sorted block b is cut into micro-steps of 16 pairs (32 channels = one MFMA
  K step). Wave w takes micro-steps u = w, w + 4, w + 8, ...: chains are ~4x shorter and independent,
  there is no barrier in the main loop.
* A comes straight from the interleaved compact activations (`acomp[b * BM + m, 2p + {0, 1}]`) into the
  MFMA operand: lane (m = lane % 16, q = lane // 16) loads 16 bytes = channels 32 u + 8 q .. + 7, no LDS.
* Every wave owns all 256 columns of the tile (16 accumulator slots of 16x16). The W2 copy stores columns
  permuted (`_permute_cols(x, 16)` in sparse_down.py): stored n_slot * 16 + ni <-> actual ni * 16 + n_slot,
  so a lane reads its 16 columns of a kept pair as ONE dwordx4 (weights) and one dwordx4 (E8M0 scales).
* The 4 partial accumulators are summed through LDS (fp32, fixed order, deterministic), each wave then
  holds the sum for its 4 slots in aiter's epilogue layout (wave w, slot J -> columns
  64 w + 16 J + n_slot) and aiter's `_reduce_bf16_epilog` writes the rows.

BM must be 16 (decode steps: block_m is 16 below 2048 routes).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.gemm2 import _reduce_bf16_epilog
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import (
    _global_i32_at,
    _mma_bf16,
    _raw,
)

PAIRTILE = 256
NC = 16  # accumulator column slots per lane: the whole 256-column tile
WAVES = 4


@functools.cache
def compile_sparse_gemm2_v3(*, BM, N_OUT, K, TOPK, P=3):
    TILE_N = PAIRTILE
    assert BM == 16 and N_OUT % TILE_N == 0 and K % 32 == 0
    num_n_blocks = N_OUT // TILE_N
    half_k = K // 2
    ROW_DW = PAIRTILE // 4  # dwords per pair row of the copy
    lds_bytes = max(WAVES * NC * 64 * 4 * 4, BM * TILE_N * 2)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"ergo_sparse_gemm2_v3_h{N_OUT}_i{K}_bm{BM}_p{P}",
        known_block_size=[256, 1, 1],
    )
    def sparse_gemm2_kernel(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_ones: fx.Int64,
        arg_idx: fx.Int64,
        arg_cnt: fx.Int64,
        i32_M: fx.Int32,
        arg_out: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        lane = tx % 64
        wave = rocdl.readfirstlane(T.i32, tx // 64)
        lane_div_16 = lane // fx.Int32(16)
        lane_mod_16 = lane % fx.Int32(16)
        total_m_blocks = _global_i32_at(arg_cumsum, fx.Int32(0)) // fx.Int32(BM)
        m_block = bx // fx.Int32(num_n_blocks)
        n_block = bx % fx.Int32(num_n_blocks)

        if m_block < total_m_blocks:
            e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block)))
            cnt = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_cnt, m_block)))
            m_row = m_block * fx.Int32(BM)

            a_p = global_typed_ptr(arg_a, T.i32, align=16)
            w_p = global_typed_ptr(arg_w, T.i32, align=16)
            s_p = global_typed_ptr(arg_ws, T.i32, align=16)
            idx_p = global_typed_ptr(arg_idx, T.i32, align=16)
            w_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(half_k * ROW_DW)
            s_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(K // 32 * ROW_DW)
            idx_base = m_block * fx.Int32(half_k)
            col_dw = lane_mod_16 * fx.Int32(4)  # 16 stored columns of this lane's n_slot
            a_row_dw = (m_row + lane_mod_16) * fx.Int32(K // 2)

            accm = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(NC)]
            zero4 = fx.full(4, 0.0, fx.Float32)
            for ni in range_constexpr(NC):
                accm[ni].store(zero4)
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
            vec2_bf16 = T.vec(2, T.bf16)
            vec4_i32 = T.vec(4, T.i32)

            n_micro = (cnt + fx.Int32(15)) // fx.Int32(16)
            # This wave's micro-steps are u = wave + 4 s, s = 0 .. s_total - 1.
            s_total = (n_micro + fx.Int32(WAVES - 1) - wave) // fx.Int32(WAVES)
            n_rounds = (s_total + fx.Int32(P - 1)) // fx.Int32(P)
            for r in range(0, n_rounds, 1):
                r32 = fx.Int32(r)
                valid, p0s, jvs = [], [], []
                for i in range_constexpr(P):
                    sidx = r32 * fx.Int32(P) + fx.Int32(i)
                    ok = sidx < s_total
                    u = wave + sidx * fx.Int32(WAVES)
                    # Past the end: reload step 0 (valid memory); the compute below is skipped.
                    p0 = ok.select(u * fx.Int32(16) + lane_div_16 * fx.Int32(4), lane_div_16 * fx.Int32(4))
                    valid.append(ok)
                    p0s.append(p0)
                    jvs.append(fx.Vector(fx.add_offset(idx_p, idx_base + p0).load(vec4_i32)))
                wvs, svs, afs = [], [], []
                for i in range_constexpr(P):
                    p0 = p0s[i]
                    afs.append(
                        fx.Vector(fx.add_offset(a_p, a_row_dw + p0).load(vec4_i32)).bitcast(fx.BFloat16)
                    )
                    wv, sv = [], []
                    for t in range_constexpr(4):
                        # Indices past cnt are uninitialized: clamp before addressing.
                        j = ((p0 + fx.Int32(t)) < cnt).select(jvs[i][t], fx.Int32(0))
                        wv.append(fx.Vector(fx.add_offset(w_p, w_base + j * fx.Int32(ROW_DW) + col_dw).load(vec4_i32)))
                        sv.append(
                            fx.Vector(
                                fx.add_offset(
                                    s_p, s_base + (j // fx.Int32(16)) * fx.Int32(ROW_DW) + col_dw
                                ).load(vec4_i32)
                            )
                        )
                    wvs.append(wv)
                    svs.append(sv)
                for i in range_constexpr(P):
                    if valid[i]:
                        for ni in range_constexpr(NC):
                            d, b = ni // 4, ni % 4
                            words = []
                            for t in range_constexpr(4):
                                # Raw rocdl: FlyDSL has no typed scaled fp4 -> bf16 convert (as in aiter's
                                # upconvert_b); the last operand selects byte b of dword d, i.e. column slot
                                # ni of this lane, and each kept pair has its own scale.
                                scale = ((svs[i][t][d] >> fx.Int32(8 * b)) & fx.Int32(0xFF)) << fx.Int32(23)
                                pk = rocdl.cvt_scalef32_pk_bf16_fp4(
                                    vec2_bf16, _raw(wvs[i][t][d]), _raw(scale.bitcast(fx.Float32)), b
                                )
                                words.append(fx.Vector(pk).bitcast(fx.Int32)[0])
                            b_frag = fx.Vector.from_elements([_raw(w) for w in words], fx.Int32).bitcast(fx.BFloat16)
                            _mma_bf16(mma_atom, False, accm[ni], afs[i], b_frag)

            # Sum the four waves' partials: wave w ends up with slots 4 w .. 4 w + 3.
            gpu.barrier()
            lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
            lds_f = lds_typed_ptr(lds_acc_base_i32, T.f32)
            for ni in range_constexpr(NC):
                vec = fx.Vector(accm[ni].load())
                for v in range_constexpr(4):
                    lds_f[((wave * fx.Int32(NC) + fx.Int32(ni)) * fx.Int32(64) + lane) * fx.Int32(4) + fx.Int32(v)] = (
                        fx.Float32(vec[v])
                    )
            gpu.barrier()
            summed = []
            for J in range_constexpr(4):
                slot = wave * fx.Int32(4) + fx.Int32(J)
                parts = [
                    fx.Vector(
                        lds_vec_load(
                            lds_acc_base_i32,
                            (((fx.Int32(wr) * fx.Int32(NC) + slot) * fx.Int32(64) + lane) * fx.Int32(4)) * fx.Int32(4),
                            fx.Vector.make_type(4, fx.Float32),
                            fx.Float32,
                            align=16,
                        )
                    )
                    for wr in range_constexpr(WAVES)
                ]
                summed.append(
                    fx.Vector.from_elements(
                        [(parts[0][v] + parts[1][v]) + (parts[2][v] + parts[3][v]) for v in range_constexpr(4)],
                        fx.Float32,
                    ).ir_value()
                )
            gpu.barrier()
            _reduce_bf16_epilog(
                lds_acc_base_i32,
                [summed],
                arg_out,
                arg_stids,
                arg_ones,
                m_row,
                n_block,
                wave,
                lane,
                i32_M,
                BM,
                N_OUT,
                TILE_N,
                TOPK,
            )

    @flyc.jit
    def launch_sparse_gemm2(
        arg_a: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_ones: fx.Int64,
        arg_idx: fx.Int64,
        arg_cnt: fx.Int64,
        i32_M: fx.Int32,
        i32_grid: fx.Int32,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        sparse_gemm2_kernel(
            arg_a,
            arg_w,
            arg_ws,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_ones,
            arg_idx,
            arg_cnt,
            i32_M,
            arg_out,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream)

    return launch_sparse_gemm2


def grid(max_m_blocks: int, N_OUT: int) -> int:
    return int(max_m_blocks) * (N_OUT // PAIRTILE)
