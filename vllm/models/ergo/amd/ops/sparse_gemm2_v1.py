"""Activation-sparse MoE stage 2 for Ergo on gfx950 in FlyDSL, v1 (wide loads).

Same job and interface as `sparse_gemm2.py` (v0): compacted activations in, one unweighted bf16
row per route out, same stage-1 sort and compaction. What changes is how the kept W2 rows are read.

v0 read one byte per lane per kept pair and column (4096 byte loads per thread block tile). v1 changes
the W2 copy ("pairtile256-nc4") so that one DWORD load serves all four MFMA column slots a lane owns:

  stored column (within a wave's 64) n_slot * 4 + ni  <->  actual column ni * 16 + n_slot

(n_slot = lane % 16, ni = 0..3 the accumulator index), for both the FP4 bytes and the E8M0 scales.
The epilogue is untouched: the MFMA still produces actual column wave * 64 + ni * 16 + n_slot.
Per tile and lane that is 32 dword W loads + 32 dword scale loads + 8 dwordx4 index loads instead
of 128 + 128 + 128 byte/dword loads; the byte select of v_cvt_scalef32_pk_bf16_fp4 picks the
column, so there are no shift/mask ops on the weight side.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import global_typed_ptr
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.gemm2 import _reduce_bf16_epilog
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import (
    _global_i32_at,
    _mma_bf16,
    _raw,
    make_a_loader,
)

PAIRTILE = 256
NC = 4  # accumulator column slots per lane; fixed by the 4-wave epilogue


@functools.cache
def compile_sparse_gemm2_v1(*, BM, N_OUT, K, TOPK, TILE_K=256):
    TILE_N = PAIRTILE
    assert BM % 16 == 0 and N_OUT % TILE_N == 0 and K % TILE_K == 0
    KH_TILE_BYTES = TILE_K * 2
    K_TILES = K // TILE_K
    k_unroll = KH_TILE_BYTES // 64
    n_per_wave = TILE_N // 4
    num_acc_n = n_per_wave // 16
    assert num_acc_n == NC
    m_repeat = BM // 16
    num_n_blocks = N_OUT // TILE_N
    half_k = K // 2
    lds_bytes = max(BM * KH_TILE_BYTES, BM * TILE_N * 2)
    ROW_DW = PAIRTILE // 4  # dwords per pair row of the copy

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"ergo_sparse_gemm2_v1_h{N_OUT}_i{K}_bm{BM}_tk{TILE_K}",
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

            a_loader = make_a_loader(
                lds_raw_ptr,
                num_i32=BM * TILE_K // 2,
                BM=BM,
                TILE_K=TILE_K,
                KH_TILE_BYTES=KH_TILE_BYTES,
                k_blocks16=KH_TILE_BYTES // 16,
                lane_div_16=lane_div_16,
                lane_mod_16=lane_mod_16,
                swizzle=True,
                a_ptr=arg_a,
                a_num_bytes=fx.Int64(0xFFFFFFFF),
                a_load_threads=256,
                row_base_dwords=lambda row_local: (m_row + row_local) * fx.Int32(K * 2 // 4),
                dma_cache_mod=2,
                dma_via_vgpr=False,
            )
            a_store_tile, a_load = a_loader.store_tile, a_loader.load
            del a_loader

            w_dw = global_typed_ptr(arg_w, T.i32, align=4)
            s_dw = global_typed_ptr(arg_ws, T.i32, align=4)
            idx_p = global_typed_ptr(arg_idx, T.i32, align=16)
            w_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(half_k * ROW_DW)
            s_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(K // 32 * ROW_DW)
            idx_base = m_block * fx.Int32(half_k)
            # dword column of this lane inside a pair row: wave * 64 stored cols + n_slot * 4.
            col_dw = wave * fx.Int32(n_per_wave // 4) + lane_mod_16

            accm = [
                [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(num_acc_n)]
                for _ in range(m_repeat)
            ]
            zero4 = fx.full(4, 0.0, fx.Float32)
            for mi in range_constexpr(m_repeat):
                for ni in range_constexpr(num_acc_n):
                    accm[mi][ni].store(zero4)
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
            vec2_bf16 = T.vec(2, T.bf16)
            vec4_i32 = T.vec(4, T.i32)

            def load_ku(base_k, ku):
                """Raw dwords for micro-step ku: W[t], S[t] for the lane's 4 kept pairs."""
                kk0 = (
                    fx.Int32(base_k + (ku // 4) * 128 + (ku % 4) * 8)
                    + lane_div_16 * fx.Int32(32)
                )
                p0 = kk0 // fx.Int32(2)
                jv = fx.Vector(fx.add_offset(idx_p, idx_base + p0).load(vec4_i32))
                wds, sds = [], []
                for t in range_constexpr(4):
                    # Indices past cnt are uninitialized: clamp before addressing.
                    j = ((p0 + fx.Int32(t)) < cnt).select(jv[t], fx.Int32(0))
                    wds.append(w_dw[w_base + j * fx.Int32(ROW_DW) + col_dw])
                    sds.append(s_dw[s_base + (j // fx.Int32(16)) * fx.Int32(ROW_DW) + col_dw])
                return wds, sds

            def b_fragment(wds, sds, ni):
                words = []
                for t in range_constexpr(4):
                    # Raw rocdl: FlyDSL has no typed scaled fp4 -> bf16 convert (as in aiter's
                    # upconvert_b); the last operand selects byte ni of the dword, i.e. column slot
                    # ni of this lane, and each kept pair has its own scale.
                    scale = (
                        (sds[t] >> fx.Int32(8 * ni)) & fx.Int32(0xFF)
                    ) << fx.Int32(23)
                    pk = rocdl.cvt_scalef32_pk_bf16_fp4(
                        vec2_bf16, _raw(wds[t]), _raw(scale.bitcast(fx.Float32)), ni
                    )
                    words.append(fx.Vector(pk).bitcast(fx.Int32)[0])
                v4 = fx.Vector.from_elements([_raw(w) for w in words], fx.Int32)
                return v4.bitcast(fx.BFloat16)

            for kt in range_constexpr(K_TILES):
                if fx.Int32(kt * TILE_K) < cnt * fx.Int32(2):
                    a_store_tile(fx.Int32(kt * TILE_K))
                    raw = [load_ku(kt * TILE_K, ku) for ku in range_constexpr(k_unroll)]
                    gpu.barrier()
                    for ni in range_constexpr(num_acc_n):
                        for ku in range_constexpr(k_unroll):
                            bfr = b_fragment(raw[ku][0], raw[ku][1], ni)
                            for mi in range_constexpr(m_repeat):
                                _mma_bf16(mma_atom, False, accm[mi][ni], a_load(mi, ku), bfr)
                    gpu.barrier()

            gpu.barrier()
            lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
            accm_v = [
                [accm[i][J].load().ir_value() for J in range(num_acc_n)]
                for i in range(m_repeat)
            ]
            _reduce_bf16_epilog(
                lds_acc_base_i32,
                accm_v,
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
