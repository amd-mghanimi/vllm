"""Activation-sparse MoE stage 2 for Ergo on gfx950 in FlyDSL (v0: correctness first).

Drop-in for `_gather_down_kernel` in btriton/sparse_down.py: same W2 copy
("pairtile256", `[E, N / 256, K / 2, 256]` bytes, byte (j, n) = channels 2j
(low nibble) and 2j + 1 of column n; E8M0 scales `[E, N / 256, K / 32, 256]`),
same stage-1 sort and the same compaction, except that the compacted
activations are interleaved: `acomp[b * BM + m, 2p + {0, 1}]` = channels
2 idx[b, p] and 2 idx[b, p] + 1 of route m of sorted block b, zero from
2 cnt[b] on. That makes A a plain `[sorted position, K]` bf16 matrix, so the
A path is aiter's stage-2 `make_a_loader` unchanged.

Per (sorted block, 256-column tile): 4 waves split the columns, MFMA
16x16x32 bf16, K tiles of 256 compact channels, skipped past 2 cnt[b]. The
B fragment of K micro-step ku follows aiter's fp4 K map (lane quarter q holds
compact channels 128 (ku // 4) + 32 q + 8 (ku % 4) + 0..7), so it is 4 kept
pairs: 4 index loads, 4 W bytes and 4 scale bytes per lane and column, each
byte converted with its own scale. Byte gathers are the v0 simplification;
v1 stages the kept rows in LDS.

Output: aiter's reduce epilogue, one row per (token, slot) at weight 1.0 (the
caller passes ones), i.e. the unweighted per-route rows of the Ergo path.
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


@functools.cache
def compile_sparse_gemm2(*, BM, N_OUT, K, TOPK, TILE_K=256):
    TILE_N = PAIRTILE
    assert BM % 16 == 0 and N_OUT % TILE_N == 0 and K % TILE_K == 0
    KH_TILE_BYTES = TILE_K * 2
    K_TILES = K // TILE_K
    k_unroll = KH_TILE_BYTES // 64
    n_per_wave = TILE_N // 4
    num_acc_n = n_per_wave // 16
    m_repeat = BM // 16
    num_n_blocks = N_OUT // TILE_N
    half_k = K // 2
    lds_bytes = max(BM * KH_TILE_BYTES, BM * TILE_N * 2)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"ergo_sparse_gemm2_v0_h{N_OUT}_i{K}_bm{BM}_tk{TILE_K}",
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

            # Only the two callables are kept: the AST rewriter rebuilds live tuples
            # across the dynamic `if` below and cannot rebuild _ALoader's None fields.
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

            w_bytes = global_typed_ptr(arg_w, T.i8, align=1)
            s_bytes = global_typed_ptr(arg_ws, T.i8, align=1)
            idx_i32 = global_typed_ptr(arg_idx, T.i32)
            w_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(half_k * PAIRTILE)
            s_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(K // 32 * PAIRTILE)
            idx_base = m_block * fx.Int32(half_k)
            cols = [
                wave * fx.Int32(n_per_wave) + fx.Int32(ni * 16) + lane_mod_16
                for ni in range_constexpr(num_acc_n)
            ]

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

            def b_fragment(base_k, ku, col):
                kk0 = (
                    fx.Int32(base_k + (ku // 4) * 128 + (ku % 4) * 8)
                    + lane_div_16 * fx.Int32(32)
                )
                p0 = kk0 // fx.Int32(2)
                words = []
                for t in range_constexpr(4):
                    p = p0 + fx.Int32(t)
                    # Indices past cnt are uninitialized: clamp before addressing.
                    j = (p < cnt).select(idx_i32[idx_base + p], fx.Int32(0))
                    byte = fx.Int32(w_bytes[w_base + j * fx.Int32(PAIRTILE) + col]) & fx.Int32(0xFF)
                    sc = fx.Int32(
                        s_bytes[s_base + (j // fx.Int32(16)) * fx.Int32(PAIRTILE) + col]
                    ) & fx.Int32(0xFF)
                    scale = (sc << fx.Int32(23)).bitcast(fx.Float32)
                    # Raw rocdl: FlyDSL has no typed scaled fp4 -> bf16 convert (as in aiter's
                    # upconvert_b); one byte per call because each kept pair has its own scale.
                    pk = rocdl.cvt_scalef32_pk_bf16_fp4(vec2_bf16, _raw(byte), _raw(scale), 0)
                    words.append(fx.Vector(pk).bitcast(fx.Int32)[0])
                v4 = fx.Vector.from_elements([_raw(w) for w in words], fx.Int32)
                return v4.bitcast(fx.BFloat16)

            for kt in range_constexpr(K_TILES):
                if fx.Int32(kt * TILE_K) < cnt * fx.Int32(2):
                    a_store_tile(fx.Int32(kt * TILE_K))
                    bfr = [
                        [b_fragment(kt * TILE_K, ku, cols[ni]) for ku in range_constexpr(k_unroll)]
                        for ni in range_constexpr(num_acc_n)
                    ]
                    gpu.barrier()
                    for ni in range_constexpr(num_acc_n):
                        for ku in range_constexpr(k_unroll):
                            for mi in range_constexpr(m_repeat):
                                _mma_bf16(mma_atom, False, accm[mi][ni], a_load(mi, ku), bfr[ni][ku])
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
