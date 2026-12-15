"""Activation-sparse MoE stage 2 for Ergo on gfx950 in FlyDSL, v6 / v7 = v5 + ballot prefix (+ TPW tiles per WG).

v5's ablations put ~3.3 / 4.1 us (T = 9 / 36) in the scan chain and showed it is latency, not bytes: the
16 x 2 dwordx4 act loads are issued together, but the prefix pass then wrote 256 per-thread counts to LDS,
barriered, and every thread read all 256 back (64 vec4 LDS reads + 512 ALU ops) before the pair list.

v6: the exclusive prefix of the per-thread counts (0..8, 4 bits) is computed per wave with 4 ballots and
popcounts (count bits b of the lanes below), and only the 4 wave totals go through LDS (one vec4 read).

v7 (TPW > 1): every WG owns TPW consecutive 256-column tiles of one sorted block; the scan and the pair list
are built once and reused for the TPW tiles (v5 repeats the whole scan in each of the 32 tiles of a block).
The pair list moves out of the reduction region of LDS so it survives the per-tile reduce + epilog.
The main loop, the reduce and the epilog are v5's.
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
NC = 16
WAVES = 4
SCAN_PAIRS = 8  # pairs per thread in the scan: 256 threads * 8 = 2048 = K / 2


@functools.cache
def compile_sparse_gemm2_v6(*, BM, N_OUT, K, TOPK, P=2, TPW=1, ABL=0):
    # ABL (timing ablations, wrong output): 1 = skip the main loop; 2 = also skip the scan.
    TILE_N = PAIRTILE
    assert BM == 16 and N_OUT % (TILE_N * TPW) == 0 and K == 256 * SCAN_PAIRS * 2
    num_n_blocks = N_OUT // TILE_N
    num_n_groups = num_n_blocks // TPW
    half_k = K // 2
    ROW_DW = PAIRTILE // 4  # dwords per pair row of the copy
    RED_BYTES = max(WAVES * NC * 64 * 4 * 4, BM * TILE_N * 2)
    # Pair list (+ sink slot + 4 wave totals) after the reduction region: it outlives each tile's reduce.
    IDX_OFF = RED_BYTES // 4
    DUMP = IDX_OFF + half_k
    WT_OFF = DUMP + 4
    lds_bytes = (WT_OFF + 4) * 4

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(
        name=f"ergo_sparse_gemm2_v6_h{N_OUT}_i{K}_bm{BM}_p{P}_t{TPW}_abl{ABL}",
        known_block_size=[256, 1, 1],
    )
    def sparse_gemm2_kernel(
        arg_act: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_ones: fx.Int64,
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
        m_block = bx // fx.Int32(num_n_groups)
        n_group = bx % fx.Int32(num_n_groups)

        if m_block < total_m_blocks:
            e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block)))
            m_row = m_block * fx.Int32(BM)

            act_p = global_typed_ptr(arg_act, T.i32, align=16)
            w_p = global_typed_ptr(arg_w, T.i32, align=16)
            s_p = global_typed_ptr(arg_ws, T.i32, align=16)
            col_dw = lane_mod_16 * fx.Int32(4)  # 16 stored columns of this lane's n_slot
            vec4_i32 = T.vec(4, T.i32)
            vec2_bf16 = T.vec(2, T.bf16)
            lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
            lds_i = lds_typed_ptr(lds_acc_base_i32, T.i32)
            lds_f = lds_typed_ptr(lds_acc_base_i32, T.f32)

            # ---- 1. scan: OR the block's rows over this thread's 8 pairs (v5) -------------------------
            rows = []
            for r in range_constexpr(BM):
                ids = _global_i32_at(arg_stids, m_row + fx.Int32(r))
                tok = ids & fx.Int32(0xFFFFFF)
                ok = tok < i32_M
                row = ok.select(tok * fx.Int32(TOPK) + (ids >> fx.Int32(24)), fx.Int32(0))
                rows.append((ok, row * fx.Int32(half_k) + tx * fx.Int32(SCAN_PAIRS)))
            vs = [
                [fx.Vector(fx.add_offset(act_p, rows[r][1] + fx.Int32(4 * h)).load(vec4_i32))
                 for h in range_constexpr(SCAN_PAIRS // 4)]
                for r in range_constexpr(BM)
            ]
            or_acc = [fx.Int32(0) for _ in range_constexpr(SCAN_PAIRS)]
            for r in range_constexpr(BM):
                for h in range_constexpr(SCAN_PAIRS // 4):
                    for k in range_constexpr(4):
                        if const_expr(ABL != 2):
                            or_acc[4 * h + k] = or_acc[4 * h + k] | rows[r][0].select(vs[r][h][k], fx.Int32(0))
            flags = [
                ((or_acc[i] & fx.Int32(0x7FFF7FFF)) > fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                for i in range_constexpr(SCAN_PAIRS)
            ]
            my_cnt = flags[0]
            for i in range_constexpr(1, SCAN_PAIRS):
                my_cnt = my_cnt + flags[i]

            # ---- 2. ballot prefix: counts 0..8 have 4 bits; prefix = sum_b 2^b popcount(bit b below) ---
            below = (fx.Int64(1) << fx.Int64(lane)) - fx.Int64(1)
            pre_w = fx.Int32(0)
            tot_w = fx.Int32(0)
            for b in range_constexpr(4):
                bit = ((my_cnt >> fx.Int32(b)) & fx.Int32(1)) > fx.Int32(0)
                m = fx.Int64(rocdl.ballot(T.i64, _raw(bit)))
                pre_w = pre_w + (fx.Int32(fx.Int64(fx.math.ctpop(m & below))) << fx.Int32(b))
                tot_w = tot_w + (fx.Int32(fx.Int64(fx.math.ctpop(m))) << fx.Int32(b))
            lds_i[fx.Int32(WT_OFF) + wave] = tot_w
            gpu.barrier()
            wt = fx.Vector(
                lds_vec_load(
                    lds_acc_base_i32, fx.Int32(WT_OFF * 4), fx.Vector.make_type(4, fx.Int32), fx.Int32, align=16
                )
            )
            pre = pre_w
            for k in range_constexpr(WAVES):
                pre = pre + (fx.Int32(k) < wave).select(wt[k], fx.Int32(0))
            tot = (wt[0] + wt[1]) + (wt[2] + wt[3])
            run = pre
            for i in range_constexpr(SCAN_PAIRS):
                dst = (flags[i] > fx.Int32(0)).select(fx.Int32(IDX_OFF) + run, fx.Int32(DUMP))
                lds_i[dst] = tx * fx.Int32(SCAN_PAIRS) + fx.Int32(i)
                run = run + flags[i]
            gpu.barrier()
            cnt = rocdl.readfirstlane(T.i32, _raw(tot))

            # ---- 3. per tile: v5's main loop, cross-wave reduce and epilog ----------------------------
            ids_m = _global_i32_at(arg_stids, m_row + lane_mod_16)
            tok_m = ids_m & fx.Int32(0xFFFFFF)
            ok_m = tok_m < i32_M
            a_row_dw = ok_m.select(tok_m * fx.Int32(TOPK) + (ids_m >> fx.Int32(24)), fx.Int32(0)) * fx.Int32(half_k)
            rv = ok_m.select(fx.Int32(1), fx.Int32(0))
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
            zero4 = fx.full(4, 0.0, fx.Float32)
            n_micro = (cnt + fx.Int32(15)) // fx.Int32(16)
            s_total = (n_micro + fx.Int32(WAVES - 1) - wave) // fx.Int32(WAVES)
            n_rounds = (s_total + fx.Int32(P - 1)) // fx.Int32(P)
            if const_expr(ABL in (1, 2)):
                n_rounds = fx.Int32(0)

            for tt in range_constexpr(TPW):
                n_block = n_group * fx.Int32(TPW) + fx.Int32(tt)
                w_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(half_k * ROW_DW)
                s_base = (e * fx.Int32(num_n_blocks) + n_block) * fx.Int32(K // 32 * ROW_DW)
                accm = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range(NC)]
                for ni in range_constexpr(NC):
                    accm[ni].store(zero4)

                def issue(rd, w_base=w_base, s_base=s_base):
                    """Loads of round rd (P micro-steps of this wave): flat lists W[i][t], S[i][t], A[i]."""
                    p0s, jvs = [], []
                    for i in range_constexpr(P):
                        sidx = rd * fx.Int32(P) + fx.Int32(i)
                        ok = sidx < s_total
                        u = wave + sidx * fx.Int32(WAVES)
                        p0 = ok.select(u * fx.Int32(16) + lane_div_16 * fx.Int32(4), lane_div_16 * fx.Int32(4))
                        p0s.append(p0)
                        jvs.append(
                            fx.Vector(
                                lds_vec_load(
                                    lds_acc_base_i32,
                                    (fx.Int32(IDX_OFF) + p0) * fx.Int32(4),
                                    fx.Vector.make_type(4, fx.Int32),
                                    fx.Int32,
                                    align=16,
                                )
                            )
                        )
                    wl, sl, al = [], [], []
                    for i in range_constexpr(P):
                        p0 = p0s[i]
                        aw = []
                        for t in range_constexpr(4):
                            inb = (p0 + fx.Int32(t)) < cnt
                            j = inb.select(jvs[i][t], fx.Int32(0))
                            wl.append(fx.Vector(fx.add_offset(w_p, w_base + j * fx.Int32(ROW_DW) + col_dw).load(vec4_i32)))
                            sl.append(
                                fx.Vector(
                                    fx.add_offset(
                                        s_p, s_base + (j // fx.Int32(16)) * fx.Int32(ROW_DW) + col_dw
                                    ).load(vec4_i32)
                                )
                            )
                            a_raw = act_p[a_row_dw + j]
                            aw.append((inb.select(rv, fx.Int32(0)) > fx.Int32(0)).select(a_raw, fx.Int32(0)))
                        al.append(fx.Vector.from_elements([_raw(x) for x in aw], fx.Int32).bitcast(fx.BFloat16))
                    return wl, sl, al

                cw, cs, ca = issue(fx.Int32(0))
                for r in range(0, n_rounds, 1):
                    r32 = fx.Int32(r)
                    nw, ns, na = issue(r32 + fx.Int32(1))
                    for i in range_constexpr(P):
                        if (r32 * fx.Int32(P) + fx.Int32(i)) < s_total:
                            for ni in range_constexpr(NC):
                                d, b = ni // 4, ni % 4
                                words = []
                                for t in range_constexpr(4):
                                    scale = ((cs[i * 4 + t][d] >> fx.Int32(8 * b)) & fx.Int32(0xFF)) << fx.Int32(23)
                                    pk = rocdl.cvt_scalef32_pk_bf16_fp4(
                                        vec2_bf16, _raw(cw[i * 4 + t][d]), _raw(scale.bitcast(fx.Float32)), b
                                    )
                                    words.append(fx.Vector(pk).bitcast(fx.Int32)[0])
                                b_frag = fx.Vector.from_elements([_raw(w) for w in words], fx.Int32).bitcast(fx.BFloat16)
                                _mma_bf16(mma_atom, False, accm[ni], ca[i], b_frag)
                    cw = nw
                    cs = ns
                    ca = na

                # Reduce: wave w ends up with slots 4 w .. 4 w + 3. The barrier also orders the previous
                # tile's epilog (LDS reads) before these LDS writes.
                gpu.barrier()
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
        arg_act: fx.Int64,
        arg_w: fx.Int64,
        arg_ws: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_ones: fx.Int64,
        i32_M: fx.Int32,
        i32_grid: fx.Int32,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        sparse_gemm2_kernel(
            arg_act,
            arg_w,
            arg_ws,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_ones,
            i32_M,
            arg_out,
        ).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream)

    return launch_sparse_gemm2


def grid(max_m_blocks: int, N_OUT: int, TPW: int = 1) -> int:
    return int(max_m_blocks) * (N_OUT // (PAIRTILE * TPW))
