# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-kernel 2-socket PCIe Gen5 exact BF16 -> FP32 -> BF16 all-reduce for 8x MI350P.

Runs directly inside the persistent 128-CU `ergo_layer` kernel over a 2-region
HIP IPC `PeerBuffer`:
  - `peers[0..7]`: uncached (`0x3`) posted sync flags (after `guard.FLAG_BYTES`).
  - `peers[8..15]`: fine-grained (`0x1`) payload ring buffer (`NUM_SLOTS = 4`),
    written with write-back 16B coalesced stores (`store_cm=0`) + one
    `fence_system_release()` per AR CTA per stage, read with `CM_SYS` (`17`).

Two regimes selected statically by `rows`:
  - `rows <= HCA_MAX_ROWS` (2): 2-lap HCA (intra-socket 4-rank gather/sum ->
    cross-socket `r ^ 4` FP32 exchange -> BF16 out).
  - `rows > HCA_MAX_ROWS`: 3-stage `RS4 -> AR2(r ^ 4, FP32) -> AG4` with
    Latin-square rotated peer schedule (`dst = (local + step) & 3`) to eliminate
    3-to-1 PCIe RX incast.

Every rank computes the identical FP32 tree `(((r0+r1)+r2)+r3) + (((r4+r5)+r6)+r7)`
with a single RNE rounding to BF16 (100% bit-identical across all 8 ranks).
Every peer wait runs through `common.sync._spin` under `common.guard`.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS
from vllm.models.ergo.amd.mono.common import guard
from vllm.models.ergo.amd.mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf2_f32,
    clock,
    rsrc,
    uniform,
    uniform64,
    wait_vmem,
)
from vllm.models.ergo.amd.mono.common.sync import _spin
from vllm.models.ergo.amd.mono.ops import ld_ptr64, traced

H = L.HIDDEN
WORLD_SIZE = 8
NUM_SLOTS = 4
MAX_AR_CTAS = 16
HCA_MAX_ROWS = 2
FLAG_STRIDE_I32 = 16  # 64 B cache line per CTA
FLAGS_BASE = guard.FLAG_BYTES


def ar_ctas(rows: int, cap: int = MAX_AR_CTAS) -> int:
    """CTAs executing the PCIe collective:
    - rows < 16: 4 (1/XCD)
    - 16 <= rows <= 64: 8 (2/XCD, keeps `iters <= 4` & cuts `buffer_wbl2` 2x!)
    - rows > 64: min(16, cap) (4/XCD for AR1/AR3 -> `iters <= 4, keep_out=True`;
      AR2 passes cap=8 so 120 CTAs run `ug`!)."""
    if rows < 16:
        return min(4, cap)
    if rows <= 64:
        return min(8, cap)
    return min(16, cap)


def slot_bytes(max_ar_rows: int) -> int:
    """Payload bytes per ring slot covering both HCA2 (<=2 rows) and 3-stage."""
    q_bytes = max_ar_rows * (H // 4) * 2
    # rs[4] + ar2[2] + ar2_self[2] (used when iters > 2) + ag[4] = 12 * q_bytes
    three_stage = 12 * q_bytes
    hca_min = max(HCA_MAX_ROWS, min(max_ar_rows, 4)) * H * 2 * 6
    raw = max(three_stage, hca_min)
    return -(-raw // 4096) * 4096


def payload_buffer_bytes(max_tokens: int = L.MAX_TOKENS) -> int:
    """Total fine-grained IPC payload bytes per rank (4 ring slots for up to 2*S rows)."""
    return NUM_SLOTS * slot_bytes(2 * max_tokens)


def flag_buffer_bytes() -> int:
    """Total uncached IPC bytes per rank: guard flags + 4 slots x 3 stages x 16 CTAs x 64B."""
    return FLAGS_BASE + NUM_SLOTS * 3 * MAX_AR_CTAS * FLAG_STRIDE_I32 * 4


def _bf16_pair_i32(a, b):
    return (
        fx.Vector.from_elements([a, b], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )


def _unpack_bf16x8(vec4_i32):
    f0, f1 = bf2_f32(vec4_i32[0])
    f2, f3 = bf2_f32(vec4_i32[1])
    f4, f5 = bf2_f32(vec4_i32[2])
    f6, f7 = bf2_f32(vec4_i32[3])
    return (f0, f1, f2, f3, f4, f5, f6, f7)


def _pack_bf16x8(fs):
    return fx.Vector.from_elements(
        [
            _bf16_pair_i32(fs[0], fs[1]),
            _bf16_pair_i32(fs[2], fs[3]),
            _bf16_pair_i32(fs[4], fs[5]),
            _bf16_pair_i32(fs[6], fs[7]),
        ],
        fx.Int32,
    )


@traced
def _wait_flag(faddr, tag):
    """Guarded system-scope poll of a single uncached arrival flag."""
    _spin(
        lambda: fx.Int32(comm_ops.load_i32_global_system(faddr)),
        lambda v: v != tag,
    )


@traced
def _wait_flags3(f0, f1, f2, tag):
    """Guarded system-scope poll of 3 intra-socket uncached arrival flags."""

    def load_all():
        return fx.Vector.from_elements(
            [
                fx.Int32(comm_ops.load_i32_global_system(f0)),
                fx.Int32(comm_ops.load_i32_global_system(f1)),
                fx.Int32(comm_ops.load_i32_global_system(f2)),
            ],
            fx.Int32,
        )

    _spin(load_all, lambda v: (v[0] != tag) | (v[1] != tag) | (v[2] != tag))


@traced
def signal_ready_idx(c, rdy_name, idx):
    """Drain this CTA's local partial stores (`CM_DEV`) and signal `rdy_name[idx]`."""
    wait_vmem()
    gpu.barrier()
    if c["tid"] == 0:
        c["put"](c[rdy_name], idx, 1)


@traced
def signal_ready(c, rdy_name):
    """Drain this CTA's local partial stores (`CM_DEV`) and signal `rdy_name[bid]`."""
    signal_ready_idx(c, rdy_name, c["bid"])


def read_seq(c):
    """Load the launch's monotonic PCIe AR sequence base (immutable during the launch)."""
    return uniform(
        fx.Int32(
            bo.buffer_load(
                rsrc(c["epoch"]),
                c["pcie_ctr_idx"],
                vec_width=1,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
    )


@traced
def bump_seq(c, seq0, delta):
    """Advance the monotonic PCIe AR sequence counter by `delta` on CTA 0 tid 0."""
    if (c["bid"] == 0) & (c["tid"] == 0):
        bo.buffer_store(
            seq0 + delta, rsrc(c["epoch"]), c["pcie_ctr_idx"], cache_modifier=CM_DEV
        )


def ag_addr(c, seq, rows):
    """Uniform byte address of this rank's contiguous `[rows, H]` bf16 result
    left in fine-grained IPC ring slot `seq & (NUM_SLOTS - 1)` by zero-copy
    `_run_3stage` (`rows > HCA_MAX_ROWS`)."""
    r_u = uniform(c["rank"])
    slot = seq & (NUM_SLOTS - 1)
    slot_off = fx.Int64(slot) * fx.Int64(c["pcie_slot_bytes"])
    q_bytes = rows * (H // 32) * 16
    my_pay = uniform64(ld_ptr64(c["peers_tab"], c["tp"] + r_u) + slot_off)
    return uniform64(my_pay + fx.Int64(8 * q_bytes))


@traced
def wait_done(c, done_name, rows):
    """Boundary CTAs wait for all `ar_ctas(rows)` AR workers to finish."""
    n_ar = ar_ctas(rows, c.get("pcie_ar_cap", MAX_AR_CTAS))
    if c["tid"] < n_ar:
        c["poll"]([(c[done_name], c["tid"], 1)])
    gpu.barrier()


@traced
def _ar_prof(c, prof_base, off):
    if const_expr(prof_base is not None and c.get("prof_en", False)):
        if c["tid"] == 0:
            t = clock()
            idx = (c["bid"] * c["prof_slots"] + prof_base + off) * 2
            bo.buffer_store(fx.Int32(t), rsrc(c["prof"]), idx, cache_modifier=CM_DEV)
            bo.buffer_store(
                fx.Int32(t >> 32), rsrc(c["prof"]), idx + 1, cache_modifier=CM_DEV
            )


@traced
def _run_hca2(c, x_in, out, rows, seq, wbid, prof_base=None, cap=None):
    """2-lap HCA on worker CTAs `wbid in 0 .. ar_ctas(rows) - 1` (`rows <= 2`)."""
    tid, bid = c["tid"], wbid
    n_ar = ar_ctas(rows, c.get("pcie_ar_cap", MAX_AR_CTAS) if cap is None else cap)
    tp = c["tp"]
    peers = c["peers_tab"]
    slot_stride = c["pcie_slot_bytes"]

    tag = seq + 1
    slot = seq & (NUM_SLOTS - 1)
    slot_off = fx.Int64(slot) * fx.Int64(slot_stride)

    r_u = uniform(c["rank"])
    sock = uniform(r_u >> 2)
    local = uniform(r_u & 3)
    partner = uniform(r_u ^ 4)
    sock_base = uniform(sock << 2)

    rot_dst = [uniform((local + step) & 3) for step in range(1, 4)]
    rot_pay = [
        uniform64(ld_ptr64(peers, tp + sock_base + rot_dst[s]) + slot_off)
        for s in range(3)
    ]
    rot_flg = [
        uniform64(ld_ptr64(peers, sock_base + rot_dst[s]) + fx.Int64(FLAGS_BASE))
        for s in range(3)
    ]
    my_pay = uniform64(ld_ptr64(peers, tp + r_u) + slot_off)
    my_flg = uniform64(ld_ptr64(peers, r_u) + fx.Int64(FLAGS_BASE))
    partner_pay = uniform64(ld_ptr64(peers, tp + partner) + slot_off)
    partner_flg = uniform64(ld_ptr64(peers, partner) + fx.Int64(FLAGS_BASE))

    n_vecs = rows * (H // 8)
    m_bytes = n_vecs * 16
    lap2_off = 4 * m_bytes
    cta_vecs = -(-((n_vecs + n_ar - 1) // n_ar) // 8) * 8
    iters = max(1, (cta_vecs + THREADS - 1) // THREADS)

    x_rsrc = rsrc(x_in)
    out_rsrc = rsrc(out)
    base_v = bid * cta_vecs
    end_v = fx.min(base_v + cta_vecs, n_vecs)
    my_slot_off = fx.Int64(local) * fx.Int64(m_bytes)

    # Load own BF16 partials once from local scratch (`CM_DEV`)
    self_vecs = []
    for i in range_constexpr(iters):
        v = base_v + i * THREADS + tid
        sv = fx.Vector(
            bo.buffer_load(
                x_rsrc,
                fx.min(v, n_vecs - 1) * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        self_vecs.append(sv)

    # --- Lap 1 Push (Latin-square rotated, wb 16B stores) ---
    for s_idx in range_constexpr(3):
        peer_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_slot_off))
        for i in range_constexpr(iters):
            v = base_v + i * THREADS + tid
            if v < end_v:
                bo.buffer_store(self_vecs[i], peer_rsrc, v * 4, cache_modifier=0)

    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    # --- Lap 1 Sync (1 system release + uncached flags + guarded wait) ---
    f0_base = ((slot * 3 + 0) * MAX_AR_CTAS + bid) * FLAG_STRIDE_I32
    if tid == 0:
        comm_ops.fence_system_release()
        for s_idx in range_constexpr(3):
            comm_ops.store_i32_global_system_monotonic(
                rot_flg[s_idx] + fx.Int64(f0_base + local) * 4, tag
            )
        _wait_flags3(
            my_flg + fx.Int64(f0_base + rot_dst[0]) * 4,
            my_flg + fx.Int64(f0_base + rot_dst[1]) * 4,
            my_flg + fx.Int64(f0_base + rot_dst[2]) * 4,
            tag,
        )
    gpu.barrier()
    _ar_prof(c, prof_base, 1)

    # --- Lap 1 Reduce (deterministic 0,1,2,3) + Lap 2 Push (FP32 or BF16) ---
    ar2_bf16 = c.get("pcie_ar2_bf16", False)
    partner_lap2_rsrc = rsrc(uniform64(partner_pay + fx.Int64(lap2_off)))
    my_lap1_rsrcs = [
        rsrc(uniform64(my_pay + fx.Int64(p * m_bytes))) for p in range(4)
    ]
    saved_lo = []
    saved_hi = []
    saved_bf = []
    for i in range_constexpr(iters):
        v = base_v + i * THREADS + tid
        in_b = v < end_v
        v_c = fx.min(v, n_vecs - 1)
        acc = [fx.Float32(0.0)] * 8
        for p in range_constexpr(4):
            rv = self_vecs[i]
            if local != p:
                rv = fx.Vector(
                    bo.buffer_load(
                        my_lap1_rsrcs[p],
                        v_c * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_SYS,
                    )
                )
            fs = _unpack_bf16x8(rv)
            if const_expr(p == 0):
                acc = [fs[j] for j in range(8)]
            else:
                acc = [acc[j] + fs[j] for j in range(8)]
        if const_expr(ar2_bf16):
            v_bf = _pack_bf16x8(acc)
            saved_bf.append(v_bf)
            if in_b:
                bo.buffer_store(v_bf, partner_lap2_rsrc, v * 4, cache_modifier=0)
        else:
            v_lo = fx.Vector.from_elements(
                [acc[0], acc[1], acc[2], acc[3]], fx.Float32
            )
            v_hi = fx.Vector.from_elements(
                [acc[4], acc[5], acc[6], acc[7]], fx.Float32
            )
            saved_lo.append(v_lo)
            saved_hi.append(v_hi)
            if in_b:
                bo.buffer_store(
                    v_lo, partner_lap2_rsrc, (v * 2) * 4, cache_modifier=0
                )
                bo.buffer_store(
                    v_hi, partner_lap2_rsrc, (v * 2 + 1) * 4, cache_modifier=0
                )

    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    # --- Lap 2 Sync (cross-socket partner r ^ 4) ---
    f1_base = ((slot * 3 + 1) * MAX_AR_CTAS + bid) * FLAG_STRIDE_I32
    if tid == 0:
        comm_ops.fence_system_release()
        comm_ops.store_i32_global_system_monotonic(
            partner_flg + fx.Int64(f1_base) * 4, tag
        )
        _wait_flag(my_flg + fx.Int64(f1_base) * 4, tag)
    gpu.barrier()
    _ar_prof(c, prof_base, 2)

    # --- Lap 2 Reduce (deterministic sock0 + sock1) -> local out (`CM_DEV`) ---
    my_lap2_rsrc = rsrc(uniform64(my_pay + fx.Int64(lap2_off)))
    is_sock0 = sock == 0
    for i in range_constexpr(iters):
        v = base_v + i * THREADS + tid
        if v < end_v:
            if const_expr(ar2_bf16):
                r_bf = fx.Vector(
                    bo.buffer_load(
                        my_lap2_rsrc,
                        v * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_SYS,
                    )
                )
                s_f = _unpack_bf16x8(saved_bf[i])
                r_f = _unpack_bf16x8(r_bf)
                tot = [
                    is_sock0.select(s_f[j], r_f[j]) + is_sock0.select(r_f[j], s_f[j])
                    for j in range(8)
                ]
            else:
                r_lo = fx.Vector(
                    bo.buffer_load(
                        my_lap2_rsrc,
                        (v * 2) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_SYS,
                    )
                )
                r_hi = fx.Vector(
                    bo.buffer_load(
                        my_lap2_rsrc,
                        (v * 2 + 1) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_SYS,
                    )
                )
                s_lo = saved_lo[i]
                s_hi = saved_hi[i]
                tot = [
                    is_sock0.select(s_lo[j], r_lo[j])
                    + is_sock0.select(r_lo[j], s_lo[j])
                    for j in range(4)
                ] + [
                    is_sock0.select(s_hi[j], r_hi[j])
                    + is_sock0.select(r_hi[j], s_hi[j])
                    for j in range(4)
                ]
            bo.buffer_store(_pack_bf16x8(tot), out_rsrc, v * 4, cache_modifier=CM_DEV)


@traced
def _run_3stage(c, x_in, out, rows, seq, wbid, prof_base=None, zero_copy=True, cap=None):
    """3-stage RS4 -> AR2(r ^ 4, FP32) -> AG4 on worker CTAs `wbid in 0 .. ar_ctas(rows) - 1`.
    When `zero_copy=True`, writes own shard directly into `my_pay[ag_off + local*q_bytes]`
    and omits the Stage 3 Local Gather copy (boundary CTAs read `my_pay[ag_off]` with `CM_SYS`)."""
    tid, bid = c["tid"], wbid
    n_ar = ar_ctas(rows, c.get("pcie_ar_cap", MAX_AR_CTAS) if cap is None else cap)
    tp = c["tp"]
    peers = c["peers_tab"]
    slot_stride = c["pcie_slot_bytes"]

    tag = seq + 1
    slot = seq & (NUM_SLOTS - 1)
    slot_off = fx.Int64(slot) * fx.Int64(slot_stride)

    r_u = uniform(c["rank"])
    sock = uniform(r_u >> 2)
    local = uniform(r_u & 3)
    partner = uniform(r_u ^ 4)
    sock_base = uniform(sock << 2)

    rot_dst = [uniform((local + step) & 3) for step in range(1, 4)]
    rot_pay = [
        uniform64(ld_ptr64(peers, tp + sock_base + rot_dst[s]) + slot_off)
        for s in range(3)
    ]
    rot_flg = [
        uniform64(ld_ptr64(peers, sock_base + rot_dst[s]) + fx.Int64(FLAGS_BASE))
        for s in range(3)
    ]
    my_pay = uniform64(ld_ptr64(peers, tp + r_u) + slot_off)
    my_flg = uniform64(ld_ptr64(peers, r_u) + fx.Int64(FLAGS_BASE))
    partner_pay = uniform64(ld_ptr64(peers, tp + partner) + slot_off)
    partner_flg = uniform64(ld_ptr64(peers, partner) + fx.Int64(FLAGS_BASE))

    q_vecs = rows * (H // 32)
    q_bytes = q_vecs * 16
    rs_off = 0
    ar2_off = 4 * q_bytes
    ar2_self_off = 6 * q_bytes
    ag_off = 8 * q_bytes

    cta_vecs = -(-((q_vecs + n_ar - 1) // n_ar) // 8) * 8
    iters = max(1, (cta_vecs + THREADS - 1) // THREADS)
    keep_regs = iters <= 2
    use_ar_lds = (not keep_regs) and (c.get("ar_lds_words", 0) >= iters * THREADS * 8)

    out_rsrc = rsrc(out)
    base_idx = bid * cta_vecs
    end_idx = fx.min(base_idx + cta_vecs, q_vecs)
    my_rs_slot_off = fx.Int64(rs_off) + fx.Int64(local) * fx.Int64(q_bytes)

    # --- Stage 1 (RS4) Push (Latin-square rotated, wb 16B stores) ---
    for s_idx in range_constexpr(3):
        dst_q = rot_dst[s_idx]
        src_x_rsrc = rsrc(uniform64(x_in + fx.Int64(dst_q) * fx.Int64(q_bytes)))
        peer_rs_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_rs_slot_off))
        if const_expr(iters <= 4):
            xvs = [
                fx.Vector(
                    bo.buffer_load(
                        src_x_rsrc,
                        fx.min(base_idx + i * THREADS + tid, q_vecs - 1) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_DEV,
                    )
                )
                for i in range(iters)
            ]
            for i in range_constexpr(iters):
                idx = base_idx + i * THREADS + tid
                if idx < end_idx:
                    bo.buffer_store(xvs[i], peer_rs_rsrc, idx * 4, cache_modifier=0)
        else:
            for i in range_constexpr(iters):
                idx = base_idx + i * THREADS + tid
                if idx < end_idx:
                    xv = fx.Vector(
                        bo.buffer_load(
                            src_x_rsrc,
                            idx * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_DEV,
                        )
                    )
                    bo.buffer_store(xv, peer_rs_rsrc, idx * 4, cache_modifier=0)

    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    # --- Stage 1 (RS4) Sync ---
    f0_base = ((slot * 3 + 0) * MAX_AR_CTAS + bid) * FLAG_STRIDE_I32
    if tid == 0:
        comm_ops.fence_system_release()
        for s_idx in range_constexpr(3):
            comm_ops.store_i32_global_system_monotonic(
                rot_flg[s_idx] + fx.Int64(f0_base + local) * 4, tag
            )
        _wait_flags3(
            my_flg + fx.Int64(f0_base + rot_dst[0]) * 4,
            my_flg + fx.Int64(f0_base + rot_dst[1]) * 4,
            my_flg + fx.Int64(f0_base + rot_dst[2]) * 4,
            tag,
        )
    gpu.barrier()
    _ar_prof(c, prof_base, 1)

    # --- Stage 1 Reduce (deterministic 0,1,2,3) + Stage 2 (AR2) Push ---
    ar2_bf16 = c.get("pcie_ar2_bf16", False)
    my_rs_rsrcs = [
        rsrc(uniform64(my_pay + fx.Int64(rs_off + p * q_bytes))) for p in range(4)
    ]
    partner_ar2_rsrc = rsrc(uniform64(partner_pay + fx.Int64(ar2_off)))
    my_self_ar2_rsrc = rsrc(uniform64(my_pay + fx.Int64(ar2_self_off)))
    own_x_rsrc = rsrc(uniform64(x_in + fx.Int64(local) * fx.Int64(q_bytes)))

    saved_lo = []
    saved_hi = []
    saved_bf = []
    for i in range_constexpr(iters):
        idx = base_idx + i * THREADS + tid
        in_b = idx < end_idx
        idx_c = fx.min(idx, q_vecs - 1)
        own_rv = fx.Vector(
            bo.buffer_load(
                own_x_rsrc,
                idx_c * 4,
                vec_width=4,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        acc = [fx.Float32(0.0)] * 8
        # Issue all 3 remote CM_SYS loads in parallel before unpacking in rank order 0..3
        rvs = []
        for p in range_constexpr(4):
            rv = own_rv
            if local != p:
                rv = fx.Vector(
                    bo.buffer_load(
                        my_rs_rsrcs[p],
                        idx_c * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_SYS,
                    )
                )
            rvs.append(rv)
        for p in range_constexpr(4):
            fs = _unpack_bf16x8(rvs[p])
            if const_expr(p == 0):
                acc = [fs[j] for j in range(8)]
            else:
                acc = [acc[j] + fs[j] for j in range(8)]
        if const_expr(ar2_bf16):
            v_bf = _pack_bf16x8(acc)
            if const_expr(keep_regs):
                saved_bf.append(v_bf)
            elif const_expr(use_ar_lds):
                fx.ptr_store(
                    v_bf.bitcast(fx.Float32),
                    c["ar_lds"] + (i * THREADS + tid) * 8,
                )
            if in_b:
                bo.buffer_store(v_bf, partner_ar2_rsrc, idx * 4, cache_modifier=0)
                if const_expr((not keep_regs) and (not use_ar_lds)):
                    bo.buffer_store(v_bf, my_self_ar2_rsrc, idx * 4, cache_modifier=0)
        else:
            v_lo = fx.Vector.from_elements(
                [acc[0], acc[1], acc[2], acc[3]], fx.Float32
            )
            v_hi = fx.Vector.from_elements(
                [acc[4], acc[5], acc[6], acc[7]], fx.Float32
            )
            if const_expr(keep_regs):
                saved_lo.append(v_lo)
                saved_hi.append(v_hi)
            elif const_expr(use_ar_lds):
                fx.ptr_store(v_lo, c["ar_lds"] + (i * THREADS + tid) * 8)
                fx.ptr_store(v_hi, c["ar_lds"] + ((i * THREADS + tid) * 8 + 4))
            if in_b:
                bo.buffer_store(
                    v_lo, partner_ar2_rsrc, (idx * 2) * 4, cache_modifier=0
                )
                bo.buffer_store(
                    v_hi, partner_ar2_rsrc, (idx * 2 + 1) * 4, cache_modifier=0
                )
                if const_expr((not keep_regs) and (not use_ar_lds)):
                    bo.buffer_store(
                        v_lo, my_self_ar2_rsrc, (idx * 2) * 4, cache_modifier=0
                    )
                    bo.buffer_store(
                        v_hi, my_self_ar2_rsrc, (idx * 2 + 1) * 4, cache_modifier=0
                    )

    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    # --- Stage 2 (AR2) Sync ---
    f1_base = ((slot * 3 + 1) * MAX_AR_CTAS + bid) * FLAG_STRIDE_I32
    if tid == 0:
        comm_ops.fence_system_release()
        comm_ops.store_i32_global_system_monotonic(
            partner_flg + fx.Int64(f1_base) * 4, tag
        )
        _wait_flag(my_flg + fx.Int64(f1_base) * 4, tag)
    gpu.barrier()
    _ar_prof(c, prof_base, 2)

    # --- Stage 2 Reduce (sock0 + sock1) -> own shard (+ keep_out in regs or ar_lds) ---
    my_ar2_rsrc = rsrc(uniform64(my_pay + fx.Int64(ar2_off)))
    my_ag_slot_off = fx.Int64(ag_off) + fx.Int64(local) * fx.Int64(q_bytes)
    if const_expr(zero_copy):
        own_out_rsrc = rsrc(uniform64(my_pay + my_ag_slot_off))
        own_out_cm = 0
    else:
        own_out_rsrc = rsrc(uniform64(out + fx.Int64(local) * fx.Int64(q_bytes)))
        own_out_cm = CM_DEV
    is_sock0 = sock == 0
    keep_out = iters <= 4
    saved_out = []

    # Issue remote AR2 CM_SYS loads in 2-iter batches (overlaps HBM latency with <=16 VGPRs!)
    for b0 in range_constexpr(0, iters, 2):
        b1 = min(b0 + 2, iters)
        pre_r_bf = []
        pre_r_lo = []
        pre_r_hi = []
        for i in range_constexpr(b0, b1):
            idx_c = fx.min(base_idx + i * THREADS + tid, q_vecs - 1)
            if const_expr(ar2_bf16):
                pre_r_bf.append(
                    fx.Vector(
                        bo.buffer_load(
                            my_ar2_rsrc,
                            idx_c * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_SYS,
                        )
                    )
                )
            else:
                pre_r_lo.append(
                    fx.Vector(
                        bo.buffer_load(
                            my_ar2_rsrc,
                            (idx_c * 2) * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CM_SYS,
                        )
                    )
                )
                pre_r_hi.append(
                    fx.Vector(
                        bo.buffer_load(
                            my_ar2_rsrc,
                            (idx_c * 2 + 1) * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=CM_SYS,
                        )
                    )
                )
        for bi, i in enumerate(range(b0, b1)):
            idx = base_idx + i * THREADS + tid
            in_b = idx < end_idx
            idx_c = fx.min(idx, q_vecs - 1)
            if const_expr(ar2_bf16):
                r_bf = pre_r_bf[bi]
                if const_expr(keep_regs):
                    s_bf = saved_bf[i]
                elif const_expr(use_ar_lds):
                    s_bf = fx.Vector(
                        fx.ptr_load(
                            c["ar_lds"] + (i * THREADS + tid) * 8,
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    ).bitcast(fx.Int32)
                else:
                    s_bf = fx.Vector(
                        bo.buffer_load(
                            my_self_ar2_rsrc,
                            idx_c * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=0,
                        )
                    )
                s_f = _unpack_bf16x8(s_bf)
                r_f = _unpack_bf16x8(r_bf)
                tot = [
                    is_sock0.select(s_f[j], r_f[j]) + is_sock0.select(r_f[j], s_f[j])
                    for j in range(8)
                ]
            else:
                r_lo = pre_r_lo[bi]
                r_hi = pre_r_hi[bi]
                if const_expr(keep_regs):
                    s_lo = saved_lo[i]
                    s_hi = saved_hi[i]
                elif const_expr(use_ar_lds):
                    s_lo = fx.Vector(
                        fx.ptr_load(
                            c["ar_lds"] + (i * THREADS + tid) * 8,
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    s_hi = fx.Vector(
                        fx.ptr_load(
                            c["ar_lds"] + ((i * THREADS + tid) * 8 + 4),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                else:
                    s_lo = fx.Vector(
                        bo.buffer_load(
                            my_self_ar2_rsrc,
                            (idx_c * 2) * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=0,
                        )
                    )
                    s_hi = fx.Vector(
                        bo.buffer_load(
                            my_self_ar2_rsrc,
                            (idx_c * 2 + 1) * 4,
                            vec_width=4,
                            dtype=T.f32,
                            cache_modifier=0,
                        )
                    )
                tot = [
                    is_sock0.select(s_lo[j], r_lo[j])
                    + is_sock0.select(r_lo[j], s_lo[j])
                    for j in range(4)
                ] + [
                    is_sock0.select(s_hi[j], r_hi[j])
                    + is_sock0.select(r_hi[j], s_hi[j])
                    for j in range(4)
                ]
            out_vec = _pack_bf16x8(tot)
            if const_expr(keep_out):
                saved_out.append(out_vec)
            elif const_expr(use_ar_lds):
                fx.ptr_store(
                    out_vec.bitcast(fx.Float32),
                    c["ar_lds"] + (i * THREADS + tid) * 8,
                )
            if in_b:
                bo.buffer_store(
                    out_vec, own_out_rsrc, idx * 4, cache_modifier=own_out_cm
                )

    # --- Stage 3 (AG4) Push: 1-peer-at-a-time contiguous bursts (zero BAR thrash,
    # zero `own_out_rsrc` reloads via `saved_out` or `ar_lds`!) ---
    for s_idx in range_constexpr(3):
        peer_ag_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_ag_slot_off))
        for i in range_constexpr(iters):
            idx = base_idx + i * THREADS + tid
            if idx < end_idx:
                if const_expr(keep_out):
                    ov = saved_out[i]
                elif const_expr(use_ar_lds):
                    ov = fx.Vector(
                        fx.ptr_load(
                            c["ar_lds"] + (i * THREADS + tid) * 8,
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    ).bitcast(fx.Int32)
                else:
                    ov = fx.Vector(
                        bo.buffer_load(
                            own_out_rsrc,
                            idx * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=own_out_cm,
                        )
                    )
                bo.buffer_store(ov, peer_ag_rsrc, idx * 4, cache_modifier=0)

    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    # --- Stage 3 (AG4) Sync ---
    f2_base = ((slot * 3 + 2) * MAX_AR_CTAS + bid) * FLAG_STRIDE_I32
    if tid == 0:
        comm_ops.fence_system_release()
        for s_idx in range_constexpr(3):
            comm_ops.store_i32_global_system_monotonic(
                rot_flg[s_idx] + fx.Int64(f2_base + local) * 4, tag
            )
        _wait_flags3(
            my_flg + fx.Int64(f2_base + rot_dst[0]) * 4,
            my_flg + fx.Int64(f2_base + rot_dst[1]) * 4,
            my_flg + fx.Int64(f2_base + rot_dst[2]) * 4,
            tag,
        )
    gpu.barrier()
    if const_expr(prof_base == 16):
        _ar_prof(c, prof_base, 3)
    if const_expr(prof_base == 2):
        _ar_prof(c, 29, 0)

    if const_expr(not zero_copy):
        # --- Stage 3 Local Gather: copy 3 received shards into `out` (`CM_DEV`) ---
        for p in range_constexpr(4):
            if local != p:
                src_ag_rsrc = rsrc(
                    uniform64(my_pay + fx.Int64(ag_off + p * q_bytes))
                )
                for i in range_constexpr(iters):
                    idx = base_idx + i * THREADS + tid
                    if idx < end_idx:
                        gv = fx.Vector(
                            bo.buffer_load(
                                src_ag_rsrc,
                                idx * 4,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=CM_SYS,
                            )
                        )
                        bo.buffer_store(
                            gv, out_rsrc, (p * q_vecs + idx) * 4, cache_modifier=CM_DEV
                        )


@traced
def run_addr(
    c,
    in_addr,
    out_addr,
    rdy_name,
    done_name,
    rows,
    seq,
    wbid=None,
    n_producers=None,
    prof_base=None,
    zero_copy=True,
    ar_cap=None,
):
    """Execute the 2-socket PCIe collective on worker CTAs `wbid in 0 .. ar_ctas(rows) - 1`."""
    cap = c.get("pcie_ar_cap", MAX_AR_CTAS) if ar_cap is None else ar_cap
    n_ar = ar_ctas(rows, cap)
    wb = c["bid"] if wbid is None else wbid
    n_prod = c["blocks"] if n_producers is None else n_producers
    if wb < n_ar:
        if c["tid"] < n_prod:
            c["poll"]([(c[rdy_name], c["tid"], 1)])
        gpu.barrier()
        _ar_prof(c, prof_base, 0)
        if const_expr(rows <= HCA_MAX_ROWS):
            _run_hca2(c, in_addr, out_addr, rows, seq, wb, prof_base=prof_base, cap=cap)
        else:
            _run_3stage(
                c,
                in_addr,
                out_addr,
                rows,
                seq,
                wb,
                prof_base=prof_base,
                zero_copy=zero_copy,
                cap=cap,
            )
        wait_vmem()
        gpu.barrier()
        if const_expr(done_name is not None):
            if c["tid"] == 0:
                c["put"](c[done_name], wb, 1)


@traced
def run(c, in_name, out_name, rdy_name, done_name, rows, seq, prof_base=None, zero_copy=True):
    """Execute the 2-socket PCIe collective on CTAs `0 .. ar_ctas(rows) - 1`."""
    run_addr(
        c,
        c[in_name],
        c[out_name],
        rdy_name,
        done_name,
        rows,
        seq,
        prof_base=prof_base,
        zero_copy=zero_copy,
    )
