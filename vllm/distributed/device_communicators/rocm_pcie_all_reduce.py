# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone FlyDSL exact BF16 -> FP32 -> BF16 2-socket PCIe all-reduce for 8x MI350P.

Topology: 8x AMD Instinct MI350P (gfx950, 128 CUs / 4 XCDs), 2x4 PCIe Gen5 x16
sockets `{0,1,2,3}` and `{4,5,6,7}`, non-coherent P2P enabled.

Two regimes over `PeerPcieHeap` (finegrained/cached IPC payloads + uncached `0x3`
posted sync flags, 16B coalesced `buffer_store_dwordx4` stores, Latin-square
rotated peer scheduling to eliminate 3-to-1 PCIe RX incast):

  1. **2-lap HCA** (`rows <= hca_max_rows`, default 2):
     - Lap 1: intra-socket 4-rank gather of BF16 partials -> deterministic FP32
       rank-order sum `(((r0 + r1) + r2) + r3)` on socket 0 and
       `(((r4 + r5) + r6) + r7)` on socket 1.
     - Lap 2: cross-socket pair `r <-> r^4` exchange of FP32 socket sums ->
       deterministic FP32 sum `sock0 + sock1` -> single-rounding BF16 store.

  2. **3-stage `RS4 -> AR2(r^4) -> AG4`** (`rows > hca_max_rows`):
     - Stage 1 (RS4): intra-socket 4-rank reduce-scatter of 1/4 columns (rotated
       `dst = (local + step) & 3`, zero PCIe incast) -> deterministic FP32
       rank-order sum kept in registers.
     - Stage 2 (AR2): cross-socket pair `r <-> r^4` exchange (`ar2_fp32=True`
       for exact zero-intermediate-rounding FP32 tree sum, or `ar2_fp32=False`
       for 2x lower cross-socket bandwidth with identical accuracy to RCCL) ->
       deterministic FP32 sum `sock0 + sock1` -> BF16 pack.
     - Stage 3 (AG4): intra-socket 4-rank all-gather of final BF16 chunks
       (rotated `dst = (local + step) & 3`, zero PCIe incast) -> write to `out`.

Every rank executes the exact same floating-point reduction tree, guaranteeing
100% bit-identical BF16 outputs across all 8 ranks. Device-side step
counters with a 4-slot ring buffer make the kernel CUDA-graph safe with zero
host-side counter bumps and zero flag re-arming. All launches advance all
counters and use the same flag addresses, so one runner can serve any mix of
row counts.
"""

import importlib.util
from collections.abc import Collection
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

from .rocm_pcie_ipc_peer import PeerPcieHeap

logger = init_logger(__name__)

HIDDEN = 8192
WORLD_SIZE = 8
NUM_SLOTS = 4
MAX_ROWS = 112
MAX_CTAS = 128
THREADS = 256

CM_DEV = 16
CM_SYS = 17

_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


def check_mi350p_pcie_support() -> tuple[bool, str]:
    """Return `(supported, reason)` for 8x gfx950 PCIe-only topology."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False, "requires ROCm platform"

    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False, "requires gfx950 (CDNA4)"

    if not torch.cuda.is_available() or torch.accelerator.device_count() < WORLD_SIZE:
        count = torch.accelerator.device_count() if torch.cuda.is_available() else 0
        return False, f"requires at least {WORLD_SIZE} GPUs, found {count}"

    physical_ids = [
        current_platform.device_id_to_physical_device_id(i) for i in range(WORLD_SIZE)
    ]
    try:
        from amdsmi import (
            AmdSmiException,
            amdsmi_get_processor_handles,
            amdsmi_init,
            amdsmi_shut_down,
            amdsmi_topo_get_link_type,
        )
    except ImportError:
        if current_platform.is_fully_connected(physical_ids):
            return False, "requires PCIe-only 8-GPU topology (detected xGMI mesh)"
        return True, ""

    try:
        amdsmi_init()
        try:
            handles = amdsmi_get_processor_handles()
            # Link type 1 == PCIe (type 2 == xGMI)
            pcie_only = all(
                amdsmi_topo_get_link_type(handles[a], handles[b])["type"] == 1
                for i, a in enumerate(physical_ids)
                for b in physical_ids[i + 1 :]
            )
        finally:
            amdsmi_shut_down()
    except AmdSmiException:
        if current_platform.is_fully_connected(physical_ids):
            return False, "requires PCIe-only 8-GPU topology (detected xGMI mesh)"
        return True, ""

    if not pcie_only:
        return False, "requires PCIe-only 8-GPU topology (not xGMI)"

    return True, ""


def is_supported_mi350p_pcie_topology() -> bool:
    """Return True if the host has an 8x gfx950 PCIe-only topology."""
    return check_mi350p_pcie_support()[0]


def default_launch_config(rows: int, algo: str) -> tuple[int, int]:
    """Pick `(blocks, threads)` balanced across MI350P's 4 XCDs.

    With L2 write-back stores + `fence_system_release` (`buffer_wbl2` per CTA),
    using 1-2 CTAs per XCD (`blocks` = 4 or 8) with wide CTAs (256-512 threads)
    minimizes serialized XCD-wide L2 flushes while saturating PCIe Gen5 x16.
    """
    if algo == "hca2":
        if rows <= 1:
            return 4, 256
        return 4, 512
    # 3-stage RS4 -> AR2 -> AG4: Q_vec = rows * (hidden // 32)
    if rows < 16:
        return 4, 512
    return 8, 512


def default_blocks(rows: int, algo: str) -> int:
    return default_launch_config(rows, algo)[0]


def _slot_bytes_for(max_rows: int = MAX_ROWS, hidden: int = HIDDEN) -> int:
    """Payload bytes per ring slot covering both HCA2 (<=32 rows) and 3-stage."""
    q_bytes = max_rows * (hidden // 4) * 2
    three_stage = 10 * q_bytes  # rs[4] + ar2_fp32[2] + ag[4]
    hca_max = min(max_rows, 32) * hidden * 2 * 6  # lap1[4] + lap2_fp32[2]
    raw = max(three_stage, hca_max)
    return -(-raw // 4096) * 4096


def _flag_bytes_for() -> int:
    """Uncached flag bytes: 4 slots x 3 stages x MAX_CTAS x 64B cache line."""
    return NUM_SLOTS * 3 * MAX_CTAS * 64


def _run_compiled(launcher, *args) -> None:
    import flydsl.compiler as flyc

    cf = getattr(launcher, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    launcher._cf = flyc.compile(launcher, *args)


def _make_helpers():
    """Shared FlyDSL device helpers (imported lazily on GPU worker)."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T

    def rsrc(addr):
        return bo.create_buffer_resource_from_addr(addr)

    def uniform(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

    def uniform64(v):
        v = fx.Int64(v)
        return (fx.Int64(uniform(fx.Int32(v >> 32))) << 32) | fx.Int64(
            fx.Uint32(uniform(fx.Int32(v)))
        )

    def load_ptr64(table, idx):
        pw = fx.Vector(
            bo.buffer_load(rsrc(table), fx.Int32(idx) * 2, vec_width=2, dtype=T.i32)
        )
        return (fx.Int64(uniform(pw[1])) << 32) | fx.Int64(fx.Uint32(uniform(pw[0])))

    def bf2_f32(w):
        lo = (w << 16).bitcast(fx.Float32)
        hi = (w & fx.Int32(-65536)).bitcast(fx.Float32)
        return lo, hi

    def bf16_pair_i32(a, b):
        return (
            fx.Vector.from_elements([a, b], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )

    def unpack_bf16x8(vec4_i32):
        f0, f1 = bf2_f32(vec4_i32[0])
        f2, f3 = bf2_f32(vec4_i32[1])
        f4, f5 = bf2_f32(vec4_i32[2])
        f6, f7 = bf2_f32(vec4_i32[3])
        return (f0, f1, f2, f3, f4, f5, f6, f7)

    def pack_bf16x8(fs):
        return fx.Vector.from_elements(
            [
                bf16_pair_i32(fs[0], fs[1]),
                bf16_pair_i32(fs[2], fs[3]),
                bf16_pair_i32(fs[4], fs[5]),
                bf16_pair_i32(fs[6], fs[7]),
            ],
            fx.Int32,
        )

    return (
        rsrc,
        uniform,
        uniform64,
        load_ptr64,
        unpack_bf16x8,
        pack_bf16x8,
    )


def build_hca2_kernel(
    *,
    rows: int,
    hidden: int = HIDDEN,
    blocks: int | None = None,
    threads: int | None = None,
    slot_stride_bytes: int | None = None,
    store_cm: int = 0,
    use_rel_fence: bool = True,
    use_acq_fence: bool = False,
    load_cm: int = CM_SYS,
):
    """Build 2-lap HCA kernel: intra-socket 4-rank gather/sum -> cross-socket r^4."""
    if hidden % 8 != 0:
        raise ValueError(f"hidden ({hidden}) must be divisible by 8")
    def_b, def_t = default_launch_config(rows, "hca2")
    if blocks is None:
        blocks = def_b
    if threads is None:
        threads = def_t
    if slot_stride_bytes is None:
        slot_stride_bytes = _slot_bytes_for(max(MAX_ROWS, rows), hidden=hidden)

    key = (
        "hca2",
        rows,
        hidden,
        blocks,
        threads,
        slot_stride_bytes,
        store_cm,
        use_rel_fence,
        use_acq_fence,
        load_cm,
    )
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
    from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr.typing import Int32, Int64, T

    rsrc, uniform, uniform64, load_ptr64, unpack_bf16x8, pack_bf16x8 = _make_helpers()

    n_vecs = rows * (hidden // 8)
    m_bytes = n_vecs * 16
    lap2_off = 4 * m_bytes
    # 128B-aligned (8 x 16B) strictly disjoint CTA slices -> zero overlap
    cta_vecs = -(-((n_vecs + blocks - 1) // blocks) // 8) * 8
    iters = max(1, (cta_vecs + threads - 1) // threads)

    @flyc.kernel
    def khca2(
        x_in: Int64,
        out: Int64,
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        rank: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        ctr_rsrc = rsrc(step_ctrs)
        epoch = uniform(
            fx.Int32(
                bo.buffer_load(
                    ctr_rsrc, bid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
        )
        tag = epoch + 1
        slot = epoch & (NUM_SLOTS - 1)
        slot_off = fx.Int64(slot) * fx.Int64(slot_stride_bytes)

        r_u = uniform(rank)
        sock = uniform(r_u >> 2)
        local = uniform(r_u & 3)
        partner = uniform(r_u ^ 4)
        sock_base = uniform(sock << 2)

        # Rotated intra-socket peer handles: step=1,2,3 -> (local + step) & 3
        rot_pay = [
            uniform64(
                load_ptr64(payload_ptrs, sock_base + uniform((local + step) & 3))
                + slot_off
            )
            for step in range(1, 4)
        ]
        rot_flg = [
            load_ptr64(flag_ptrs, sock_base + uniform((local + step) & 3))
            for step in range(1, 4)
        ]
        my_pay = uniform64(load_ptr64(payload_ptrs, r_u) + slot_off)
        my_flg = load_ptr64(flag_ptrs, r_u)
        partner_pay = uniform64(load_ptr64(payload_ptrs, partner) + slot_off)
        partner_flg = load_ptr64(flag_ptrs, partner)

        x_rsrc = rsrc(x_in)
        out_rsrc = rsrc(out)

        base_v = bid * cta_vecs
        end_v = fx.min(base_v + cta_vecs, n_vecs)
        my_slot_off = fx.Int64(local) * fx.Int64(m_bytes)

        # Load own BF16 vectors once into registers
        self_vecs = []
        for i in range_constexpr(iters):
            v = base_v + i * threads + tid
            sv = fx.Vector(
                bo.buffer_load(
                    x_rsrc,
                    fx.min(v, n_vecs - 1) * 4,
                    vec_width=4,
                    dtype=T.i32,
                )
            )
            self_vecs.append(sv)

        # --- Lap 1 Push (Latin-square rotated order: zero 3-to-1 PCIe incast) ---
        for s_idx in range_constexpr(3):
            peer_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_slot_off))
            for i in range_constexpr(iters):
                v = base_v + i * threads + tid
                if v < end_v:
                    bo.buffer_store(
                        self_vecs[i], peer_rsrc, v * 4, cache_modifier=store_cm
                    )

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        # --- Lap 1 Sync ---
        f0_base = ((slot * 3 + 0) * MAX_CTAS + bid) * 16
        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            for s_idx in range_constexpr(3):
                comm_ops.store_i32_global_system_monotonic(
                    rot_flg[s_idx] + fx.Int64(f0_base + local) * 4, tag
                )
            for p in range_constexpr(4):
                if local != p:
                    faddr = my_flg + fx.Int64(f0_base + p) * 4
                    cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
                    while cur != tag:
                        rocdl.s_sleep(1)
                        cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
        gpu.barrier()

        # --- Lap 1 Reduce (deterministic rank order 0,1,2,3) + Lap 2 Push (FP32) ---
        partner_lap2_rsrc = rsrc(uniform64(partner_pay + fx.Int64(lap2_off)))
        my_lap1_rsrcs = [
            rsrc(uniform64(my_pay + fx.Int64(p * m_bytes))) for p in range(4)
        ]
        saved_lo = []
        saved_hi = []

        for i in range_constexpr(iters):
            v = base_v + i * threads + tid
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
                            cache_modifier=load_cm,
                        )
                    )
                fs = unpack_bf16x8(rv)
                if const_expr(p == 0):
                    acc = [fs[j] for j in range(8)]
                else:
                    acc = [acc[j] + fs[j] for j in range(8)]
            v_lo = fx.Vector.from_elements([acc[0], acc[1], acc[2], acc[3]], fx.Float32)
            v_hi = fx.Vector.from_elements([acc[4], acc[5], acc[6], acc[7]], fx.Float32)
            saved_lo.append(v_lo)
            saved_hi.append(v_hi)
            if in_b:
                bo.buffer_store(
                    v_lo, partner_lap2_rsrc, (v * 2) * 4, cache_modifier=store_cm
                )
                bo.buffer_store(
                    v_hi, partner_lap2_rsrc, (v * 2 + 1) * 4, cache_modifier=store_cm
                )

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        # --- Lap 2 Sync (cross-socket partner r^4) ---
        f1_base = ((slot * 3 + 1) * MAX_CTAS + bid) * 16
        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            comm_ops.store_i32_global_system_monotonic(
                partner_flg + fx.Int64(f1_base) * 4, tag
            )
            faddr = my_flg + fx.Int64(f1_base) * 4
            cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            while cur != tag:
                rocdl.s_sleep(1)
                cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
        # Advance the counters of all MAX_CTAS workgroups, also those this launch
        # does not have, so launches of different sizes stay on the same step.
        ctr = bid + tid * blocks
        if ctr < MAX_CTAS:
            bo.buffer_store(tag, ctr_rsrc, ctr, cache_modifier=CM_DEV)
        gpu.barrier()

        # --- Lap 2 Reduce (deterministic sock0 + sock1 in FP32) -> BF16 out ---
        my_lap2_rsrc = rsrc(uniform64(my_pay + fx.Int64(lap2_off)))
        is_sock0 = sock == 0
        for i in range_constexpr(iters):
            v = base_v + i * threads + tid
            if v < end_v:
                r_lo = fx.Vector(
                    bo.buffer_load(
                        my_lap2_rsrc,
                        (v * 2) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=load_cm,
                    )
                )
                r_hi = fx.Vector(
                    bo.buffer_load(
                        my_lap2_rsrc,
                        (v * 2 + 1) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=load_cm,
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
                bo.buffer_store(pack_bf16x8(tot), out_rsrc, v * 4)

    _STREAM = fx.Stream(None)

    @flyc.jit
    def launch(
        x_in: Int64,
        out: Int64,
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        rank: Int32,
        stream: fx.Stream = _STREAM,
    ):
        khca2(x_in, out, payload_ptrs, flag_ptrs, step_ctrs, rank).launch(
            grid=(blocks,), block=(threads,), stream=stream
        )

    _KERNEL_CACHE[key] = launch
    return launch


def build_3stage_kernel(
    *,
    rows: int,
    hidden: int = HIDDEN,
    blocks: int | None = None,
    threads: int | None = None,
    slot_stride_bytes: int | None = None,
    ar2_fp32: bool = True,
    store_cm: int = 0,
    use_rel_fence: bool = True,
    use_acq_fence: bool = False,
    load_cm: int = CM_SYS,
):
    """Build 3-stage hierarchical PCIe AR kernel: RS4 -> AR2(r^4) -> AG4."""
    if hidden % 32 != 0:
        raise ValueError(f"hidden ({hidden}) must be divisible by 32")
    def_b, def_t = default_launch_config(rows, "3stage")
    if blocks is None:
        blocks = def_b
    if threads is None:
        threads = def_t
    if slot_stride_bytes is None:
        slot_stride_bytes = _slot_bytes_for(max(MAX_ROWS, rows), hidden=hidden)

    key = (
        "3stage",
        rows,
        hidden,
        blocks,
        threads,
        slot_stride_bytes,
        ar2_fp32,
        store_cm,
        use_rel_fence,
        use_acq_fence,
        load_cm,
    )
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
    from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr.typing import Int32, Int64, T

    rsrc, uniform, uniform64, load_ptr64, unpack_bf16x8, pack_bf16x8 = _make_helpers()

    q_vecs = rows * (hidden // 32)  # 1/4 of total 16B vectors = rows * 256 (H=8192)
    q_bytes = q_vecs * 16
    rs_off = 0
    ar2_off = 4 * q_bytes
    ag_off = ar2_off + 2 * q_bytes

    # 128B-aligned (8 x 16B) strictly disjoint CTA slices within each quarter shard
    cta_vecs = -(-((q_vecs + blocks - 1) // blocks) // 8) * 8
    iters = max(1, (cta_vecs + threads - 1) // threads)

    @flyc.kernel
    def k3stage(
        x_in: Int64,
        out: Int64,
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        rank: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        ctr_rsrc = rsrc(step_ctrs)
        epoch = uniform(
            fx.Int32(
                bo.buffer_load(
                    ctr_rsrc, bid, vec_width=1, dtype=T.i32, cache_modifier=CM_DEV
                )
            )
        )
        tag = epoch + 1
        slot = epoch & (NUM_SLOTS - 1)
        slot_off = fx.Int64(slot) * fx.Int64(slot_stride_bytes)

        r_u = uniform(rank)
        sock = uniform(r_u >> 2)
        local = uniform(r_u & 3)
        partner = uniform(r_u ^ 4)
        sock_base = uniform(sock << 2)

        # Latin-square rotated intra-socket targets: dst = (local + step) & 3
        rot_dst = [uniform((local + step) & 3) for step in range(1, 4)]
        rot_pay = [
            uniform64(load_ptr64(payload_ptrs, sock_base + rot_dst[s]) + slot_off)
            for s in range(3)
        ]
        rot_flg = [load_ptr64(flag_ptrs, sock_base + rot_dst[s]) for s in range(3)]
        my_pay = uniform64(load_ptr64(payload_ptrs, r_u) + slot_off)
        my_flg = load_ptr64(flag_ptrs, r_u)
        partner_pay = uniform64(load_ptr64(payload_ptrs, partner) + slot_off)
        partner_flg = load_ptr64(flag_ptrs, partner)

        out_rsrc = rsrc(out)

        base_idx = bid * cta_vecs
        end_idx = fx.min(base_idx + cta_vecs, q_vecs)
        my_rs_slot_off = fx.Int64(rs_off) + fx.Int64(local) * fx.Int64(q_bytes)

        # --- Stage 1 (RS4) Push (Latin-square rotated order, zero PCIe incast) ---
        for s_idx in range_constexpr(3):
            dst_q = rot_dst[s_idx]
            src_x_rsrc = rsrc(uniform64(x_in + fx.Int64(dst_q) * fx.Int64(q_bytes)))
            peer_rs_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_rs_slot_off))
            for i in range_constexpr(iters):
                idx = base_idx + i * threads + tid
                if idx < end_idx:
                    xv = fx.Vector(
                        bo.buffer_load(src_x_rsrc, idx * 4, vec_width=4, dtype=T.i32)
                    )
                    bo.buffer_store(xv, peer_rs_rsrc, idx * 4, cache_modifier=store_cm)

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        # --- Stage 1 (RS4) Sync ---
        f0_base = ((slot * 3 + 0) * MAX_CTAS + bid) * 16
        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            for s_idx in range_constexpr(3):
                comm_ops.store_i32_global_system_monotonic(
                    rot_flg[s_idx] + fx.Int64(f0_base + local) * 4, tag
                )
            for p in range_constexpr(4):
                if local != p:
                    faddr = my_flg + fx.Int64(f0_base + p) * 4
                    cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
                    while cur != tag:
                        rocdl.s_sleep(1)
                        cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
        gpu.barrier()

        # --- Stage 1 Reduce (deterministic 0,1,2,3) + Stage 2 (AR2) Push ---
        my_rs_rsrcs = [
            rsrc(uniform64(my_pay + fx.Int64(rs_off + p * q_bytes))) for p in range(4)
        ]
        partner_ar2_rsrc = rsrc(uniform64(partner_pay + fx.Int64(ar2_off)))
        own_x_rsrc = rsrc(uniform64(x_in + fx.Int64(local) * fx.Int64(q_bytes)))

        saved_a = []
        saved_b = []

        for i in range_constexpr(iters):
            idx = base_idx + i * threads + tid
            in_b = idx < end_idx
            idx_c = fx.min(idx, q_vecs - 1)
            own_rv = fx.Vector(
                bo.buffer_load(own_x_rsrc, idx_c * 4, vec_width=4, dtype=T.i32)
            )
            acc = [fx.Float32(0.0)] * 8
            for p in range_constexpr(4):
                rv = own_rv
                if local != p:
                    rv = fx.Vector(
                        bo.buffer_load(
                            my_rs_rsrcs[p],
                            idx_c * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=load_cm,
                        )
                    )
                fs = unpack_bf16x8(rv)
                if const_expr(p == 0):
                    acc = [fs[j] for j in range(8)]
                else:
                    acc = [acc[j] + fs[j] for j in range(8)]

            if const_expr(ar2_fp32):
                v_lo = fx.Vector.from_elements(
                    [acc[0], acc[1], acc[2], acc[3]], fx.Float32
                )
                v_hi = fx.Vector.from_elements(
                    [acc[4], acc[5], acc[6], acc[7]], fx.Float32
                )
                saved_a.append(v_lo)
                saved_b.append(v_hi)
                if in_b:
                    bo.buffer_store(
                        v_lo, partner_ar2_rsrc, (idx * 2) * 4, cache_modifier=store_cm
                    )
                    bo.buffer_store(
                        v_hi,
                        partner_ar2_rsrc,
                        (idx * 2 + 1) * 4,
                        cache_modifier=store_cm,
                    )
            else:
                bf_v = pack_bf16x8(acc)
                saved_a.append(bf_v)
                if in_b:
                    bo.buffer_store(
                        bf_v, partner_ar2_rsrc, idx * 4, cache_modifier=store_cm
                    )

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        # --- Stage 2 (AR2) Sync ---
        f1_base = ((slot * 3 + 1) * MAX_CTAS + bid) * 16
        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            comm_ops.store_i32_global_system_monotonic(
                partner_flg + fx.Int64(f1_base) * 4, tag
            )
            faddr = my_flg + fx.Int64(f1_base) * 4
            cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            while cur != tag:
                rocdl.s_sleep(1)
                cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
        gpu.barrier()

        # --- Stage 2 Reduce (sock0 + sock1) -> own out + save for rotated AG4 ---
        my_ar2_rsrc = rsrc(uniform64(my_pay + fx.Int64(ar2_off)))
        own_out_rsrc = rsrc(uniform64(out + fx.Int64(local) * fx.Int64(q_bytes)))
        my_ag_slot_off = fx.Int64(ag_off) + fx.Int64(local) * fx.Int64(q_bytes)
        is_sock0 = sock == 0

        saved_out = []
        for i in range_constexpr(iters):
            idx = base_idx + i * threads + tid
            in_b = idx < end_idx
            idx_c = fx.min(idx, q_vecs - 1)
            if const_expr(ar2_fp32):
                r_lo = fx.Vector(
                    bo.buffer_load(
                        my_ar2_rsrc,
                        (idx_c * 2) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=load_cm,
                    )
                )
                r_hi = fx.Vector(
                    bo.buffer_load(
                        my_ar2_rsrc,
                        (idx_c * 2 + 1) * 4,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=load_cm,
                    )
                )
                s_lo = saved_a[i]
                s_hi = saved_b[i]
                tot = [
                    is_sock0.select(s_lo[j], r_lo[j])
                    + is_sock0.select(r_lo[j], s_lo[j])
                    for j in range(4)
                ] + [
                    is_sock0.select(s_hi[j], r_hi[j])
                    + is_sock0.select(r_hi[j], s_hi[j])
                    for j in range(4)
                ]
            else:
                rem_bf = fx.Vector(
                    bo.buffer_load(
                        my_ar2_rsrc,
                        idx_c * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=load_cm,
                    )
                )
                s_fs = unpack_bf16x8(saved_a[i])
                r_fs = unpack_bf16x8(rem_bf)
                tot = [
                    is_sock0.select(s_fs[j], r_fs[j])
                    + is_sock0.select(r_fs[j], s_fs[j])
                    for j in range(8)
                ]
            out_vec = pack_bf16x8(tot)
            saved_out.append(out_vec)
            if in_b:
                bo.buffer_store(out_vec, own_out_rsrc, idx * 4)

        # --- Stage 3 (AG4) Push (Latin-square rotated order, zero PCIe incast) ---
        for s_idx in range_constexpr(3):
            peer_ag_rsrc = rsrc(uniform64(rot_pay[s_idx] + my_ag_slot_off))
            for i in range_constexpr(iters):
                idx = base_idx + i * threads + tid
                if idx < end_idx:
                    bo.buffer_store(
                        saved_out[i], peer_ag_rsrc, idx * 4, cache_modifier=store_cm
                    )

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        # --- Stage 3 (AG4) Sync ---
        f2_base = ((slot * 3 + 2) * MAX_CTAS + bid) * 16
        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            for s_idx in range_constexpr(3):
                comm_ops.store_i32_global_system_monotonic(
                    rot_flg[s_idx] + fx.Int64(f2_base + local) * 4, tag
                )
            for p in range_constexpr(4):
                if local != p:
                    faddr = my_flg + fx.Int64(f2_base + p) * 4
                    cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
                    while cur != tag:
                        rocdl.s_sleep(1)
                        cur = fx.Int32(comm_ops.load_i32_global_system(faddr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
        # Advance the counters of all MAX_CTAS workgroups, also those this launch
        # does not have, so launches of different sizes stay on the same step.
        ctr = bid + tid * blocks
        if ctr < MAX_CTAS:
            bo.buffer_store(tag, ctr_rsrc, ctr, cache_modifier=CM_DEV)
        gpu.barrier()

        # --- Stage 3 Local Gather: copy 3 received shards into out ---
        for p in range_constexpr(4):
            if local != p:
                src_ag_rsrc = rsrc(uniform64(my_pay + fx.Int64(ag_off + p * q_bytes)))
                for i in range_constexpr(iters):
                    idx = base_idx + i * threads + tid
                    if idx < end_idx:
                        gv = fx.Vector(
                            bo.buffer_load(
                                src_ag_rsrc,
                                idx * 4,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=load_cm,
                            )
                        )
                        bo.buffer_store(gv, out_rsrc, (p * q_vecs + idx) * 4)

    _STREAM = fx.Stream(None)

    @flyc.jit
    def launch(
        x_in: Int64,
        out: Int64,
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        rank: Int32,
        stream: fx.Stream = _STREAM,
    ):
        k3stage(x_in, out, payload_ptrs, flag_ptrs, step_ctrs, rank).launch(
            grid=(blocks,), block=(threads,), stream=stream
        )

    _KERNEL_CACHE[key] = launch
    return launch


class PcieAllReduce:
    """Reusable 8x MI350P 2-socket PCIe exact BF16->FP32->BF16 all-reduce runner."""

    def __init__(
        self,
        rank: int,
        world_size: int,
        device: torch.device,
        *,
        group: dist.ProcessGroup | None = None,
        max_rows: int = MAX_ROWS,
        hidden: int = HIDDEN,
        hca_max_rows: int = 2,
        payload_memory: str = "finegrained",
        ar2_fp32: bool = True,
        store_cm: int = 0,
        use_rel_fence: bool = True,
        use_acq_fence: bool = False,
        load_cm: int = CM_SYS,
        blocks_override: int | None = None,
        threads_override: int | None = None,
    ):
        if world_size != WORLD_SIZE:
            raise ValueError(f"Expected {WORLD_SIZE} GPUs, got {world_size}")
        if hidden % 32 != 0:
            raise ValueError(f"hidden ({hidden}) must be divisible by 32")
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.max_rows = max_rows
        self.hidden = hidden
        self.hca_max_rows = hca_max_rows
        self.payload_memory = payload_memory
        self.ar2_fp32 = ar2_fp32
        self.store_cm = store_cm
        self.use_rel_fence = use_rel_fence
        self.use_acq_fence = use_acq_fence
        self.load_cm = load_cm
        self.blocks_override = blocks_override
        self.threads_override = threads_override

        self.slot_bytes = _slot_bytes_for(max_rows, hidden=hidden)
        self.heap = PeerPcieHeap(
            self.slot_bytes * NUM_SLOTS,
            _flag_bytes_for(),
            group=group,
            rank=rank,
            npes=world_size,
            device=device,
            payload_memory=payload_memory,
        )
        self._step_ctrs = torch.zeros(MAX_CTAS, dtype=torch.int32, device=device)
        self._out_bufs: dict[int, torch.Tensor] = {}

    def reset_state(self) -> None:
        """Reset step counters and flags (must be called collectively across ranks)."""
        torch.accelerator.synchronize(self.device)
        assert self.heap.flags.bytes is not None
        self.heap.flags.bytes.zero_()
        self._step_ctrs.zero_()
        torch.accelerator.synchronize(self.device)

    def algo_for(self, rows: int) -> str:
        return "hca2" if rows <= self.hca_max_rows else "3stage"

    def _get_launcher(self, rows: int, hidden: int):
        algo = self.algo_for(rows)
        def_b, def_t = default_launch_config(rows, algo)
        blocks = self.blocks_override or def_b
        threads = self.threads_override or def_t
        if algo == "hca2":
            return build_hca2_kernel(
                rows=rows,
                hidden=hidden,
                blocks=blocks,
                threads=threads,
                slot_stride_bytes=self.slot_bytes,
                store_cm=self.store_cm,
                use_rel_fence=self.use_rel_fence,
                use_acq_fence=self.use_acq_fence,
                load_cm=self.load_cm,
            )
        return build_3stage_kernel(
            rows=rows,
            hidden=hidden,
            blocks=blocks,
            threads=threads,
            slot_stride_bytes=self.slot_bytes,
            ar2_fp32=self.ar2_fp32,
            store_cm=self.store_cm,
            use_rel_fence=self.use_rel_fence,
            use_acq_fence=self.use_acq_fence,
            load_cm=self.load_cm,
        )

    def __call__(
        self, x_in: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not x_in.is_contiguous() or x_in.dtype != torch.bfloat16 or x_in.dim() != 2:
            raise ValueError(
                f"Expected contiguous 2D bfloat16 tensor, got "
                f"shape={tuple(x_in.shape)}, dtype={x_in.dtype}, "
                f"contiguous={x_in.is_contiguous()}"
            )
        rows, hidden = x_in.shape
        if rows > self.max_rows:
            raise ValueError(f"rows={rows} exceeds max_rows={self.max_rows}")
        if hidden != self.hidden:
            raise ValueError(f"hidden={hidden} does not match configured {self.hidden}")
        if out is None:
            out = self._out_bufs.get(rows)
            if out is None or out.shape != x_in.shape:
                out = torch.empty_like(x_in)
                self._out_bufs[rows] = out
        launcher = self._get_launcher(rows, hidden)
        _run_compiled(
            launcher,
            x_in.data_ptr(),
            out.data_ptr(),
            self.heap.payload_addresses.data_ptr(),
            self.heap.flag_addresses.data_ptr(),
            self._step_ctrs.data_ptr(),
            self.rank,
            torch.cuda.current_stream(self.device),
        )
        return out

    def close(self) -> None:
        self.heap.close()


def decode_row_counts(vllm_config: Any) -> set[int]:
    """Row counts of the decode graphs of the target (1 + K rows per request)
    and of the drafter (1 or K rows per request), up to `MAX_ROWS`."""
    sizes = vllm_config.compilation_config.decode_cudagraph_capture_request_sizes
    k = vllm_config.num_speculative_tokens or 0
    per_request = {1, max(k, 1), 1 + k}
    return {n * q for n in sizes or () for q in per_request if n * q <= MAX_ROWS}


class PcieAllReduceBackend:
    """`CudaCommunicator` backend: `PcieAllReduce` for the row counts of the
    decode graphs. Other row counts stay on the other backends, so that a prompt
    of an unusual length does not compile a kernel while serving.
    Collective over `group` (Gloo)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        hidden: int,
        rows: Collection[int],
    ):
        self.hidden = hidden
        self.rows = frozenset(rows)
        self._ready: set[int] = set()
        self._runner: PcieAllReduce | None = None
        ok = torch.tensor(
            [bool(rows) and importlib.util.find_spec("flydsl") is not None],
            dtype=torch.int32,
        )
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        if ok.item():
            self._runner = PcieAllReduce(
                dist.get_rank(group),
                dist.get_world_size(group),
                device,
                group=group,
                max_rows=max(rows),
                hidden=hidden,
            )
        self.disabled = self._runner is None

    def should_use(self, x: torch.Tensor) -> bool:
        if (
            self.disabled
            or x.dtype != torch.bfloat16
            or x.dim() != 2
            or x.shape[1] != self.hidden
            or x.shape[0] not in self.rows
        ):
            return False
        if x.shape[0] in self._ready:
            return True
        # The first call compiles and launches the kernel, which cannot happen
        # while a graph is captured. Every rank takes the same branch here.
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "PCIe all-reduce: no eager call with %d rows before graph capture; "
                "using the next backend.",
                x.shape[0],
            )
            return False
        return True

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        assert self._runner is not None
        x = x.contiguous()
        out = self._runner(x, torch.empty_like(x))
        self._ready.add(x.shape[0])
        return out

    def destroy(self) -> None:
        if self._runner is not None:
            self._runner.close()
            self._runner = None
        self.disabled = True
