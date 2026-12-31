# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-Mono Kernel 1 (`HA`): 8-wave (512-thread), 128 CTAs.

    oproj (128 CTAs) -> 32-CTA {0,2} _stage_sync AR1 (SPI-proof atomic claim) ->
    attn_boundary_split (128 CTAs) -> router_split128 (128 CTAs) ->
    local_route_parallel (128 CTAs) -> ExpertSchedule (CTA 0, unlimited S,
    writes `sched_g` + zeroes `ug_ctr`/`ready_g`) ->
    shared_up_split128 (128 CTAs) -> shared_down_split128 (128 CTAs).
"""

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr.typing import Int32, Int64

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import THREADS, WAVES
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common import guard
from vllm.models.ergo.amd.mono.common.plan import kernel_sources, key_tuple
from vllm.models.ergo.amd.mono.common.sync import Mailbox, sreg
from vllm.models.ergo.amd.mono.ops import CM_SYS, ld_ptr64
from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE
from vllm.models.ergo.amd.mono.stages import boundary as B
from vllm.models.ergo.amd.mono.stages import gemv
from vllm.models.ergo.amd.mono.stages import route as R
from vllm.models.ergo.amd.mono.stages import shared as SH

SOURCES = kernel_sources(__name__)
H, S_MAX = L.HIDDEN, L.MAX_TOKENS
NRED = L.NRED
FLAGS_OFF = 0
LDS_BYTES = 160 * 1024
M_TILE = 64

_STREAM = fx.Stream(None)

HA_ABI = (
    "core",
    "residual",
    "w_o",
    "post_attn_w",
    "attn_bc",
    "attn_rc",
    "ffn_w",
    "w_gate",
    "router_bias",
    "w_su",
    "w_sd",
    "scratch",
    "peers",
    "rank",
    "epoch",
    "layer",
)

_BUILT_HA: dict = {}


def build_ha(key):
    if key in _BUILT_HA:
        return _BUILT_HA[key]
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
    )

    s, tp, blocks = key.tokens, key.tp, key.blocks
    L.need(
        key.pcie_ar and tp == 8 and blocks == 128 and not key.tpx,
        "Split-Mono HA requires 128-CU TP8 PCIe AR without TPX",
    )
    L.need(1 <= s <= S_MAX, f"HA tokens {s} out of range 1..{S_MAX}")

    core_k, local, si = L.core(tp), L.local(tp), L.si(tp)
    sp = L.s_pad(s)
    scr = scratch_layout(s, tp, blocks, pcie_ar=True, split_mono=True)
    b_max_passes = B.split_max_passes(s)
    mask_words = (s + 31) // 32

    xq_words = 32 * (H // 4 + gemv.LDS_PAD) // 2
    shdn_words = 56 * (si + gemv.LDS_PAD) // 2
    ar_words = xq_words

    @fx.struct
    class BLdsA:
        stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]
        bcache: fx.Array[fx.Int32, b_max_passes * THREADS * 4, 16]

    @fx.struct
    class XqLdsA:
        xq: fx.Array[fx.Int32, xq_words, 16]

    @fx.struct
    class ShDnLdsA:
        hs: fx.Array[fx.Int32, shdn_words, 16]

    @fx.struct
    class ArLdsA:
        buf: fx.Array[fx.Float32, ar_words, 16]

    @fx.struct
    class RouteLdsA:
        route: fx.Array[fx.Int32, sp * 2 * L.TOPK, 16]
        flag: fx.Array[fx.Int32, local, 16]
        mask: fx.Array[fx.Int32, local * mask_words, 16]

    @fx.union
    class StageLdsA:
        b: BLdsA
        xq: XqLdsA
        shdn: ShDnLdsA
        ar: ArLdsA
        rt: RouteLdsA

    @fx.struct
    class SmemA:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        red1: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        rs: fx.Array[fx.Int32, 16, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    lds_need = dsl_size_of(SmemA) + dsl_size_of(StageLdsA)
    L.need(lds_need <= LDS_BYTES, f"HA LDS {lds_need} B exceeds {LDS_BYTES} B")

    xcd_mask = (
        (0b0101 if s > L.TILE_M else 15)
        if key.pcie_ar_xcd_mask == 0
        else key.pcie_ar_xcd_mask
    )

    keyed = key_tuple(key, SOURCES)
    name = f"ergo_split_ha_tp{tp}_s{s}_b{blocks}"
    name += "_ar2bf16" if key.pcie_ar2_bf16 else ""
    name += "_prof" if key.profile_stages else ""
    name += f"_ar{key.pcie_ar_cap}" if key.pcie_ar_cap != 32 else ""
    name += "_noxcdrel" if not key.pcie_ar_xcd_release else ""
    name += f"_xm{xcd_mask}" if xcd_mask != 15 else ""
    name += "_mxsu" if key.shared_up_mxfp8 else ""
    name += "_mxsd" if key.shared_down_mxfp8 else ""
    name += "_pko" if key.wo_packed else ""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kha(
        core: Int64,
        residual: Int64,
        w_o: Int64,
        post_attn_w: Int64,
        attn_bc: Int64,
        attn_rc: Int64,
        ffn_w: Int64,
        w_gate: Int64,
        router_bias: Int64,
        w_su: Int64,
        w_sd: Int64,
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
        lds = alloc.allocate(SmemA).peek()
        st = alloc.allocate(StageLdsA)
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
                "threads": THREADS,
                "mx": {"w_su": key.shared_up_mxfp8, "w_sd": key.shared_down_mxfp8},
                "packed": {"w_o": key.wo_packed, "w_qkv": key.wqkv_packed},
                "tp": tp,
                "blocks": blocks,
                "pcie_ar": True,
                "pcie_ar2_bf16": key.pcie_ar2_bf16,
                "pcie_ar_xcd_release": key.pcie_ar_xcd_release,
                "pcie_ar_xcd_mask": xcd_mask,
                "weight_nt": key.weight_nt,
                "pcie_ar_cap": key.pcie_ar_cap,
                "prof_en": False,
                "prof_slots": PROF_SLOTS,
                "y_pick": True,
                "split_b": True,
                "core": core_k,
                "local": local,
                "si": si,
                "tid": tid,
                "bid": bid,
                "lane": tid % 64,
                "wave": tid // 64,
                "rank": rank,
                "eps": key.eps,
                "put": mb.put,
                "put_bf": mb.put_bf,
                "put_words": mb.put_words,
                "poll": mb.poll,
                "poll_masked": mb.poll_masked,
                "red": lds.red.ptr,
                "red1": lds.red1.ptr,
                "rs": lds.rs.ptr,
                "xq_lds": st.xq.peek().xq.ptr,
                "shdn_hs": st.shdn.peek().hs.ptr,
                "shdn_red1": lds.red1.ptr,
                "ar_lds": st.ar.peek().buf.ptr,
                "ar_lds_words": ar_words,
                "stats": st.b.peek().stats.ptr,
                "bcache": st.b.peek().bcache.ptr,
                "rt": {
                    "route": st.rt.peek().route.ptr,
                    "flag": st.rt.peek().flag.ptr,
                    "mask": st.rt.peek().mask.ptr,
                    "scan": lds.scan.ptr,
                },
                "args": {
                    "core": core,
                    "residual": residual,
                    "w_o": w_o,
                    "post_attn_w": post_attn_w,
                    "attn_bc": attn_bc,
                    "attn_rc": attn_rc,
                    "ffn_w": ffn_w,
                    "w_gate": w_gate,
                    "router_bias": router_bias,
                    "w_su": w_su,
                    "w_sd": w_sd,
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
            c["ar1_read"] = AR_PCIE.ag_addr(c, seq0, s)
            c["ar1_read_cm"] = CM_SYS
            c["cp"] = {
                n: (sreg(scratch, scr[n][0], n), scr[n][1] // CP.COPIES)
                for n in CP.FLAGS
            }

            prof = key.profile_stages
            # Zero previous layer's HB claim slot (slot 2) safely before HB runs
            AR_PCIE.zero_claim_slot(c, 2)
            # 1. oproj (all 128 CTAs) -> 32-CTA {0,2} _stage_sync AR1
            _prof_mark(c, prof, 0)
            B.run_oproj(c, B.o_issue(c))
            _prof_mark(c, prof, 1)
            AR_PCIE.signal_ready(c, "ar1_rdy")
            AR_PCIE.run(
                c,
                "ar1_in",
                "ar1_out",
                "ar1_rdy",
                "ar1_done",
                s,
                seq0,
                zero_copy=True,
                atomic_claim_slot=0,
            )
            AR_PCIE.wait_done(c, "ar1_done", s)
            _prof_mark(c, prof, 2)

            # 2. attn_boundary_split (all 128 CTAs) -> res1, xbuf, xq, xqs
            B.stage_attn_boundary_split(c)
            _prof_mark(c, prof, 3)

            # 3. 128-CTA token-split router
            rops_128 = R.router_loads(c, bid % NRED)
            B.wait_x(c)
            R.stage_router_split128(c, rops_128, B.split_s0(s))

            # 4. Parallel top-8 routing -> route_g + LDS route
            R.local_route_parallel(c)

            # 5. Unlimited-S ExpertSchedule on CTA 0 -> sched_g (+ zero ug_ctr & ready_g)
            if bid == 0:
                R.build_expert_schedule_global(c, m_tile=M_TILE)
            _prof_mark(c, prof, 4)

            # 6. 128-CTA shared_up + shared_down -> ar23_in[0..S)
            SH.stage_up_split128(c)
            _prof_mark(c, prof, 5)
            SH.run_down_split128(c)
            _prof_mark(c, prof, 6)

    @flyc.jit
    def launch_ha(
        core: Int64,
        residual: Int64,
        w_o: Int64,
        post_attn_w: Int64,
        attn_bc: Int64,
        attn_rc: Int64,
        ffn_w: Int64,
        w_gate: Int64,
        router_bias: Int64,
        w_su: Int64,
        w_sd: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kha(
            core,
            residual,
            w_o,
            post_attn_w,
            attn_bc,
            attn_rc,
            ffn_w,
            w_gate,
            router_bias,
            w_su,
            w_sd,
            scratch,
            peers,
            rank,
            epoch,
            layer,
        ).launch(grid=(blocks,), block=(THREADS,), stream=stream)

    _BUILT_HA[key] = launch_ha
    return launch_ha
