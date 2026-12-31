# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-Mono Kernel 3 (`HB`): 8-wave (512-thread), 128 CTAs.

    32-CTA {0,2} _stage_sync AR3 with pre-AG4 shared-norm fusion (0 `ar23_rdy`
    wait! `HM -> HB` kernel boundary guarantees visibility) ->
    4-stat ffn_boundary_split (128 CTAs) ->
    front (wqkv GEMV + QK-norm + RoPE + KV-insert).
"""

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, range_constexpr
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
from vllm.models.ergo.amd.mono.stages import front as F
from vllm.models.ergo.amd.mono.stages import gemv

SOURCES = kernel_sources(__name__)
H, S_MAX = L.HIDDEN, L.MAX_TOKENS
NRED = L.NRED
FLAGS_OFF = 0
LDS_BYTES = 160 * 1024

_STREAM = fx.Stream(None)

HB_ABI = (
    "shared_scale",
    "post_ffn_w",
    "ffn_bc",
    "ffn_rc",
    "next_w",
    "out",
    "res_out",
    "w_qkv",
    "q_norm_w",
    "k_norm_w",
    "cos_sin",
    "positions",
    "q_out",
    "k_out",
    "v_out",
    "kv_cache",
    "slot_mapping",
    "k_scale",
    "v_scale",
    "scratch",
    "peers",
    "rank",
    "epoch",
    "layer",
    "front",
    "rope",
    "kv",
)

_BUILT_HB: dict = {}


def build_hb(key):
    if key in _BUILT_HB:
        return _BUILT_HB[key]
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
        "Split-Mono HB requires 128-CU TP8 PCIe AR without TPX",
    )
    L.need(1 <= s <= S_MAX, f"HB tokens {s} out of range 1..{S_MAX}")

    sp = L.s_pad(s)
    scr = scratch_layout(s, tp, blocks, pcie_ar=True, split_mono=True)
    b_max_passes = B.split_max_passes(s)
    hg = F.head_groups(s, tp, blocks, no_rearm=True)
    fr_words = 32 * (F.PART_K + gemv.LDS_PAD) // 2

    @fx.struct
    class BLdsB:
        stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]
        bcache: fx.Array[fx.Int32, b_max_passes * THREADS * 4, 16]

    @fx.struct
    class FrLdsB:
        xq: fx.Array[fx.Int32, fr_words, 16]

    @fx.struct
    class ArLdsB:
        buf: fx.Array[fx.Float32, fr_words, 16]

    @fx.union
    class StageLdsB:
        b: BLdsB
        fr: FrLdsB
        ar: ArLdsB

    @fx.struct
    class SmemB:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        red1: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        rs: fx.Array[fx.Int32, 16, 16]

    lds_need = dsl_size_of(SmemB) + dsl_size_of(StageLdsB)
    L.need(lds_need <= LDS_BYTES, f"HB LDS {lds_need} B exceeds {LDS_BYTES} B")

    xcd_mask = (
        (0b0101 if s > L.TILE_M else 15)
        if key.pcie_ar_xcd_mask == 0
        else key.pcie_ar_xcd_mask
    )
    fused_ar2 = use_fused_ar2(key)

    keyed = key_tuple(key, SOURCES)
    name = f"ergo_split_hb_tp{tp}_s{s}_b{blocks}"
    name += "_ar2bf16" if key.pcie_ar2_bf16 else ""
    name += "_prof" if key.profile_stages else ""
    name += f"_ar{key.pcie_ar_cap}" if key.pcie_ar_cap != 32 else ""
    name += "_noxcdrel" if not key.pcie_ar_xcd_release else ""
    name += f"_xm{xcd_mask}" if xcd_mask != 15 else ""
    name += "_far2" if fused_ar2 else ""
    name += "_pkq" if key.wqkv_packed else ""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def khb(
        shared_scale: Int64,
        post_ffn_w: Int64,
        ffn_bc: Int64,
        ffn_rc: Int64,
        next_w: Int64,
        out: Int64,
        res_out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        kv_cache: Int64,
        slot_mapping: Int64,
        k_scale: Int64,
        v_scale: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        front: Int32,
        rope: Int32,
        kv: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(SmemB).peek()
        st = alloc.allocate(StageLdsB)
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
                "packed": {"w_o": key.wo_packed, "w_qkv": key.wqkv_packed},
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
                "y_pick": True,
                "split_b": True,
                "kv_bs": key.kv_block_size,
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
                "xq_lds": st.fr.peek().xq.ptr,
                "ar_lds": st.ar.peek().buf.ptr,
                "ar_lds_words": fr_words,
                "stats": st.b.peek().stats.ptr,
                "bcache": st.b.peek().bcache.ptr,
                "args": {
                    "shared_scale": shared_scale,
                    "post_ffn_w": post_ffn_w,
                    "ffn_bc": ffn_bc,
                    "ffn_rc": ffn_rc,
                    "next_w": next_w,
                    "out": out,
                    "res_out": res_out,
                    "w_qkv": w_qkv,
                    "q_norm_w": q_norm_w,
                    "k_norm_w": k_norm_w,
                    "cos_sin": cos_sin,
                    "positions": positions,
                    "q_out": q_out,
                    "k_out": k_out,
                    "v_out": v_out,
                    "rope": rope,
                    "kv_cache": kv_cache,
                    "slot_mapping": slot_mapping,
                    "k_scale": k_scale,
                    "v_scale": v_scale,
                    "kv": kv,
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
            c["ar2_read"] = AR_PCIE.ag_addr(c, seq0 + 1, s)
            c["ar2_read_cm"] = CM_SYS
            c["ar3_read"] = AR_PCIE.ag_addr(c, seq0 + 2, s)
            c["ar3_read_cm"] = CM_SYS
            c["cp"] = {
                n: (sreg(scratch, scr[n][0], n), scr[n][1] // CP.COPIES)
                for n in CP.FLAGS
            }

            prof = key.profile_stages
            _prof_mark(c, prof, 16)
            # Zero HM's claim slot (slot 1) safely after HM exited
            AR_PCIE.zero_claim_slot(c, 1)
            # 1. 32-CTA {0,2} _stage_sync AR3 with pre-AG4 shared-norm fusion
            AR_PCIE.run_addr(
                c,
                c["ar23_in"] + fx.Int64(s * H * 2),
                c["ar23_out"] + fx.Int64(s * H * 2),
                None,
                "ar23_done",
                s,
                seq0 + 2,
                zero_copy=True,
                fuse_shared=fused_ar2,
                skip_rdy_wait=True,
                atomic_claim_slot=2,
            )
            AR_PCIE.wait_done(c, "ar23_done", s)
            AR_PCIE.bump_seq(c, seq0, 3)
            _prof_mark(c, prof, 17)

            # 2. 4-stat ffn_boundary_split (all 128 CTAs) -> res_out, out
            B.stage_ffn_boundary_split(c)
            CP.publish(c, "outf", bid)
            _prof_mark(c, prof, 18)

            # 3. Next layer's attention front (`front` != 0)
            if front != 0:
                f_start = F.gemv_start(blocks, no_rearm=True)
                nctas = F.gemv_ctas(blocks, no_rearm=True)
                ntasks = F.tasks(tp)
                if (bid >= f_start) & (bid < f_start + nctas):
                    t0 = bid - f_start
                    fops = F.loads(c, t0)
                    F.wait_out(c)
                    full = ntasks // nctas
                    rem = ntasks % nctas
                    if const_expr(full == 2 and rem == 0 and (nctas % F.PARTS == 0)):
                        F.stage_gemv_pair(c, t0, t0 + nctas, fops)
                    else:
                        F.stage_gemv(c, t0, fops)
                        for m in range_constexpr(1, full):
                            tk = t0 + m * nctas
                            F.stage_gemv(c, tk, F.loads(c, tk))
                        if const_expr(rem > 0):
                            last_tk = t0 + full * nctas
                            if t0 < rem:
                                F.stage_gemv(c, last_tk, F.loads(c, last_tk))
                h0 = F.head_start(blocks)
                if (bid >= h0) & (bid < h0 + F.heads(tp) * hg):
                    h = bid - h0
                    F.stage_head(c, h % F.heads(tp), h // F.heads(tp), hg)
            _prof_mark(c, prof, 19)

    @flyc.jit
    def launch_hb(
        shared_scale: Int64,
        post_ffn_w: Int64,
        ffn_bc: Int64,
        ffn_rc: Int64,
        next_w: Int64,
        out: Int64,
        res_out: Int64,
        w_qkv: Int64,
        q_norm_w: Int64,
        k_norm_w: Int64,
        cos_sin: Int64,
        positions: Int64,
        q_out: Int64,
        k_out: Int64,
        v_out: Int64,
        kv_cache: Int64,
        slot_mapping: Int64,
        k_scale: Int64,
        v_scale: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        front: Int32,
        rope: Int32,
        kv: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        khb(
            shared_scale,
            post_ffn_w,
            ffn_bc,
            ffn_rc,
            next_w,
            out,
            res_out,
            w_qkv,
            q_norm_w,
            k_norm_w,
            cos_sin,
            positions,
            q_out,
            k_out,
            v_out,
            kv_cache,
            slot_mapping,
            k_scale,
            v_scale,
            scratch,
            peers,
            rank,
            epoch,
            layer,
            front,
            rope,
            kv,
        ).launch(grid=(blocks,), block=(THREADS,), stream=stream)

    _BUILT_HB[key] = launch_hb
    return launch_hb
