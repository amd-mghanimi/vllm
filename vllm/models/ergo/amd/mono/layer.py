# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ergo_layer`: an Ergo MoE decoder layer from its attention core to the next
projection's input, one persistent launch a layer and rank (`BLOCKS` x
`THREADS`, every CTA resident), S <= `MAX_TOKENS` rows:

    oproj   (all CTAs, 512 x 16 rows): wo, bf16 partial -> every rank's AR1
    attn    (CTAs 0 .. 63): AR1, post_attention_norm, the residual mix, ffn_norm
            -> x (`stages.boundary`)
    router  (CTAs 64 .. 127): the 256 fp32 logits, K split 4
    shared  (CTAs 128 ..): the TP-sharded shared expert, bf16 partial -> AR2
    route   (every CTA): sigmoid + bias top-8 and this rank's union of experts
    experts (every CTA): MXFP8 x MXFP4 gate | relu2 | down, the per-expert
            output norm, the route-weighted sum -> AR3 (`stages.experts`)
    ffn     (CTAs 0 .. 63): AR2, AR3, the shared output norm, post_ffn_norm,
            the residual mix -> `res_out`, the next norm -> `out`

Peer regions are double-buffered by the step epoch's parity; every wait runs
under the guard.
"""

from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
import torch
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64
from aiter.ops.flydsl.kernels import buffer_ops as bo

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import (
    BLOCKS,
    SUPPORTED_BLOCKS,
    THREADS,
    WAVES,
    pair_layout,
    peer_bases,
)
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common import guard
from vllm.models.ergo.amd.mono.common.ops import clock
from vllm.models.ergo.amd.mono.common.plan import kernel_sources, key_tuple
from vllm.models.ergo.amd.mono.common.precompile import run_compiled
from vllm.models.ergo.amd.mono.common.sync import (
    Mailbox,
    preg,
    shift,
    sreg,
)
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_SYS,
    ld_i32,
    ld_ptr64,
    rsrc,
    traced,
    uniform,
)
from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE
from vllm.models.ergo.amd.mono.stages import boundary as B
from vllm.models.ergo.amd.mono.stages import experts as E
from vllm.models.ergo.amd.mono.stages import front as F
from vllm.models.ergo.amd.mono.stages import gemv
from vllm.models.ergo.amd.mono.stages import route as R
from vllm.models.ergo.amd.mono.stages import shared as SH
from vllm.models.ergo.amd.mono.stages import tpx as TX

SOURCES = kernel_sources(__name__)
H, S_MAX = L.HIDDEN, L.MAX_TOKENS
# Upstream xGMI peer buffer width (2 * TILE_M = 32): preserves MI355X/MI350X
# uncached PeerBuffer HBM (~54 MiB/GPU) when S_MAX grows for 128-CU PCIe AR.
XGMI_S_MAX = 2 * L.TILE_M
NRED = L.NRED
TAG_SLOTS = 256
FLAGS_OFF = 0  # the guard's peer flags, the peer buffer's first bytes
R0 = NRED  # the router's CTAs: 64 .. 127
U0 = R0 + 64  # the shared up's CTAs: 128 .. 255
LDS_BYTES = 160 * 1024  # a CTA's LDS

_STREAM = fx.Stream(None)


class LayerBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int = L.TP
    blocks: int = BLOCKS
    kv_block_size: int = 16
    eps: float = 1e-12
    # TP-sharded routed experts (`stages.tpx`): w13 / w13s / w2 / w2s are this
    # rank's slices of every expert, enorm every expert's scale
    tpx: bool = False
    # w_su / w_sd are MXFP8 (`shared.pack_mxfp8`), dequantized in registers
    shared_up_mxfp8: bool = False
    shared_down_mxfp8: bool = False
    # w_o / w_qkv hold `gemv.pack_weight`'s layout, not row-major
    wo_packed: bool = False
    wqkv_packed: bool = False
    # 8-GPU 2-socket cached-IPC PCIe collective (MI350P)
    pcie_ar: bool = False
    # Cross-socket AR2 wire precision: False = exact FP32 (32B/8), True = BF16 (16B/8)
    pcie_ar2_bf16: bool = False
    # Optional CTA-0 s_memrealtime stage timestamps into scratch["prof"]
    profile_stages: bool = False


ABI = (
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
    "w13",
    "w13s",
    "w2",
    "w2s",
    "enorm",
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


def step_tag(epoch, slot):
    """This launch's mailbox tag: the step epoch (bumped once a step) and the
    launch's slot, so no pair of another step or launch passes."""
    e = uniform(ld_i32(epoch, 0))
    # masks, not `%`: the int32 epoch wraps negative after 2^31 steps
    return (e & ((1 << 22) - 1)) * TAG_SLOTS + slot + 1


def scratch_layout(
    s: int, tp: int = L.TP, blocks: int = BLOCKS, pcie_ar: bool = False
) -> dict:
    """The mailbox regions (tagged pairs), then the plain buffers, 16 B
    aligned: RES1 (fp32 [S, H]), XBUF (bf16 [S, H]), XQ (e4m3 [S, H]), XQS
    (e8m0 [S, H / 32]), HS (bf16 [S, SI]), INTER (e4m3 [S TOPK, I]) and
    INTERS (an e8m0 a word, [S TOPK, I / 32])."""
    picks = s * L.TOPK
    si = L.si(tp)
    up_groups = SH.up_groups(tp)
    qr = F.qkv_rows(tp)
    mb_items = [
        ("stat1", NRED * s * B.STAT_SLOTS),
        ("stat2", NRED * s * B.STAT_SLOTS),
        ("rpart", R.R_TASKS * s * L.ROWS),
        ("rlog", s * L.EXPERTS),
        ("spart", up_groups * s * L.ROWS if SH.uses_spart(tp, blocks) else 0),
        ("ssqe", picks * blocks),
        ("rstd", picks),
        ("fpart", s * qr * F.PARTS),
    ]
    if pcie_ar:
        mb_items += [
            ("ar1_rdy", blocks),
            ("ar1_done", AR_PCIE.MAX_AR_CTAS),
            ("ar23_rdy", blocks),
            ("ar23_done", AR_PCIE.MAX_AR_CTAS),
        ]
    lay = pair_layout(mb_items)
    buf_items = [
        ("res1", s * H * 4),
        ("xbuf", s * H * 2),
        ("xq", s * H),
        ("xqs", s * H // 32),
        ("hs", s * si * 2),
        ("inter", picks * L.INTER),
        ("inters", picks * E.INTERS_WORDS * 4),
        ("prof", 16 * 8),
    ]
    if pcie_ar:
        buf_items += [
            ("ar1_in", s * H * 2),
            ("ar1_out", s * H * 2),
            ("ar23_in", 2 * s * H * 2),
            ("ar23_out", 2 * s * H * 2),
        ]
    for name, nbytes in buf_items:
        lay |= pair_layout([(name, nbytes // 8)], 16, scratch_bytes(lay))
    # the ready flags, `common.copies` copies each
    for name, pairs in (("xqf", NRED), ("hsf", up_groups), ("outf", NRED)):
        nbytes = CP.COPIES * CP.stride(pairs * 8)
        lay |= pair_layout([(name, nbytes // 8)], 256, scratch_bytes(lay))
    return lay


MAILBOXES = (
    "stat1", "stat2", "rpart", "rlog", "spart", "ssqe", "rstd", "fpart",
)  # fmt: skip
PCIE_MAILBOXES = ("ar1_rdy", "ar1_done", "ar23_rdy", "ar23_done")
BUFFERS = ("res1", "xbuf", "xq", "xqs", "hs", "inter", "inters", "prof")
PCIE_BUFFERS = ("ar1_in", "ar1_out", "ar23_in", "ar23_out")


def scratch_bytes(layout: dict) -> int:
    return max(o + n for o, n in layout.values())


PEER_REGIONS = ("ar1", "ar2", "ar3", "st1", "st2")
# TPX: the SSQE mailbox, INTER / INTERS every rank pushes its part of
TPX_REGIONS = ("tssqe", "tinter", "tinters")


def peer_layout(tp: int = L.TP, blocks: int = BLOCKS):
    """One parity's peer regions at the widest xGMI width (`XGMI_S_MAX`): every
    rank's wo, shared and routed partials, `[src rank][token][hidden]` bf16
    pairs; the column owners' row sums (`B.push_stats`, tagged pairs); then
    TPX's."""
    ar = tp * XGMI_S_MAX * H // 2
    st = NRED * XGMI_S_MAX * B.STAT_SLOTS
    picks = XGMI_S_MAX * L.TOPK
    return pair_layout(
        [("ar1", ar), ("ar2", ar), ("ar3", ar), ("st1", st), ("st2", st)]
        + [
            ("tssqe", picks * blocks),
            ("tinter", picks * L.INTER // 8),
            ("tinters", picks * E.INTERS_WORDS * 4 // 8),
        ],
        start=guard.FLAG_BYTES,
    )


def _half_bytes(tp: int = L.TP, blocks: int = BLOCKS):
    lay = peer_layout(tp, blocks)
    return scratch_bytes(lay) - guard.FLAG_BYTES


def peer_buffer_bytes(
    tp: int = L.TP, blocks: int = BLOCKS, pcie_ar: bool = False
) -> int:
    """A rank's uncached peer buffer: guard flags + either PCIe AR posted sync
    flags or both parities' xGMI sentinel regions."""
    if pcie_ar:
        return AR_PCIE.flag_buffer_bytes()
    return guard.FLAG_BYTES + 2 * _half_bytes(tp, blocks)


def peer_payload_bytes(pcie_ar: bool = False) -> int:
    """A rank's fine-grained IPC payload buffer (0 on xGMI)."""
    return AR_PCIE.payload_buffer_bytes(S_MAX) if pcie_ar else 0


def arm_scratch(
    scratch, s: int, tp: int = L.TP, blocks: int = BLOCKS, pcie_ar: bool = False
) -> None:
    """A width's scratch INTER / INTERS := the sentinel (`E.inter_ready`), once
    at allocation; every launch re-arms them at its end."""
    lay = scratch_layout(s, tp, blocks, pcie_ar=pcie_ar)
    for name in ("inter", "inters"):
        off, n = lay[name]
        scratch[off : off + n].fill_(255)


def arm_peer_regions(peer, pcie_ar: bool = False) -> None:
    """Initialize peer memory before any rank launches:
    - PCIe AR: zero uncached guard + posted arrival flags (tags start at 1)
      and fine-grained payload buffer.
    - xGMI: zero guard flags and fill sentinel regions with 0xFF."""
    if pcie_ar:
        peer.bytes.zero_()
        if peer.payload_bytes is not None:
            peer.payload_bytes.zero_()
        return
    peer.bytes[: guard.FLAG_BYTES].zero_()
    peer.bytes[guard.FLAG_BYTES :].fill_(255)


def _peers(peers, own, epoch, tp: int, blocks: int = BLOCKS):
    """This step's parity half of the peer regions: every rank's and this
    rank's own (`<region>_own`)."""
    play = peer_layout(tp, blocks)
    half = _half_bytes(tp, blocks)
    par = uniform(ld_i32(epoch, 0)) & 1  # signed `% 2` is -1 once it wraps
    bases = peer_bases(peers, tp)
    out = {}
    for region in PEER_REGIONS + TPX_REGIONS:
        off = play[region][0]
        out[region] = [shift(preg(b, off, region), fx.Int64(par) * half) for b in bases]
        out[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
    out["par_half"] = fx.Int64(par) * half
    out["offs"] = {region: play[region][0] for region in TPX_REGIONS}
    return out


@traced
def _prof_mark(c, enabled, idx):
    """Record 100 MHz `s_memrealtime` timestamp on CTA 0 tid 0 when enabled."""
    if const_expr(enabled):
        if (c["bid"] == 0) & (c["tid"] == 0):
            t = clock()
            bo.buffer_store(
                fx.Int32(t), rsrc(c["prof"]), 2 * idx, cache_modifier=CM_DEV
            )
            bo.buffer_store(
                fx.Int32(t >> 32), rsrc(c["prof"]), 2 * idx + 1, cache_modifier=CM_DEV
            )


_BUILT: dict = {}


def build_layer(key: LayerBuild):
    if key in _BUILT:
        return _BUILT[key]
    s, tp, blocks, pcie_ar = key.tokens, key.tp, key.blocks, key.pcie_ar
    L.need(tp in L.SUPPORTED_TPS, f"tp {tp} not in {L.SUPPORTED_TPS}")
    L.need(blocks in SUPPORTED_BLOCKS, f"blocks {blocks} not in {SUPPORTED_BLOCKS}")
    L.need(1 <= s <= S_MAX, f"{s} rows: the launch takes 1 .. {S_MAX}")
    if pcie_ar:
        L.need(tp == 8 and not key.tpx, "pcie_ar requires TP8 without TPX")
    if s > L.TILE_M:
        L.need(
            pcie_ar and blocks == 128 and not key.tpx,
            f"{s} rows (> {L.TILE_M}) requires 128-CU TP8 PCIe AR without TPX",
        )
    core_k, local, si = L.core(tp), L.local(tp), L.si(tp)
    sp = L.s_pad(s)
    scr = scratch_layout(s, tp, blocks, pcie_ar=pcie_ar)

    @fx.struct
    class OLds:
        xl: fx.Array[
            fx.Int32, s * (core_k + gemv.LDS_PAD) // 2 if s <= L.TILE_M else 1, 16
        ]

    hg = F.head_groups(s, tp, blocks)
    ra0, ra1 = F.rearm_bounds(tp, hg, blocks)
    L.need(ra0 < ra1, "no CTA past the heads")
    tpx = key.tpx
    if tpx:
        L.need(s <= L.TPX_MAX_TOKENS, f"TPX takes <= {L.TPX_MAX_TOKENS} rows")
    nexp = L.EXPERTS if tpx else local  # route flag entries
    nslot = TX.slots_max(s) if tpx else local  # union slots
    ylocal = TX.slots_cta(s, tp) if tpx else local  # a CTA's down slots
    y_pick = (not tpx) and (s > L.TILE_M)

    @fx.struct
    class XqLds:
        xq: fx.Array[fx.Int32, E.xq_lds_words(s, y_pick), 16]

    @fx.struct
    class YLds:
        y: fx.Array[
            fx.Int32,
            E.y_pick_lds_words(s, blocks)
            if y_pick
            else E.y_lds_words(ylocal, sp, blocks),
            16,
        ]
        # In `y_pick` mode, union `ssq`, `rstd`, and 2nd `red` half with `XqLds`
        # so 16-token `XqLds` (132.25 KiB) + `Smem` fits cleanly in <= 156 KiB!
        ssq: fx.Array[fx.Float32, ylocal * sp if y_pick else 1, 16]
        rstd: fx.Array[fx.Float32, sp * L.TOPK if y_pick else 1, 16]
        red1: fx.Array[fx.Float32, WAVES * 64 * 4 if y_pick else 1, 16]

    @fx.union
    class StageLds:
        o: OLds
        xq: XqLds
        y: YLds

    def smem(red_halves):
        @fx.struct
        class Smem:
            red: fx.Array[fx.Float32, red_halves * WAVES * 64 * 4, 16]
            rs: fx.Array[fx.Float32, 16, 16]
            route: fx.Array[fx.Int32, sp * 2 * L.TOPK, 16]
            flag: fx.Array[fx.Int32, nexp, 16]
            expert: fx.Array[fx.Int32, nslot, 16]
            kof: fx.Array[fx.Int32, nslot * sp, 16]
            scan: fx.Array[fx.Int32, WAVES, 16]
            ssq: fx.Array[fx.Float32, 1 if y_pick else ylocal * sp, 16]
            rstd: fx.Array[fx.Float32, 1 if y_pick else sp * L.TOPK, 16]
            stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]
            dnc: fx.Array[fx.Int32, 4, 16]  # `E.down_slot`'s counts by `red` pair

        return Smem

    # down alternates two `red` pairs by slot (`E.down_slot`) where they fit
    dn_pairs = s <= L.TILE_M and (
        dsl_size_of(smem(4)) + dsl_size_of(StageLds) <= LDS_BYTES
    )
    Smem = smem(4 if dn_pairs else 2 if s <= L.TILE_M else 1)
    lds_need = dsl_size_of(Smem) + dsl_size_of(StageLds)
    L.need(lds_need <= LDS_BYTES, f"LDS {lds_need} B exceeds {LDS_BYTES} B")

    keyed = key_tuple(key, SOURCES)
    name = f"ergo_mono_layer_tp{tp}_s{s}" + (f"_b{blocks}" if blocks != BLOCKS else "")
    name += "_pcie" if pcie_ar else ""
    name += "_ar2bf16" if (pcie_ar and key.pcie_ar2_bf16) else ""
    name += "_prof" if key.profile_stages else ""
    name += "_tpx" if tpx else ""
    name += "_mxsu" if key.shared_up_mxfp8 else ""
    name += "_mxsd" if key.shared_down_mxfp8 else ""
    name += "_pko" if key.wo_packed else ""
    name += "_pkq" if key.wqkv_packed else ""

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def klayer(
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
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        enorm: Int64,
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
        lds = alloc.allocate(Smem).peek()
        st_lds = alloc.allocate(StageLds)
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
                "mx": {"w_su": key.shared_up_mxfp8, "w_sd": key.shared_down_mxfp8},
                "packed": {"w_o": key.wo_packed, "w_qkv": key.wqkv_packed},
                "tp": tp,
                "blocks": blocks,
                "pcie_ar": pcie_ar,
                "pcie_ar2_bf16": pcie_ar and key.pcie_ar2_bf16,
                "y_pick": y_pick,
                "core": core_k,
                "local": local,
                "slots": nslot,
                "inter_cm": CM_SYS if tpx else CM_DEV,
                "si": si,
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
                "red1": st_lds.y.peek().red1.ptr if y_pick else lds.red.ptr,
                "dn_pairs": dn_pairs,
                "dnc": lds.dnc.ptr,
                "rs": lds.rs.ptr,
                "xl": st_lds.o.peek().xl.ptr,
                "xq_lds": st_lds.xq.peek().xq.ptr,
                "y_lds": st_lds.y.peek().y.ptr,
                "ssq_lds": st_lds.y.peek().ssq.ptr if y_pick else lds.ssq.ptr,
                "rstd_lds": st_lds.y.peek().rstd.ptr if y_pick else lds.rstd.ptr,
                "stats": lds.stats.ptr,
                "rt": {
                    "route": lds.route.ptr,
                    "flag": lds.flag.ptr,
                    "expert": lds.expert.ptr,
                    "kof": lds.kof.ptr,
                    "scan": lds.scan.ptr,
                },
                "peer": {} if pcie_ar else _peers(peers, own, epoch, tp, blocks),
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
                    "w13": w13,
                    "w13s": w13s,
                    "w2": w2,
                    "w2s": w2s,
                    "enorm": enorm,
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
            for region in MAILBOXES + (PCIE_MAILBOXES if pcie_ar else ()):
                c[region] = sreg(scratch, scr[region][0], region)
            for buf in BUFFERS + (PCIE_BUFFERS if pcie_ar else ()):
                c[buf] = scratch + fx.Int64(scr[buf][0])
            if const_expr(pcie_ar):
                c["peers_tab"] = peers
                c["epoch"] = epoch
                c["pcie_ctr_idx"] = guard.GUARD_WORDS + blocks
                c["pcie_slot_bytes"] = AR_PCIE.slot_bytes(2 * S_MAX)
            c["cp"] = {
                n: (sreg(scratch, scr[n][0], n), scr[n][1] // CP.COPIES)
                for n in CP.FLAGS
            }
            if const_expr(tpx):
                pr = c["peer"]
                c |= {
                    "tssqe": pr["tssqe"],
                    "ssqe": pr["tssqe_own"],
                    "inter": pr["tinter_own"].value,
                    "inters": pr["tinters_own"].value,
                    "peers_tab": peers,
                    "par_half": pr["par_half"],
                    "tpx_offs": pr["offs"],
                }
            if tid < 4:
                fx.ptr_store(fx.Int32(0), c["dnc"] + tid)
            prof = key.profile_stages
            _prof_mark(c, prof, 0)
            if const_expr(blocks == BLOCKS):
                is_r = (bid >= R0) & (bid < R0 + R.R_TASKS)
                is_u = (bid >= U0) & (bid < U0 + SH.UP_CTAS)
                # ---- wo and its all-reduce push, then the router's and the shared
                # up's weights (in flight in the AR1 window, not ahead of the wo
                # operands every AR1 owner waits on), then the attention boundary
                if is_r:
                    issued = B.o_issue(c)
                    B.run_oproj(c, issued)
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                    rops = R.router_loads(c, bid - R0)
                    B.wait_x(c)
                    R.stage_router(c, bid - R0, rops)
                if is_u:
                    issued = B.o_issue(c)
                    B.run_oproj(c, issued)
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                    uops = SH.up_loads(c, bid - U0)
                    B.wait_x(c)
                    SH.stage_up(c, bid - U0, uops)
                if ~(is_r | is_u):
                    B.run_oproj(c, B.o_issue(c))
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                if bid < NRED:
                    if const_expr(pcie_ar):
                        AR_PCIE.run(c, "ar1_in", "ar1_out", "ar1_rdy", "ar1_done", s)
                        AR_PCIE.wait_done(c, "ar1_done", s)
                    B.stage_attn_boundary(c, bid)
            else:
                # 128-CU folding: CTAs 0..63 run attn_boundary (with CTAs 0..ar_ctas-1
                # running the 2-socket PCIe AR1 when pcie_ar=True); CTAs 64..127
                # prefetch router weights during AR1, run router, then self-
                # contained shared_up (zero SPART) while 0..63 start ug.
                is_r = bid >= R0
                if is_r:
                    issued = B.o_issue(c)
                    B.run_oproj(c, issued)
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                    rops = R.router_loads(c, bid - R0)
                    B.wait_x(c)
                    R.stage_router(c, bid - R0, rops)
                    SH.stage_up_folded(c, bid - R0)
                if ~is_r:
                    B.run_oproj(c, B.o_issue(c))
                    _prof_mark(c, prof, 1)
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                        AR_PCIE.run(c, "ar1_in", "ar1_out", "ar1_rdy", "ar1_done", s)
                        AR_PCIE.wait_done(c, "ar1_done", s)
                    _prof_mark(c, prof, 2)
                    B.stage_attn_boundary(c, bid)
                    _prof_mark(c, prof, 3)
            # ---- the route and routed experts start immediately without
            # waiting for shared_up (CTAs 0..127 overlap ug with shared_up);
            # shared_down runs after run_down / stage_enorm so wait_hs is free,
            # rstd hand-off is hidden, and AR2 overlaps combine.
            B.wait_x(c)
            R.local_route(c)
            nu = R.load_union(c, tpx)
            _prof_mark(c, prof, 4)
            X = TX if tpx else E
            w0 = X.run_ug(c, nu)
            _prof_mark(c, prof, 5)
            # the shared down's weights (EP: in flight under the last
            # slot; TPX: after the SSQE pushes)
            dops = X.run_down(
                c,
                nu,
                w0,
                lambda: [SH.down_loads(c, bid + blocks * j) for j in range(2)],
            )
            _prof_mark(c, prof, 6)
            # TPX: the enorm on the CTAs that finish down first, after
            # their shared down
            if const_expr(not tpx):
                X.stage_enorm(c)
            _prof_mark(c, prof, 7)
            SH.wait_hs(c)
            SH.run_down_groups(c, dops)
            _prof_mark(c, prof, 8)
            if const_expr(tpx):
                X.stage_enorm(c)
            X.stage_combine(c)
            _prof_mark(c, prof, 9)
            if const_expr(pcie_ar):
                AR_PCIE.signal_ready(c, "ar23_rdy")
            if bid < NRED:
                if const_expr(pcie_ar):
                    AR_PCIE.run(
                        c, "ar23_in", "ar23_out", "ar23_rdy", "ar23_done", 2 * s
                    )
                    AR_PCIE.wait_done(c, "ar23_done", 2 * s)
                _prof_mark(c, prof, 10)
                B.stage_ffn_boundary(c, bid)
                # OUTF: for the next layer's front and the INTER re-arm
                CP.publish(c, "outf", bid)
                _prof_mark(c, prof, 11)
            # ---- the next layer's attention front (`front` != 0)
            if front != 0:
                nctas = F.gemv_ctas(blocks)
                ntasks = F.tasks(tp)
                if (bid >= F.F0) & (bid < F.F0 + nctas):
                    t0 = bid - F.F0
                    fops = F.loads(c, t0)
                    F.wait_out(c)
                    full = ntasks // nctas
                    rem = ntasks % nctas
                    if const_expr(s > L.TILE_M):
                        # Avoid double-buffering two 64-VGPR wqkv tasks at S > 16
                        F.stage_gemv(c, t0, fops)
                        for m in range_constexpr(1, full):
                            tk = t0 + m * nctas
                            F.stage_gemv(c, tk, F.loads(c, tk))
                        if const_expr(rem > 0):
                            last_tk = t0 + full * nctas
                            if t0 < rem:
                                F.stage_gemv(c, last_tk, F.loads(c, last_tk))
                    else:
                        for m in range_constexpr(full - 1):
                            fops_nxt = F.loads(c, t0 + (m + 1) * nctas)
                            F.stage_gemv(c, t0 + m * nctas, fops)
                            fops = fops_nxt
                        if const_expr(rem > 0):
                            last_tk = t0 + full * nctas
                            if t0 < rem:
                                fops_last = F.loads(c, last_tk)
                                F.stage_gemv(c, t0 + (full - 1) * nctas, fops)
                                F.stage_gemv(c, last_tk, fops_last)
                            else:
                                F.stage_gemv(c, t0 + (full - 1) * nctas, fops)
                        else:
                            F.stage_gemv(c, t0 + (full - 1) * nctas, fops)
                h0 = F.head_start(blocks)
                if (bid >= h0) & (bid < h0 + F.heads(tp) * hg):
                    h = bid - h0
                    F.stage_head(c, h % F.heads(tp), h // F.heads(tp), hg)
            # the CTAs past the heads re-arm INTER (`E.inter_ready`)
            if (bid >= ra0) & (bid < ra1):
                E.stage_inter_rearm(c, bid - ra0, ra1 - ra0)
            _prof_mark(c, prof, 12)

    @flyc.jit
    def launch(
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
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        enorm: Int64,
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
        klayer(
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
            w13,
            w13s,
            w2,
            w2s,
            enorm,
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

    _BUILT[key] = launch
    return launch


def run_layer(
    key: LayerBuild, tensors: dict, *, scratch, peers, rank, epoch, layer,
    front=False, rope=False, kv=0,
):  # fmt: skip
    """One launch: `tensors` maps every tensor name of `ABI` to its tensor
    (vLLM's weights in place). `front`: also the next layer's q, k, v (its
    `w_qkv` ... `v_out`; without it they are any tensors), `rope` on a
    sliding-window next layer; `kv` 1 (bf16) / 2 (fp8): also k, v into the
    next layer's `kv_cache` at `slot_mapping` (0: the attention does it)."""
    vals = {n: t.data_ptr() for n, t in tensors.items()}
    vals |= {
        "scratch": scratch.data_ptr(),
        "peers": peers.data_ptr(),
        "rank": rank,
        "epoch": epoch.data_ptr(),
        "layer": layer,
        "front": int(front),
        "rope": int(rope),
        "kv": int(kv),
    }
    missing = set(ABI) - set(vals)
    L.need(not missing, f"missing launch arguments {sorted(missing)}")
    run_compiled(build_layer(key), *[vals[n] for n in ABI], torch.cuda.current_stream())
