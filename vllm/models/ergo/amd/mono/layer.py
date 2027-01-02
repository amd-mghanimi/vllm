# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ergo_layer`: an Ergo MoE decoder layer from its attention core to the next
projection's input, one persistent launch a layer and rank (`BLOCKS` x
`THREADS`, every CTA resident), S <= `SINGLE_MAX_TOKENS` rows:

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
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Int32, Int64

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
    # Split-Mono (`HA + HM + HB`, 4-wave 512-reg AGPR HM, supports S up to 224)
    split_mono: bool = False


def use_fused_ar2(key: LayerBuild) -> bool:
    """Whether AR2 stops after its reduce-scatter and AR3 folds the shared output
    in before its all-gather.

    Restricted strictly to 128-CU TP8 PCIe AR at `tokens > TILE_M` with
    `tokens % 4 == 0`, leaving 256-CU xGMI and `tokens <= 16` untouched.
    """
    return bool(
        key.pcie_ar
        and key.tp == 8
        and key.blocks == 128
        and not key.tpx
        and key.tokens > L.TILE_M
        and (key.tokens % 4 == 0)
    )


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
    s: int,
    tp: int = L.TP,
    blocks: int = BLOCKS,
    pcie_ar: bool = False,
    split_mono: bool = False,
) -> dict:
    """The mailbox regions (tagged pairs), then the plain buffers, 16 B
    aligned: RES1 (fp32 [S, H]), XBUF (bf16 [S, H]), XQ (e4m3 [S, H]), XQS
    (e8m0 [S, H / 32]), HS (bf16 [S, SI]), INTER (e4m3 [S TOPK, I]) and
    INTERS (an e8m0 a word, [S TOPK, I / 32])."""
    picks = s * L.TOPK
    up_groups = SH.up_groups(tp)
    qr = F.qkv_rows(tp)
    mb_items = [
        ("stat1", NRED * s * B.STAT_SLOTS),
        ("stat2", NRED * s * B.STAT_SLOTS),
        ("rpart", R.R_TASKS * s * L.ROWS),
        ("rlog", s * L.EXPERTS),
        ("spart", up_groups * s * L.ROWS if blocks == BLOCKS else 0),
        ("ssqe", picks * blocks),
        ("rstd", picks),
        ("fpart", s * qr * F.PARTS),
    ]
    if pcie_ar:
        mb_items += [
            ("ar1_rdy", blocks),
            ("ar1_done", AR_PCIE.MAX_AR_CTAS),
            ("ar2_rdy", blocks if split_mono else NRED),
            ("ar2_done", AR_PCIE.MAX_AR_CTAS),
            ("ar23_rdy", blocks),
            ("ar23_done", AR_PCIE.MAX_AR_CTAS),
            ("ug_done", blocks),
        ]
    if split_mono:
        rdy_slots = max(16, -(-s // WAVES))
        mb_items += [(name, rdy_slots) for name in SPLIT_MAILBOXES]
    lay = pair_layout(mb_items)
    for name, nbytes in _buffer_items(s, tp, pcie_ar, split_mono):
        if not (split_mono and name in SPLIT_SHARED):
            lay |= pair_layout([(name, nbytes // 8)], 16, scratch_bytes(lay))
    # the ready flags, `common.copies` copies each
    b_flags = blocks if (pcie_ar and blocks == 128 and s > L.TILE_M) else NRED
    hs_flags = blocks if split_mono else up_groups
    for name, pairs in (("xqf", b_flags), ("hsf", hs_flags), ("outf", b_flags)):
        nbytes = CP.COPIES * CP.stride(pairs * 8)
        lay |= pair_layout([(name, nbytes // 8)], 256, scratch_bytes(lay))
    return lay


def _buffer_items(s: int, tp: int, pcie_ar: bool, split_mono: bool) -> list:
    """(name, bytes) of a width's plain buffers."""
    picks = s * L.TOPK
    buf_items = [
        ("res1", s * H * 4),
        ("xbuf", s * H * 2),
        ("xq", s * H),
        ("xqs", s * H // 32),
        ("hs", s * L.si(tp) * 2),
        ("inter", picks * L.INTER),
        ("inters", picks * E.INTERS_WORDS * 4),
    ]
    if pcie_ar:
        buf_items += [
            ("ar1_in", s * H * 2),
            ("ar1_out", s * H * 2),
            ("ar23_in", 2 * s * H * 2),
            ("ar23_out", 2 * s * H * 2),
            ("ug_ctr", 32 * 4),
            ("ar_xcd_ctr", AR_PCIE.XCD_CTR_WORDS * 4),
            ("ar2_ssq_w", S_MAX * 4 * 4),
        ]
    if split_mono:
        so = R.sched_offsets(s, L.local(tp), 64)
        buf_items += [
            ("route_g", s * 2 * L.TOPK * 4),
            ("bstat_g", s * 4 * 4),
            ("sched_g", so["total_words"] * 4),
            ("ready_g", so["max_ut"] * 64 * 4),
            ("y_scr", s * L.TOPK * (H // 2) * 4),
            ("ar_claim", AR_PCIE.CLAIM_WORDS * 4),
        ]
    return buf_items


def shared_layout(s: int, tp: int = L.TP) -> dict:
    """The buffers of Split-Mono that all its widths share (`SPLIT_SHARED`)."""
    items = dict(_buffer_items(s, tp, pcie_ar=True, split_mono=True))
    return pair_layout([(name, items[name] // 8) for name in SPLIT_SHARED], 16)


MAILBOXES = (
    "stat1", "stat2", "rpart", "rlog", "spart", "ssqe", "rstd", "fpart",
)  # fmt: skip
PCIE_MAILBOXES = (
    "ar1_rdy",
    "ar1_done",
    "ar2_rdy",
    "ar2_done",
    "ar23_rdy",
    "ar23_done",
    "ug_done",
)
BUFFERS = (
    "res1", "xbuf", "xq", "xqs", "hs", "inter", "inters",
)  # fmt: skip
PCIE_BUFFERS = (
    "ar1_in",
    "ar1_out",
    "ar23_in",
    "ar23_out",
    "ug_ctr",
    "ar_xcd_ctr",
    "ar2_ssq_w",
)
SPLIT_MAILBOXES = ("route_rdy", "bstat1_rdy", "bstat2_rdy")
SPLIT_BUFFERS = ("route_g", "bstat_g", "sched_g", "ready_g", "y_scr", "ar_claim")
# Split-Mono's large buffers. A launch writes them before it reads them, behind
# tags and counters of its own width, and one width runs at a time.
SPLIT_SHARED = BUFFERS + ("ar1_in", "ar1_out", "ar23_in", "ar23_out", "y_scr")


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
    scratch,
    s: int,
    tp: int = L.TP,
    blocks: int = BLOCKS,
    pcie_ar: bool = False,
) -> None:
    """A width's scratch INTER / INTERS := the sentinel (`E.inter_ready`), once
    at allocation; every launch re-arms them at its end. Split-Mono has no
    sentinel: a counter tells when a block of INTER is ready."""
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


_BUILT: dict = {}


def build_layer(key: LayerBuild):
    if key.split_mono:
        from vllm.models.ergo.amd.mono.split import build_split_layer

        return build_split_layer(key)
    if key in _BUILT:
        return _BUILT[key]
    s, tp, blocks, pcie_ar = key.tokens, key.tp, key.blocks, key.pcie_ar
    L.need(tp in L.SUPPORTED_TPS, f"tp {tp} not in {L.SUPPORTED_TPS}")
    L.need(blocks in SUPPORTED_BLOCKS, f"blocks {blocks} not in {SUPPORTED_BLOCKS}")
    L.need(
        1 <= s <= L.SINGLE_MAX_TOKENS,
        f"{s} rows: single-kernel launch takes 1 .. {L.SINGLE_MAX_TOKENS} "
        "(wider steps: split_mono)",
    )
    if pcie_ar:
        L.need(tp == 8 and not key.tpx, "pcie_ar requires TP8 without TPX")
    core_k, local, si = L.core(tp), L.local(tp), L.si(tp)
    sp = L.s_pad(s)
    scr = scratch_layout(s, tp, blocks, pcie_ar=pcie_ar)

    tpx = key.tpx
    if tpx:
        L.need(s <= L.TPX_MAX_TOKENS, f"TPX takes <= {L.TPX_MAX_TOKENS} rows")
    ug_synced = pcie_ar and (blocks == 128) and (not tpx)
    early_ar2 = ug_synced and (s >= 7)

    @fx.struct
    class OLds:
        xl: fx.Array[fx.Int32, s * (core_k + gemv.LDS_PAD) // 2, 16]

    @fx.struct
    class BLds:
        stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]

    hg = F.head_groups(s, tp, blocks, no_rearm=ug_synced)
    ra0, ra1 = F.rearm_bounds(tp, hg, blocks, no_rearm=ug_synced)
    if not ug_synced:
        L.need(ra0 < ra1, "no CTA past the heads")
    nexp = L.EXPERTS if tpx else local  # route flag entries
    nslot = TX.slots_max(s) if tpx else local  # union slots
    ylocal = TX.slots_cta(s, tp) if tpx else local  # a CTA's down slots

    @fx.struct
    class XqLds:
        xq: fx.Array[fx.Int32, E.xq_lds_words(s), 16]

    @fx.struct
    class YLds:
        y: fx.Array[fx.Int32, E.y_lds_words(ylocal, sp, blocks), 16]

    # 128 CUs hold twice the rows a CTA: the row sums share the stages' LDS and
    # the pick table is int8. 256 CUs keep their own layout.
    own_lds = blocks == BLOCKS
    KofT = fx.Int32 if own_lds else fx.Int8

    @fx.union
    class StageLds:
        o: OLds
        if not own_lds:
            b: BLds
        xq: XqLds
        y: YLds

    def smem(red_halves):
        @fx.struct
        class Smem:
            red: fx.Array[fx.Float32, red_halves * WAVES * 64 * 4, 16]
            rs: fx.Array[fx.Int32, 16, 16]
            route: fx.Array[fx.Int32, sp * 2 * L.TOPK, 16]
            flag: fx.Array[fx.Int32, nexp, 16]
            expert: fx.Array[fx.Int32, nslot, 16]
            kof: fx.Array[KofT, nslot * sp, 16]
            scan: fx.Array[fx.Int32, WAVES, 16]
            ssq: fx.Array[fx.Float32, ylocal * sp, 16]
            rstd: fx.Array[fx.Float32, sp * L.TOPK, 16]
            if own_lds:
                stats: fx.Array[fx.Float32, sp * B.STAT_SLOTS, 16]
            dnc: fx.Array[fx.Int32, 4, 16]  # `E.down_slot`'s counts by `red` pair

        return Smem

    # down alternates two `red` pairs by slot (`E.down_slot`) where they fit
    dn_pairs = dsl_size_of(smem(4)) + dsl_size_of(StageLds) <= LDS_BYTES
    Smem = smem(4 if dn_pairs else 2)
    lds_need = dsl_size_of(Smem) + dsl_size_of(StageLds)
    L.need(lds_need <= LDS_BYTES, f"LDS {lds_need} B exceeds {LDS_BYTES} B")

    keyed = key_tuple(key, SOURCES)
    name = f"ergo_mono_layer_tp{tp}_s{s}" + (f"_b{blocks}" if blocks != BLOCKS else "")
    name += "_pcie" if pcie_ar else ""
    name += "_ar2bf16" if (pcie_ar and key.pcie_ar2_bf16) else ""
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
                "ug_synced": ug_synced,
                "early_ar2": early_ar2,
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
                "dn_pairs": dn_pairs,
                "dnc": lds.dnc.ptr,
                "rs": lds.rs.ptr,
                "xl": st_lds.o.peek().xl.ptr,
                "xq_lds": st_lds.xq.peek().xq.ptr,
                "y_lds": st_lds.y.peek().y.ptr,
                "ssq_lds": lds.ssq.ptr,
                "rstd_lds": lds.rstd.ptr,
                "stats": lds.stats.ptr if own_lds else st_lds.b.peek().stats.ptr,
                "rt": {
                    "route": lds.route.ptr,
                    "flag": lds.flag.ptr,
                    "expert": lds.expert.ptr,
                    "kof": lds.kof.ptr,
                    "kof8": not own_lds,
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
                seq0 = AR_PCIE.read_seq(c)
                if const_expr(s > AR_PCIE.HCA_MAX_ROWS):
                    c["ar1_read"] = AR_PCIE.ag_addr(c, seq0, s)
                    c["ar1_read_cm"] = CM_SYS
                if const_expr(early_ar2):
                    c["ar2_read"] = AR_PCIE.ag_addr(c, seq0 + 1, s)
                    c["ar2_read_cm"] = CM_SYS
                    c["ar3_read"] = AR_PCIE.ag_addr(c, seq0 + 2, s)
                    c["ar3_read_cm"] = CM_SYS
                elif const_expr(2 * s > AR_PCIE.HCA_MAX_ROWS):
                    ar23_ag = AR_PCIE.ag_addr(c, seq0 + 1, 2 * s)
                    c["ar2_read"] = ar23_ag
                    c["ar2_read_cm"] = CM_SYS
                    c["ar3_read"] = ar23_ag + fx.Int64(s * H * 2)
                    c["ar3_read_cm"] = CM_SYS
            else:
                seq0 = fx.Int32(0)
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
                        AR_PCIE.run(
                            c, "ar1_in", "ar1_out", "ar1_rdy", "ar1_done", s, seq0
                        )
                        AR_PCIE.wait_done(c, "ar1_done", s)
                    B.stage_attn_boundary(c, bid)
            else:
                # 128-CU folding: every CTA runs oproj, CTAs 0..63 AR1 and the
                # attention boundary, then CTAs 64..127 the router. CTAs 64..127
                # run the shared expert while CTAs 0..63 start the routed experts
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
                    if const_expr(early_ar2):
                        d0 = [SH.down_loads(c, (bid - R0) + 64 * j) for j in range(2)]
                        SH.wait_hs(c)
                        SH.run_down_folded64(c, bid - R0, d0)
                        AR_PCIE.signal_ready_idx(c, "ar2_rdy", bid - R0)
                        AR_PCIE.run_addr(
                            c,
                            c["ar23_in"],
                            c["ar23_out"],
                            "ar2_rdy",
                            None,
                            s,
                            seq0 + 1,
                            wbid=bid - R0,
                            n_producers=NRED,
                        )
                if ~is_r:
                    B.run_oproj(c, B.o_issue(c))
                    if const_expr(pcie_ar):
                        AR_PCIE.signal_ready(c, "ar1_rdy")
                        AR_PCIE.run_addr(
                            c,
                            c["ar1_in"],
                            c["ar1_out"],
                            "ar1_rdy",
                            "ar1_done",
                            s,
                            seq0,
                        )
                        AR_PCIE.wait_done(c, "ar1_done", s)
                    B.stage_attn_boundary(c, bid)
            # ---- route & routed experts
            B.wait_x(c)
            R.local_route(c)
            nu = R.load_union(c, tpx)
            X = TX if tpx else E
            w0 = X.run_ug(c, nu)
            # the shared down's weights (skipped when early_ar2 already ran it)
            fin_cb = (
                (lambda: [])
                if early_ar2
                else (lambda: [SH.down_loads(c, bid + blocks * j) for j in range(2)])
            )
            dops = X.run_down(c, nu, w0, fin_cb)
            if const_expr(not tpx):
                X.stage_enorm(c)
            if const_expr(not early_ar2):
                SH.wait_hs(c)
                SH.run_down_groups(c, dops)
            if const_expr(tpx):
                X.stage_enorm(c)
            X.stage_combine(c)
            if const_expr(pcie_ar):
                AR_PCIE.signal_ready(c, "ar23_rdy")
            if bid < NRED:
                if const_expr(pcie_ar):
                    if const_expr(early_ar2):
                        AR_PCIE.run_addr(
                            c,
                            c["ar23_in"] + fx.Int64(s * H * 2),
                            c["ar23_out"] + fx.Int64(s * H * 2),
                            "ar23_rdy",
                            "ar23_done",
                            s,
                            seq0 + 2,
                        )
                        AR_PCIE.wait_done(c, "ar23_done", s)
                    else:
                        AR_PCIE.run(
                            c,
                            "ar23_in",
                            "ar23_out",
                            "ar23_rdy",
                            "ar23_done",
                            2 * s,
                            seq0 + 1,
                        )
                        AR_PCIE.wait_done(c, "ar23_done", 2 * s)
                    if const_expr(ug_synced):  # noqa: SIM102
                        if (bid == 0) & (tid < 16):
                            bo.buffer_store(
                                fx.Int32(0),
                                rsrc(c["ug_ctr"]),
                                tid,
                                cache_modifier=CM_DEV,
                            )
                    AR_PCIE.bump_seq(c, seq0, 3 if early_ar2 else 2)
                B.stage_ffn_boundary(c, bid)
                # OUTF: for the next layer's front and the INTER re-arm
                CP.publish(c, "outf", bid)
            # ---- the next layer's attention front (`front` != 0)
            if front != 0:
                f_start = F.gemv_start(blocks, no_rearm=ug_synced)
                nctas = F.gemv_ctas(blocks, no_rearm=ug_synced)
                ntasks = F.tasks(tp)
                if (bid >= f_start) & (bid < f_start + nctas):
                    t0 = bid - f_start
                    fops = F.loads(c, t0)
                    F.wait_out(c)
                    full = ntasks // nctas
                    rem = ntasks % nctas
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
            if const_expr(ra0 < ra1 and ra1 == blocks):
                if bid >= ra0:
                    E.stage_inter_rearm(c, bid - ra0, ra1 - ra0)
            elif const_expr(ra0 < ra1):  # noqa: SIM102
                if (bid >= ra0) & (bid < ra1):
                    E.stage_inter_rearm(c, bid - ra0, ra1 - ra0)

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
    front=False, rope=False, kv=0, shared=None,
):  # fmt: skip
    """One launch (or 3 CUDA-graphed launches `HA -> HM -> HB` when `key.split_mono`):
    `tensors` maps every tensor name of `ABI` to its tensor
    (vLLM's weights in place). `front`: also the next layer's q, k, v (its
    `w_qkv` ... `v_out`; without it they are any tensors), `rope` on a
    sliding-window next layer; `kv` 1 (bf16) / 2 (fp8): also k, v into the
    next layer's `kv_cache` at `slot_mapping` (0: the attention does it).
    `shared`: Split-Mono's `shared_layout` buffer."""
    if key.split_mono:
        from vllm.models.ergo.amd.mono.split import run_split_layer

        run_split_layer(
            key,
            tensors,
            scratch=scratch,
            shared=shared,
            peers=peers,
            rank=rank,
            epoch=epoch,
            layer=layer,
            front=front,
            rope=rope,
            kv=kv,
        )
        return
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
