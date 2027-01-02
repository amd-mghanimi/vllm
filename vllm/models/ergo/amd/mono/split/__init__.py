# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-Mono: an Ergo MoE decoder layer as three launches on one stream, for steps
of more than `layout.SINGLE_MAX_TOKENS` rows on 128-CU TP8 PCIe (8x MI350P).

  - `HA` (8 waves, 128 CTAs): wo, AR1, the attention boundary, the router, this
    rank's expert schedule, the shared expert.
  - `HM` (4 waves with 512 registers each, 128 CTAs): AR2's reduce-scatter beside
    the routed experts (x and INTER copied to LDS by DMA; down starts on each
    block as its gate finishes), the per-expert norm, the route-weighted sum.
  - `HB` (8 waves, 128 CTAs): AR3 with the shared output folded in before its
    all-gather, the FFN boundary, the next layer's attention front.
"""

from __future__ import annotations

import torch

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.common.precompile import compile_only, run_compiled
from vllm.models.ergo.amd.mono.split.ha import HA_ABI, build_ha
from vllm.models.ergo.amd.mono.split.hb import HB_ABI, build_hb
from vllm.models.ergo.amd.mono.split.hm import HM_ABI, build_hm


def build_split_layer(key):
    """Build and cache `(ha_launch, hm_launch, hb_launch)` for `LayerBuild` `key`."""
    L.need(
        key.pcie_ar and key.tp == 8 and key.blocks == 128 and not key.tpx,
        "Split-Mono requires 128-CU TP8 PCIe AR without TPX",
    )
    L.need(
        1 <= key.tokens <= L.MAX_TOKENS,
        f"Split-Mono tokens {key.tokens} out of range 1..{L.MAX_TOKENS}",
    )
    return build_ha(key), build_hm(key), build_hb(key)


def compile_split_layer(key) -> None:
    """Precompile all 3 Split-Mono kernels (`HA`, `HM`, `HB`) without launching."""
    ha, hm, hb = build_split_layer(key)
    compile_only(ha)
    compile_only(hm)
    compile_only(hb)


def _arg_vals(
    tensors: dict, scratch, shared, peers, rank, epoch, layer, front, rope, kv
) -> dict:
    vals = {n: t.data_ptr() for n, t in tensors.items()}
    vals |= {
        "scratch": scratch.data_ptr(),
        "shared": shared.data_ptr(),
        "peers": peers.data_ptr(),
        "rank": rank,
        "epoch": epoch.data_ptr(),
        "layer": layer,
        "front": int(front),
        "rope": int(rope),
        "kv": int(kv),
    }
    return vals


def run_split_layer(
    key,
    tensors: dict,
    *,
    scratch,
    shared,
    peers,
    rank,
    epoch,
    layer,
    front=False,
    rope=False,
    kv=0,
) -> None:
    """Launch `HA -> HM -> HB` sequentially on the current CUDA stream."""
    vals = _arg_vals(
        tensors, scratch, shared, peers, rank, epoch, layer, front, rope, kv
    )
    need_all = set(HA_ABI) | set(HM_ABI) | set(HB_ABI)
    missing = need_all - set(vals)
    L.need(not missing, f"missing split launch arguments {sorted(missing)}")
    ha, hm, hb = build_split_layer(key)
    stream = torch.cuda.current_stream()
    run_compiled(ha, *[vals[n] for n in HA_ABI], stream)
    run_compiled(hm, *[vals[n] for n in HM_ABI], stream)
    run_compiled(hb, *[vals[n] for n in HB_ABI], stream)
