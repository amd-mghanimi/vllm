# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split-Mono (`HA + HM + HB`) for high-batch 8x MI350P Ergo decode (`S = 112..224`).

Splits the monolithic persistent layer into 3 CUDA-graphed launches on the same stream:
  - `HA` (8-wave, 128 CTAs): `oproj -> 32-CTA {0,2} _stage_sync AR1 ->
    attnB_split -> router_split128 -> local_route_parallel ->
    ExpertSchedule (unlimited S) -> shared_up_split128 -> shared_down_split128`.
  - `HM` (4-wave / 256-thread, 128 CTAs, `rocdl.waves_per_eu=1` -> full 512 regs/wave
    Arch+AGPR, 0 spills): overlapped early-RS-only `AR2` (`rs_only_ssq=True`,
    skipping `AG4(shared)`) + 2-stage K=256 XOR-swizzled async-DMA
    (`raw_ptr_buffer_load_lds`) `ug_4w` (`M=16/32/64 x N=256`, 0-LDS in-register
    ReLU2->MXFP8) + per-block `READY[ut]` GEMM1->GEMM2 overlap + 2-stage K=256
    async-DMA `down_4w` (1.0x `w2`, private L2 `y_scr` `CM_DEV`) + `enorm_4w` +
    `combine_4w`.
  - `HB` (8-wave, 128 CTAs): 32-CTA `{0,2}` `_stage_sync` `AR3` with pre-AG4
    shared-norm fusion (`fuse_shared=True`, 0 `ar23_rdy` wait) -> 4-stat
    `ffnB_split` -> `front`.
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


def _arg_vals(tensors: dict, scratch, peers, rank, epoch, layer, front, rope, kv) -> dict:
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
    return vals


def run_split_layer(
    key,
    tensors: dict,
    *,
    scratch,
    peers,
    rank,
    epoch,
    layer,
    front=False,
    rope=False,
    kv=0,
) -> None:
    """Launch `HA -> HM -> HB` sequentially on the current CUDA stream."""
    vals = _arg_vals(tensors, scratch, peers, rank, epoch, layer, front, rope, kv)
    need_all = set(HA_ABI) | set(HM_ABI) | set(HB_ABI)
    missing = need_all - set(vals)
    L.need(not missing, f"missing split launch arguments {sorted(missing)}")
    ha, hm, hb = build_split_layer(key)
    stream = torch.cuda.current_stream()
    run_compiled(ha, *[vals[n] for n in HA_ABI], stream)
    run_compiled(hm, *[vals[n] for n in HM_ABI], stream)
    run_compiled(hb, *[vals[n] for n in HB_ABI], stream)


def run_split_layer_timed(
    key,
    tensors: dict,
    *,
    scratch,
    peers,
    rank,
    epoch,
    layer,
    front=False,
    rope=False,
    kv=0,
) -> tuple[torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]:
    """Launch `HA -> HM -> HB` recording CUDA events around each kernel."""
    vals = _arg_vals(tensors, scratch, peers, rank, epoch, layer, front, rope, kv)
    ha, hm, hb = build_split_layer(key)
    stream = torch.cuda.current_stream()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e2 = torch.cuda.Event(enable_timing=True)
    e3 = torch.cuda.Event(enable_timing=True)
    e0.record(stream)
    run_compiled(ha, *[vals[n] for n in HA_ABI], stream)
    e1.record(stream)
    run_compiled(hm, *[vals[n] for n in HM_ABI], stream)
    e2.record(stream)
    run_compiled(hb, *[vals[n] for n in HB_ABI], stream)
    e3.record(stream)
    return e0, e1, e2, e3
