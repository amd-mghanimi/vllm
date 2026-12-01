# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton launch parameters of the Ergo ops, per platform.

The kernels are shared (`common/ops`); only their launch geometry differs.
ROCm wavefronts are 64 lanes wide, so `num_warps` counts 64-thread waves there.
`VLLM_ERGO_TUNE_<OP>` ("warps[,block_t]") overrides a row for tuning runs.
"""

import os
from dataclasses import dataclass

from vllm.platforms import current_platform


@dataclass(frozen=True)
class OpLaunch:
    num_warps: int
    block_t: int = 16


# op -> (nvidia/default, rocm)
_TABLE: dict[str, tuple[OpLaunch, OpLaunch]] = {
    # Sublayer boundary: one row per program, hidden fp32 in registers.
    "residual_norm": (OpLaunch(16), OpLaunch(16)),
    # Per-expert RMSNorm + weighted top-k sum: one token per program.
    "expert_rmsnorm_weighted_sum": (OpLaunch(8), OpLaunch(8)),
    # Per-head QK RMSNorm + interleaved RoPE: `block_t` tokens per program.
    "qk_norm_rope": (OpLaunch(4, 16), OpLaunch(4, 16)),
}


def launch_params(op: str) -> OpLaunch:
    default, rocm = _TABLE[op]
    params = rocm if current_platform.is_rocm() else default
    override = os.environ.get(f"VLLM_ERGO_TUNE_{op.upper()}")
    if override:
        parts = [int(p) for p in override.split(",")]
        params = OpLaunch(parts[0], parts[1] if len(parts) > 1 else params.block_t)
    return params
