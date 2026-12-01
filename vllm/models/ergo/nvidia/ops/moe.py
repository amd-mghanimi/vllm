# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility alias: the Triton kernels live in `vllm.models.ergo.common.ops`."""

from vllm.models.ergo.common.ops.moe import *  # noqa: F401,F403
from vllm.models.ergo.common.ops.moe import expert_rmsnorm_weighted_sum  # noqa: F401
