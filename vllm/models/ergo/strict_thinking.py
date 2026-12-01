# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility alias of `vllm.models.ergo.common.strict_thinking`; importing
it does not import any model."""

from vllm.models.ergo.common.strict_thinking import *  # noqa: F401,F403
from vllm.models.ergo.common.strict_thinking import (  # noqa: F401
    ErgoStrictThinkingLogitsProcessor,
    mask_strict_thinking,
    scan_block_end,
)
