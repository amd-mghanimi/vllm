# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo.

- `common/`: platform-independent config, norms, Triton ops, checkpoint loading
  and strict thinking.
- `nvidia/`: CUDA implementation (Marlin / DeepGEMM experts).
- `amd/`: ROCm implementation.

`ErgoForCausalLM` resolves to the implementation of the current platform.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .nvidia.model import ErgoForCausalLM

__all__ = ["ErgoForCausalLM"]


def __getattr__(name: str):
    if name in __all__:
        from vllm.platforms import current_platform

        if current_platform.is_rocm():
            from .amd import model
        else:
            from .nvidia import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
