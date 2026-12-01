# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small helpers shared by the Ergo platform implementations."""

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config


def relu2(x: torch.Tensor) -> torch.Tensor:
    """`relu(x)²` computed in fp32 and returned in `x`'s dtype."""
    return F.relu(x.float()).square().to(x.dtype)


def rms_norm_rows(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`x / sqrt(mean(x²) + eps) * weight` over the last dim, in fp32, returned
    in `x`'s dtype."""
    a = x.float()
    return (a / torch.sqrt(a.square().mean(-1, keepdim=True) + eps) * weight).to(
        x.dtype
    )


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config
