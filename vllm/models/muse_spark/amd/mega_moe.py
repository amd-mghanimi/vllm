# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER MegaMoE (fused dispatch, MXFP4 GEMMs, post-route norm, combine) for
Muse Spark's token-sharded prefill under TP + EP (`--moe-backend aiter_mega_moe`).

Each rank feeds its own rows of the token-sharded residual stream and gets
back its own rows of `sum_k w_k * rms_norm(gain * y_k)`, so the MoE needs no
all-gather of the pooled rows or router logits and no reduce-scatter after.
Batches below `VLLM_ROCM_MUSE_MEGA_MOE_MIN_TOKENS` run the AITER MXFP4 experts.

Memory: MegaMoEV2 reads the AITER experts' down projection in place, and
copies the gate/up experts into its own layout (about 47.8 GiB per GPU for
Muse Spark Open at EP8) unless AITER's MegaMoE is built to read them in place
(`AITER_MEGA_W1_GATE_UP=separated`), which leaves only a copy of their scales
(about 1.9 GiB). The MORI symmetric heap (`MORI_SHMEM_HEAP_SIZE`) is reserved
whole when the first MegaMoE batch runs.
"""

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.models.muse_spark.common.moe import MuseSparkMoEConfig
from vllm.utils.math_utils import next_power_of_2

logger = init_logger(__name__)

MEGA_MOE_BACKEND = "aiter_mega_moe"
# Read only under `--moe-backend aiter_mega_moe`.
_MEGA_MOE_ENV = (
    "VLLM_ROCM_MUSE_MEGA_MOE_MIN_TOKENS",
    "VLLM_ROCM_MUSE_MEGA_MOE_P2P_QUANT",
    "AITER_MEGA_W1_GATE_UP",
)


def mega_moe_requested(vllm_config: VllmConfig) -> bool:
    return vllm_config.kernel_config.moe_backend == MEGA_MOE_BACKEND


def validate_mega_moe_config(vllm_config: VllmConfig, token_sharded: bool) -> None:
    """Reject `--moe-backend aiter_mega_moe` deployments MegaMoE cannot serve, and
    MegaMoE environment variables set without it. `token_sharded`: whether the
    layer's residual stream is token-sharded across TP + EP."""
    if "VLLM_ROCM_MUSE_MEGA_MOE" in os.environ:
        raise ValueError(
            "VLLM_ROCM_MUSE_MEGA_MOE is not read: select Muse Spark's AITER "
            "MegaMoE with --moe-backend aiter_mega_moe."
        )
    if not mega_moe_requested(vllm_config):
        stray = [name for name in _MEGA_MOE_ENV if name in os.environ]
        if stray:
            raise ValueError(
                f"{', '.join(stray)} only apply with --moe-backend aiter_mega_moe."
            )
        return
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    if not rocm_aiter_ops.is_fused_moe_enabled():
        raise ValueError(
            "--moe-backend aiter_mega_moe requires VLLM_ROCM_USE_AITER=1 and "
            "VLLM_ROCM_USE_AITER_MOE=1."
        )
    if not on_gfx950():
        raise NotImplementedError("AITER MegaMoE requires gfx950.")
    if not token_sharded:
        raise NotImplementedError(
            "Muse Spark runs AITER MegaMoE on its token-sharded residual stream: "
            "--moe-backend aiter_mega_moe requires --enable-expert-parallel with "
            "TP > 1, DP, PP and context parallel 1, no sequence-parallel MoE, and "
            "VLLM_ROCM_MUSE_SP_MIN_TOKENS > 0."
        )


@dataclass
class MuseSparkRocmMoEConfig(MuseSparkMoEConfig):
    """Under `--moe-backend aiter_mega_moe`, the batches MegaMoE does not take
    (and the drafter's MoE layers) pick their experts as under `auto`.
    `mega_moe`: whether MegaMoE also reads the layer's expert weights."""

    mega_moe: bool = False

    def __post_init__(self) -> None:
        if self.moe_backend == MEGA_MOE_BACKEND:
            self.moe_backend = "auto"
        super().__post_init__()


@dataclass
class MuseSparkMegaMoEConfig(MuseSparkRocmMoEConfig):
    mega_moe: bool = True


def mega_moe_min_tokens() -> int:
    return int(os.environ.get("VLLM_ROCM_MUSE_MEGA_MOE_MIN_TOKENS", "4096"))


def mega_reads_staged_gate_up() -> bool:
    """Whether MegaMoEV2 reads the AITER experts' gate/up weights in place
    (AITER's MegaMoE built with gate rows then up rows)."""
    return os.environ.get("AITER_MEGA_W1_GATE_UP", "interleaved") == "separated"


def shuffle_mega_gate_up(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """This rank's gate/up experts, as loaded (`[E, 2I, H/2]` packed MXFP4 +
    e8m0 scales), in MegaMoEV2's layout. Copies: the loaded tensors are then
    converted in place for the AITER experts that serve the other batches.
    The weights are not copied (None) when MegaMoEV2 reads them in place."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    fp4 = torch.float4_e2m1fn_x2
    w13, s13 = layer.w13_weight.data, layer.w13_weight_scale.data
    w2, s2 = layer.w2_weight.data, layer.w2_weight_scale.data
    n, two_i, half_h = w13.shape
    hidden, inter = 2 * half_h, two_i // 2
    if w2.shape != (n, hidden, inter // 2) or s13.shape != (n, two_i, hidden // 32):
        raise ValueError(
            f"unexpected MXFP4 expert shapes w13 {tuple(w13.shape)} "
            f"s13 {tuple(s13.shape)} w2 {tuple(w2.shape)} s2 {tuple(s2.shape)}"
        )
    weights = None
    if not mega_reads_staged_gate_up():
        weights = shuffle_weight_a16w4(w13.view(fp4).clone(), 16, True).contiguous()
    return (
        weights,
        shuffle_scale_a16w4(
            s13.reshape(-1, hidden // 32).clone(), n, True
        ).contiguous(),
    )


def mega_weights(
    layer: torch.nn.Module, gate_up: tuple[torch.Tensor | None, torch.Tensor]
) -> tuple[torch.Tensor, ...]:
    """MegaMoEV2's `(w1, w1_scale, w2, w2_scale)`: the gate/up scale copy, and
    the AITER experts' own down projection (and gate/up weights, when MegaMoEV2
    reads them in place)."""
    # AITER's 16x16 weight shuffle and e8m0 scale shuffle of `w2` are byte for
    # byte MegaMoEV2's a16w4 shuffles (no padding at these shapes); only the
    # gate/up order of `w13` differs.
    w13, s13 = gate_up
    if w13 is None:
        w13 = layer.w13_weight.data
    s2 = layer.w2_weight_scale.data
    return (w13, s13, layer.w2_weight.data, s2.view(-1, s2.shape[-1]))


_SHMEM_READY = False


def _init_shmem(max_tok_per_rank: int) -> None:
    global _SHMEM_READY
    if _SHMEM_READY:
        return
    # MORI reserves the whole static heap up front. MegaMoEV2 allocates about
    # 450 MB of symmetric tensors per rank at 2048 tokens per rank (Muse Spark:
    # top-8, hidden 4096, EP8), so 1G per 2048 leaves about 2x headroom.
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", f"{-(-max_tok_per_rank // 2048)}G")
    import mori

    torch._C._distributed_c10d._register_process_group(
        "muse_mega_moe", get_ep_group().cpu_group
    )
    mori.shmem.shmem_torch_process_group_init("muse_mega_moe")
    _SHMEM_READY = True


class MuseSparkMegaMoE:
    """One layer's MegaMoEV2 weights and norm gain over a runtime shared by
    every layer (its symmetric-heap buffers are large)."""

    _runtimes: dict[tuple, Any] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        weights: tuple[torch.Tensor, ...],
        norm_weight: torch.Tensor,
        norm_gain_center: float,
        norm_eps: float,
    ) -> None:
        ep = get_ep_group()
        self.ep_rank, self.ep_size = ep.rank_in_group, ep.world_size
        self.num_experts, self.top_k = num_experts, top_k
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.weights = weights
        self.gain = (norm_weight.float() + norm_gain_center).contiguous()
        self.eps = float(norm_eps)
        tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_tok_per_rank = next_power_of_2(-(-tokens // self.ep_size))

    def _runtime(self) -> Any:
        key = (self.max_tok_per_rank, self.hidden_size, self.intermediate_size)
        rt = self._runtimes.get(key)
        if rt is None:
            _init_shmem(self.max_tok_per_rank)
            from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

            w13, s13, w2, s2 = self.weights
            rt = MegaMoEV2(
                rank=self.ep_rank,
                world_size=self.ep_size,
                model_dim=self.hidden_size,
                inter_dim=self.intermediate_size,
                experts=self.num_experts,
                topk=self.top_k,
                quant="a4w4",
                w1=w13,
                w1_scale=s13,
                w2=w2,
                w2_scale=s2,
                max_tok_per_rank=self.max_tok_per_rank,
                stage2_p2p_quant=os.environ.get(
                    "VLLM_ROCM_MUSE_MEGA_MOE_P2P_QUANT", "auto"
                ),
                swiglu_limit=0.0,
                routed=True,
                post_route_norm=(self.gain, self.eps),
            )
            logger.info_once(
                "Muse Spark MegaMoE: MegaMoEV2 mtpr=%d", self.max_tok_per_rank
            )
            self._runtimes[key] = rt
        return rt

    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        max_tokens: int,
    ) -> torch.Tensor:
        """This rank's MoE output rows: a view into the shared runtime's
        buffer, valid until the next layer's call. `max_tokens`: the rows of
        the largest EP rank, the same on every rank (it picks the route)."""
        rt = self._runtime()
        rt.bind_weights(*self.weights)
        rt.post_route_norm_gain = self.gain
        return rt.forward(
            x.contiguous(),
            topk_weights.to(torch.float32).contiguous(),
            topk_ids.to(torch.int32).contiguous(),
            max_tokens=max_tokens,
        )
