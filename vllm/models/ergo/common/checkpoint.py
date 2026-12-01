# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint loading shared by every Ergo platform implementation.

The released checkpoints hold one tensor per file, with the routed experts as
`[first:end]` slabs of BF16 `[num, in, out]` weights or as whole pre-quantized
`[E, out, in(/2)]` tensors with UE8M0 scales. `ErgoCheckpointMixin` maps them
onto a model that exposes `_initial_slots` (`(physical, local slot, logical)`
per local expert) and `_is_prequant_experts`.
"""

from collections.abc import Iterable

import regex as re
import torch

from vllm.model_executor.model_loader.weight_utils import default_weight_loader

EXPERT_SLAB_RE = re.compile(r"(.+\.feed_forward\.(up_proj|down_proj))\[(\d+):(\d+)\]")
EXPERT_WHOLE_RE = re.compile(r"(.+\.feed_forward)\.(up_proj|down_proj)(_scale)?$")


class ErgoCheckpointMixin:
    _initial_slots: list[tuple[int, int, int]]
    _is_prequant_experts: bool

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Expert slabs holding none of this rank's experts are never read."""
        slab = EXPERT_SLAB_RE.fullmatch(name)
        if slab is None:
            return False
        first, end = int(slab.group(3)), int(slab.group(4))
        return not any(first <= logical < end for _, _, logical in self._initial_slots)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for checkpoint_name, weight in weights:
            if checkpoint_name.startswith("output."):
                name = "lm_head." + checkpoint_name.removeprefix("output.")
            else:
                name = "model." + checkpoint_name.replace(
                    "tok_embeddings.", "embed_tokens.", 1
                )
            slab = EXPERT_SLAB_RE.fullmatch(name)
            if slab is not None:
                loaded |= self._load_experts(
                    slab.group(1).rsplit(".", 1)[0],
                    _expert_param_name(slab.group(2), is_scale=False),
                    int(slab.group(3)),
                    weight,
                    transpose=True,
                )
                continue
            whole = EXPERT_WHOLE_RE.fullmatch(name)
            if whole is not None:
                is_scale = whole.group(3) is not None
                if is_scale and not self._is_prequant_experts:
                    raise ValueError(
                        f"Unexpected expert scale {checkpoint_name} without "
                        "pre-quantized expert quantization_config"
                    )
                loaded |= self._load_experts(
                    whole.group(1),
                    _expert_param_name(whole.group(2), is_scale),
                    0,
                    weight,
                    # Pre-quantized experts are `[E, out, in]`, others `[E, in, out]`.
                    transpose=not self._is_prequant_experts,
                )
                continue
            if name.endswith((".shared_up_proj", ".shared_down_proj")):
                # [in, out] in the checkpoint.
                module = self.get_submodule(name)
                module.weight.weight_loader(module.weight, weight.t())
                name += ".weight"
            elif name.endswith(".feed_forward.expert_output_norm.scale"):
                # [num_experts, hidden]: keep the rows of the local slots.
                name = name.removesuffix(".expert_output_norm.scale")
                name += ".experts.routed_experts.expert_output_norm_scale"
                param = params[name]
                logicals = [logical for _, _, logical in self._initial_slots]
                # Through the weight loader, so online quantization's layerwise
                # loading counts these elements toward the layer.
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, weight[logicals])
            elif name.endswith(".feed_forward.gate_kernel"):
                # [hidden, num_experts] in the checkpoint.
                params[name].data.copy_(weight.t().to(torch.bfloat16))
            else:
                if name not in params:
                    raise ValueError(f"Unknown Ergo tensor {checkpoint_name}")
                param = params[name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is None:
                    if param.shape != weight.shape:
                        raise ValueError(
                            f"Ergo weight {checkpoint_name} has shape "
                            f"{tuple(weight.shape)}, expected {tuple(param.shape)}"
                        )
                    param.data.copy_(weight)
                else:
                    weight_loader(param, weight)
            loaded.add(name)
        return loaded

    def _load_experts(
        self,
        feed_forward_name: str,
        param_name: str,
        first: int,
        experts: torch.Tensor,
        transpose: bool,
    ) -> set[str]:
        """Load the logical experts `first`.. of `experts` into every physical
        expert that replicates them; the experts' weight loader keeps only the
        local ones."""
        routed_experts = self.get_submodule(
            f"{feed_forward_name}.experts"
        ).routed_experts
        shard_id = "w1" if param_name.startswith("w13") else "w2"
        param = getattr(routed_experts, param_name)
        for physical, _, logical in self._initial_slots:
            if first <= logical < first + experts.shape[0]:
                expert = experts[logical - first]
                param.weight_loader(
                    param,
                    expert.t() if transpose else expert,
                    param_name,
                    shard_id=shard_id,
                    expert_id=physical,
                )
        return {
            name
            for name, _ in routed_experts.named_parameters(
                prefix=f"{feed_forward_name}.experts.routed_experts"
            )
            if name.endswith(param_name)
        }


def _expert_param_name(leaf: str, is_scale: bool) -> str:
    base = "w13" if leaf == "up_proj" else "w2"
    return f"{base}_weight_scale" if is_scale else f"{base}_weight"
