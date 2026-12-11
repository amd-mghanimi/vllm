# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT warmup for the Triton GEMM behind AITER's tuned GEMM (ROCm only).

Everything AITER-specific for this warmup lives here, so the shared linear and
utils modules only see a single `register_unquantized_gemm_warmup` call.
"""

from __future__ import annotations

import importlib
import logging
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform

_AITER_TRITON_GEMM_MODULES = (
    "aiter.ops.triton._triton_kernels.gemm.basic.gemm_a16w16",
)


@contextmanager
def triton_compile_only(module_names: tuple[str, ...]):
    """Make launches of every Triton kernel in these modules compile only.

    `JITFunction.run(..., warmup=True)` builds the variant the arguments select
    and returns before the launch. Heuristics and autotuner wrappers are looked
    through to the `JITFunction` they wrap.
    """
    patched = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for obj in list(vars(module).values()):
            while obj is not None and not hasattr(obj, "device_caches"):
                obj = getattr(obj, "fn", None)
            if obj is None or obj in patched:
                continue

            def run(*args, _run=obj.run, **kwargs):
                kwargs["warmup"] = True
                return _run(*args, **kwargs)

            obj.run = run
            patched.append(obj)
    try:
        yield
    finally:
        for obj in patched:
            del obj.run


@contextmanager
def _aiter_tgemm_compile_only():
    """AITER's tuned GEMM with its Triton kernel compiled but not launched, and
    every other backend replaced by an allocation."""
    from aiter import tuned_gemm

    def allocate(inp, weights, *args, otype=None, out=None, **kwargs):
        if out is not None:
            return out
        return inp.new_empty((inp.shape[0], weights.shape[0]), dtype=otype or inp.dtype)

    saved = dict(tuned_gemm.solMap)
    aiter_logger = logging.getLogger("aiter")
    level = aiter_logger.level
    for name in saved:
        if name != "triton":
            tuned_gemm.solMap[name] = allocate
    aiter_logger.setLevel(logging.WARNING)
    try:
        with triton_compile_only(_AITER_TRITON_GEMM_MODULES):
            yield
    finally:
        tuned_gemm.solMap.update(saved)
        aiter_logger.setLevel(level)


class AiterTunedGemmKernel(VllmJitKernel["AiterTunedGemmKernel.CompileKey"]):
    """Warm the Triton GEMM AITER's tuned dispatch picks for unquantized layers.

    On gfx950 `rocm_unquantized_gemm` goes to AITER's tuned GEMM, which routes
    some token counts to its Triton kernel; that kernel's variant depends on the
    token count (the config bucket, and whether it divides the tile), so an
    eager step at a new count compiled while serving. The warmup runs the same
    dispatch for every token count a step can have, with the Triton kernel
    compiled only and the other backends replaced by an allocation.

    Registrations carry only the layer's GEMM signature, not its weights, so
    layers of the same shape collapse into one key and the warmup runs on
    scratch tensors with the layer's shape, dtype and strides.
    """

    @dataclass(frozen=True)
    class CompileKey:
        out_features: int
        in_features: int
        dtype: torch.dtype
        weight_strides: tuple[int, ...]
        bias_dtype: torch.dtype | None
        max_num_tokens: int

    def get_warmup_keys(  # type: ignore[override]
        self,
        *,
        out_features: int,
        in_features: int,
        dtype: torch.dtype,
        weight_strides: tuple[int, ...],
        bias_dtype: torch.dtype | None,
        max_num_tokens: int,
    ) -> list[CompileKey]:
        if (
            not current_platform.is_rocm()
            or not rocm_aiter_ops.is_tgemm_enabled()
            or dtype not in (torch.bfloat16, torch.float16)
        ):
            return []
        return [
            self.CompileKey(
                out_features=out_features,
                in_features=in_features,
                dtype=dtype,
                weight_strides=weight_strides,
                bias_dtype=bias_dtype,
                max_num_tokens=max_num_tokens,
            )
        ]

    def compile(self, compile_key: CompileKey) -> None:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

        device = current_platform.device_type
        weight = torch.empty_strided(
            (compile_key.out_features, compile_key.in_features),
            compile_key.weight_strides,
            dtype=compile_key.dtype,
            device=device,
        )
        bias = (
            None
            if compile_key.bias_dtype is None
            else torch.zeros(
                compile_key.out_features, dtype=compile_key.bias_dtype, device=device
            )
        )
        x = torch.zeros(
            compile_key.max_num_tokens,
            compile_key.in_features,
            dtype=compile_key.dtype,
            device=device,
        )
        with _aiter_tgemm_compile_only():
            for num_tokens in range(1, compile_key.max_num_tokens + 1):
                rocm_unquantized_gemm_impl(x[:num_tokens], weight, bias)
        torch.accelerator.synchronize()
        self._compiled_cache[compile_key] = True


AITER_TGEMM_WARMUP = AiterTunedGemmKernel()


def register_unquantized_gemm_warmup(layer: torch.nn.Module, vllm_config) -> None:
    """Register the tuned-GEMM warmup for an unquantized linear layer (ROCm)."""
    if not vllm_config.kernel_config.enable_jit_warmup:
        return
    weight = layer.weight
    if weight.dim() != 2:
        return
    bias = (
        None if getattr(layer, "skip_bias_add", False) else getattr(layer, "bias", None)
    )
    AITER_TGEMM_WARMUP.register_warmup(
        out_features=weight.shape[0],
        in_features=weight.shape[1],
        dtype=weight.dtype,
        weight_strides=tuple(weight.stride()),
        bias_dtype=None if bias is None else bias.dtype,
        max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
    )
