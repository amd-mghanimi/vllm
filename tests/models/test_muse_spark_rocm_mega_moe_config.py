# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--moe-backend aiter_mega_moe` selection for Muse Spark on ROCm (CPU only)."""

import dataclasses
import sys
from types import SimpleNamespace

import pytest
import torch

import vllm._aiter_ops as aiter_ops
from vllm.config.kernel import KernelConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.models.muse_spark.amd import mega_moe

ENV = (
    "VLLM_ROCM_MUSE_MEGA_MOE",
    "VLLM_ROCM_MUSE_MEGA_MOE_MIN_TOKENS",
    "VLLM_ROCM_MUSE_MEGA_MOE_P2P_QUANT",
    "AITER_MEGA_W1_GATE_UP",
)


def _vllm_config(moe_backend: str) -> SimpleNamespace:
    return SimpleNamespace(kernel_config=SimpleNamespace(moe_backend=moe_backend))


@pytest.fixture
def rocm_env(monkeypatch):
    """gfx950 with AITER installed; `aiter(moe=...)` sets the AITER switches."""
    # vllm.platforms.rocm reads the GPU arch on import.
    rocm = SimpleNamespace(on_gfx950=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: True)

    def aiter(moe: bool) -> None:
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1" if moe else "0")
        aiter_ops.rocm_aiter_ops.refresh_env_variables()

    aiter(moe=True)
    yield SimpleNamespace(aiter=aiter, rocm=rocm, monkeypatch=monkeypatch)
    monkeypatch.undo()
    aiter_ops.rocm_aiter_ops.refresh_env_variables()


def test_kernel_config_accepts_backend() -> None:
    assert KernelConfig(moe_backend="aiter_mega_moe").moe_backend == "aiter_mega_moe"


def test_valid_deployment(rocm_env) -> None:
    rocm_env.monkeypatch.setenv("AITER_MEGA_W1_GATE_UP", "separated")
    mega_moe.validate_mega_moe_config(_vllm_config("aiter_mega_moe"), True)
    assert mega_moe.mega_moe_requested(_vllm_config("aiter_mega_moe"))
    assert not mega_moe.mega_moe_requested(_vllm_config("auto"))


def test_requires_aiter_moe(rocm_env) -> None:
    rocm_env.aiter(moe=False)
    with pytest.raises(ValueError, match="VLLM_ROCM_USE_AITER_MOE=1"):
        mega_moe.validate_mega_moe_config(_vllm_config("aiter_mega_moe"), True)
    # Without the backend, AITER MoE stays optional.
    mega_moe.validate_mega_moe_config(_vllm_config("auto"), True)


def test_requires_gfx950(rocm_env) -> None:
    rocm_env.monkeypatch.setattr(rocm_env.rocm, "on_gfx950", lambda: False)
    with pytest.raises(NotImplementedError, match="gfx950"):
        mega_moe.validate_mega_moe_config(_vllm_config("aiter_mega_moe"), True)


def test_requires_token_sharded_stream(rocm_env) -> None:
    with pytest.raises(NotImplementedError, match="--enable-expert-parallel"):
        mega_moe.validate_mega_moe_config(_vllm_config("aiter_mega_moe"), False)


@pytest.mark.parametrize("moe_backend", ["auto", "aiter_mega_moe"])
def test_rejects_removed_switch(rocm_env, moe_backend: str) -> None:
    rocm_env.monkeypatch.setenv("VLLM_ROCM_MUSE_MEGA_MOE", "1")
    with pytest.raises(ValueError, match="--moe-backend aiter_mega_moe"):
        mega_moe.validate_mega_moe_config(_vllm_config(moe_backend), True)


@pytest.mark.parametrize("name", ENV[1:])
def test_rejects_mega_env_without_backend(rocm_env, name: str) -> None:
    rocm_env.monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=name):
        mega_moe.validate_mega_moe_config(_vllm_config("auto"), True)
    mega_moe.validate_mega_moe_config(_vllm_config("aiter_mega_moe"), True)


def _moe_config(cls, moe_backend: str):
    return cls(
        num_experts=8,
        experts_per_token=2,
        hidden_dim=64,
        intermediate_size=64,
        num_local_experts=8,
        num_logical_experts=8,
        activation=MoEActivation.SILU,
        device="cpu",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend=moe_backend,
    )


@pytest.mark.parametrize(
    ("cls", "mega"),
    [(mega_moe.MuseSparkRocmMoEConfig, False), (mega_moe.MuseSparkMegaMoEConfig, True)],
)
def test_moe_config_picks_experts_as_auto(cls, mega: bool) -> None:
    config = _moe_config(cls, "aiter_mega_moe")
    assert config.moe_backend == "auto"
    assert config.mega_moe is mega
    assert config.should_defer_moe_finalize(1)
    assert dataclasses.replace(config, max_num_tokens=256).mega_moe is mega
    assert _moe_config(cls, "triton").moe_backend == "triton"
