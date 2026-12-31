# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When the Ergo mono decode (`--monokernel` on ROCm) runs, and on what.

It runs only the steps it was built for: decode and verify steps of at most
`runtime.MAX_ROWS` rows (DSpark k = 6 verifies 7 rows a sequence) whose width
vLLM captures as a FULL decode graph, inside that capture, never a PIECEWISE
one, which is replayed for mixed batches. Every other step runs the stock
model. A deployment it cannot serve is refused at startup with every reason,
and the launch inserts the next layer's KV only into a cache laid out as it
addresses it.

Everything here runs on a CPU; the build checks need FlyDSL (compile only).
The refusals on real `VllmConfig`s, which need the ROCm platform's CUDA-graph
settings, are in `test_mono_launch.py`.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono import runtime

K = 6  # DSpark draft tokens: a verify step is K + 1 rows a sequence


# ---------------------------------------------------------------- dispatch


@pytest.fixture
def step(monkeypatch):
    """`ErgoMono.serves` for a step of `rows` rows in forward context `mode`
    (None: no forward context), with the launches built for `widths` (every
    width up to `MAX_ROWS` by default)."""

    def serves(rows, mode=CUDAGraphMode.FULL, widths=None):
        ctx = SimpleNamespace(cudagraph_runtime_mode=mode)
        monkeypatch.setattr(runtime, "is_forward_context_available", lambda: bool(mode))
        monkeypatch.setattr(runtime, "get_forward_context", lambda: ctx)
        if widths is None:
            widths = range(1, runtime.MAX_ROWS + 1)
        mono = SimpleNamespace(keys=dict.fromkeys(widths))
        return runtime.ErgoMono.serves(mono, rows)

    return serves


@pytest.mark.parametrize("seqs", [1, 2, 4, 8, 16, 24, 32])
def test_verify_steps_of_one_and_two_sequences_run_mono(step, seqs):
    assert step(seqs * (K + 1))


def test_decode_steps_run_mono_up_to_max_rows(step):
    assert runtime.MAX_ROWS_XGMI == 16
    assert runtime.MAX_ROWS_PCIE == 224
    assert runtime.MAX_ROWS == 224
    assert all(step(rows) for rows in range(1, runtime.MAX_ROWS + 1))
    assert not step(runtime.MAX_ROWS + 1)
    assert not step(33 * (K + 1))  # 231 rows: the stock model


@pytest.mark.parametrize(
    "blocks, pcie_ar, tp_size, tpx, expected",
    [
        (256, False, 8, False, 16),
        (256, True, 8, False, 16),
        (128, False, 8, False, 16),
        (128, True, 4, False, 16),
        (128, True, 8, True, 16),
        (128, True, 8, False, 224),
    ],
)
def test_max_rows_gating_by_architecture_and_topology(
    blocks, pcie_ar, tp_size, tpx, expected
):
    assert runtime.max_rows(blocks, pcie_ar, tp_size=tp_size, tpx=tpx) == expected


def test_dbo_refusal_respects_per_architecture_max_rows(monkeypatch):
    monkeypatch.setattr(runtime, "_device_refusals", lambda: [])
    # 256-CU xGMI (MI355X/MI350X) keeps MAX_ROWS_XGMI = 16
    monkeypatch.setattr(runtime, "_device_blocks", lambda: 256)
    monkeypatch.setattr(runtime, "_use_pcie_ar", lambda tp, b: False)
    cfg = _config()
    cfg.parallel_config.use_ubatching = True
    cfg.parallel_config.dbo_decode_token_threshold = 24
    assert runtime.config_refusals(cfg) == []
    cfg.parallel_config.dbo_decode_token_threshold = 16
    got = runtime.config_refusals(cfg)
    assert len(got) == 1 and "at most 16 tokens" in got[0], got
    # 128-CU TP8 PCIe (MI350P) serves up to 224 tokens
    monkeypatch.setattr(runtime, "_device_blocks", lambda: 128)
    monkeypatch.setattr(runtime, "_use_pcie_ar", lambda tp, b: True)
    cfg.parallel_config.dbo_decode_token_threshold = 24
    got = runtime.config_refusals(cfg)
    assert len(got) == 1 and "at most 224 tokens" in got[0], got
    cfg.parallel_config.dbo_decode_token_threshold = 224
    got = runtime.config_refusals(cfg)
    assert len(got) == 1 and "at most 224 tokens" in got[0], got
    cfg.parallel_config.dbo_decode_token_threshold = 225
    assert runtime.config_refusals(cfg) == []


def test_only_built_widths_run_mono(step):
    widths = (1, 2, 4, 8, 16)
    assert all(step(rows, widths=widths) for rows in widths)
    assert not any(step(rows, widths=widths) for rows in (3, 7, 15))


@pytest.mark.parametrize("mode", [None, CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE])
def test_only_full_graph_captures_run_mono(step, mode):
    """Replays never call the model; a PIECEWISE graph is replayed for mixed
    batches and an eager step may be a prefill, so neither records it."""
    assert not step(K + 1, mode)


# ---------------------------------------------------------------- refusals
# `test_mono_launch.py` checks the refusals on real VllmConfigs
# (TP, EP, shapes, eager, DBO, the watchdog); these are
# the rest, on a stand-in config.


def _config(**over):
    """The recipe's configuration (TP8 + EP8, FULL decode graphs)."""
    shapes = dict(zip(L.SHAPE_NAMES, L.SHAPES))
    par = dict(
        tensor_parallel_size=8, enable_expert_parallel=True, pipeline_parallel_size=1,
        data_parallel_size=1, enable_eplb=False, use_sequence_parallel_moe=False,
        use_ubatching=False,
    )  # fmt: skip
    for k in list(over):
        if k in par:
            par[k] = over.pop(k)
        elif k in shapes:
            shapes[k] = over.pop(k)
    mode = over.pop("cudagraph_mode", CUDAGraphMode.FULL_AND_PIECEWISE)
    timeout = over.pop("watchdog_timeout", 600.0)
    transfer = over.pop("weight_transfer_config", None)
    assert not over, over
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**par),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(**shapes),
            enable_sleep_mode=False,
            quantization_config=None,
        ),
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        watchdog_config=SimpleNamespace(timeout=timeout),
        weight_transfer_config=transfer,
        kernel_config=SimpleNamespace(monokernel_tp_experts=False),
    )


@pytest.fixture
def refusals(monkeypatch):
    # the GPU and FlyDSL checks: test_mono_launch.py runs on the device
    monkeypatch.setattr(runtime, "_device_refusals", lambda: [])
    return lambda **over: runtime.config_refusals(_config(**over))


@pytest.mark.parametrize(
    "over",
    [
        {},
        {"tensor_parallel_size": 4},
        {"cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY},
    ],
)
def test_the_recipe_is_served(refusals, over):
    assert refusals(**over) == []


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"pipeline_parallel_size": 2}, "no pipeline or data parallelism"),
        ({"data_parallel_size": 2}, "no pipeline or data parallelism"),
        ({"enable_eplb": True}, "no EPLB"),
        ({"use_sequence_parallel_moe": True}, "no EPLB or sequence-parallel"),
        # a PIECEWISE decode graph is replayed for mixed batches
        ({"cudagraph_mode": CUDAGraphMode.PIECEWISE}, "needs FULL CUDA graphs"),
        # one routine for every batch: no decode graphs of their own
        ({"cudagraph_mode": CUDAGraphMode.FULL}, "single graph routine"),
        # RL weight updates would leave the launch's derived weights stale
        ({"weight_transfer_config": object()}, "no weight transfer"),
    ],
)
def test_unservable_deployments_are_refused(refusals, over, reason):
    got = refusals(**over)
    assert len(got) == 1 and reason in got[0], got


def test_every_reason_is_reported(refusals, monkeypatch):
    monkeypatch.setattr(runtime, "_device_refusals", lambda: ["needs CDNA4 (gfx950)"])
    got = refusals(
        pipeline_parallel_size=2,
        enable_eplb=True,
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
    )
    assert got == [
        "needs CDNA4 (gfx950)",
        "no pipeline or data parallelism",
        "no EPLB or sequence-parallel MoE",
        "needs FULL CUDA graphs for decode",
    ], got


@pytest.mark.parametrize(
    "cus, blocks, refused",
    [
        (64, 128, True),
        (128, 128, False),
        (256, 256, False),
    ],
)
def test_device_refusals_and_blocks_by_cu_count(monkeypatch, cus, blocks, refused):
    from vllm.platforms import current_platform, rocm

    monkeypatch.setattr(rocm, "get_cdna_version", lambda: 4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        current_platform, "num_compute_units", lambda idx=0: cus, raising=False
    )
    got = runtime._device_refusals()
    if refused:
        assert len(got) == 1 and f"the GPU has {cus}" in got[0], got
    else:
        assert got == [], got
    assert runtime._device_blocks() == blocks


@pytest.mark.parametrize(
    "tp, blocks, env_val, link_val, expected",
    [
        (4, 128, None, True, False),
        (4, 128, "1", True, False),
        (8, 128, "1", False, True),
        (8, 256, "1", False, True),
        (8, 128, "0", True, False),
        (8, 128, "false", True, False),
        (8, 128, "", True, False),
        (8, 128, None, True, True),
        (8, 256, None, True, True),
        (8, 128, None, False, False),
        (8, 256, None, False, False),
        (8, 128, None, None, True),
        (8, 256, None, None, False),
    ],
)
def test_use_pcie_ar_auto_detect_and_env_override(
    monkeypatch, tp, blocks, env_val, link_val, expected
):
    from vllm.models.ergo.amd.mono.common import peer

    if env_val is None:
        monkeypatch.delenv("VLLM_ERGO_MONO_PCIE_AR", raising=False)
    else:
        monkeypatch.setenv("VLLM_ERGO_MONO_PCIE_AR", env_val)
    monkeypatch.setattr(peer, "is_pcie_link", lambda src=0, dst=1: link_val)
    assert runtime._use_pcie_ar(tp, blocks) is expected


# ---------------------------------------------------------------- KV insert


SLOTS = torch.zeros(4, dtype=torch.int64)


@pytest.fixture
def kv_target(monkeypatch):
    """`_kv_target` of an attention layer whose cache and slot mapping are
    `cache` / `slots`, for a launch built for KV blocks of 64; `bypass`: its
    backend takes a model-written cache (`kv_cache_update_bypass`);
    `kv_dtype`: the layer's `kv_cache_dtype` (by default the recipe's for a
    cache of that element type)."""
    from vllm.model_executor.layers.attention import attention

    def target(cache, kvh=1, slots=SLOTS, bypass=True, kv_dtype=None):
        if kv_dtype is None:
            kv_dtype = "auto" if cache.dtype == torch.bfloat16 else "fp8"
        layer = SimpleNamespace(
            head_size=L.HEAD_DIM, _k_scale="k", _v_scale="v", kv_cache_dtype=kv_dtype
        )
        monkeypatch.setattr(
            attention, "get_attention_context", lambda name: (None, layer, cache, slots)
        )
        attn = SimpleNamespace(layer_name="l", kv_cache_update_bypass=bypass)
        return runtime._kv_target(attn, kvh, 64)

    return target


def _cache(blocks=4, kvh=1, block=64, d=2 * L.HEAD_DIM, dtype=torch.bfloat16):
    return torch.zeros(blocks, kvh, block, d, dtype=dtype)


def test_kv_insert_follows_the_cache_dtype(kv_target):
    """bf16 caches (the sliding-window layers) take mode 1, fp8 e4m3 ones
    mode 2 with the layer's scales; the formats the launch does not write
    (fp8 e5m2, float16) are left to the attention's own insert."""
    cache = _cache()
    assert kv_target(cache)[:2] == (1, cache)
    assert kv_target(cache, kv_dtype="bfloat16")[0] == 1
    for kv_dtype in ("fp8", "fp8_e4m3"):
        got = kv_target(_cache(dtype=torch.uint8), kv_dtype=kv_dtype)
        assert got[0] == 2 and got[3:] == ("k", "v")
    assert kv_target(_cache(dtype=torch.uint8), kv_dtype="fp8_e5m2") == (0,)
    assert kv_target(_cache(dtype=torch.float16), kv_dtype="auto") == (0,)
    assert kv_target(_cache(dtype=torch.float16), kv_dtype="float16") == (0,)


def test_one_kv_head_takes_any_block_size(kv_target):
    """TP8 holds one KV head: a slot's row is `slot * 2 D` whatever the block
    size (the sliding-window layers may get their own)."""
    assert kv_target(_cache(block=128))[0] == 1
    assert kv_target(_cache(kvh=2, block=128), kvh=2) == (0,)
    assert kv_target(_cache(kvh=2), kvh=2)[0] == 1


@pytest.mark.parametrize(
    "cache, slots",
    [
        (_cache(kvh=2), SLOTS),  # another head count
        (_cache(d=L.HEAD_DIM), SLOTS),  # k and v apart
        (_cache().transpose(1, 2), SLOTS),
        (_cache()[0], SLOTS),
        (_cache(), None),  # no slot mapping (profiling)
    ],
)
def test_other_caches_are_left_to_the_attention(kv_target, cache, slots):
    assert kv_target(cache, slots=slots) == (0,)


def test_kv_insert_needs_a_backend_that_takes_a_model_written_cache(kv_target):
    """Without `kv_cache_update_bypass` (e.g. AITER's shuffled KV layout,
    which the launch does not write) the attention updates its cache."""
    assert kv_target(_cache(), bypass=False) == (0,)


def test_the_launch_writes_kv_of_moe_layers_after_a_moe_layer():
    """Layer i + 1's q / k / v come from layer i's launch: both MoE layers
    (the first `num_dense_blocks` are dense)."""
    from vllm.models.ergo.configs import ErgoConfig

    config = ErgoConfig.__new__(ErgoConfig)
    config.num_experts, config.num_dense_blocks = L.EXPERTS, 1
    got = [runtime.launch_writes_kv(config, i) for i in range(4)]
    assert got == [False, False, True, True]
    config.num_experts = 0
    assert not any(runtime.launch_writes_kv(config, i) for i in range(4))


def test_weight_reload_is_refused():
    """The launch keeps weights derived once after loading (the MXFP8 shared
    expert, TP-sharded experts), which a reload would leave stale."""
    from vllm.model_executor.model_loader.reload.inplace import reload_weights
    from vllm.models.ergo.amd.model import ErgoForCausalLM, ErgoModel

    backbone = ErgoModel.__new__(ErgoModel)
    torch.nn.Module.__init__(backbone)
    backbone.mono = None
    backbone.validate_weight_reload()  # before the launches are built
    backbone.mono = object()
    with pytest.raises(NotImplementedError, match="reloading or updating"):
        # refused before the reload resets any layer
        reload_weights(None, backbone, iter(()), None, True)
    with pytest.raises(NotImplementedError, match="reloading or updating"):
        ErgoForCausalLM.load_weights(SimpleNamespace(model=backbone), iter([]))


# ---------------------------------------------------------------- weights


def _weights(rank=0, tp=8, **over):
    """One MoE layer's weights as the recipe loads them (meta tensors)."""
    from vllm.models.ergo.amd.moe import ErgoAiterMxfp4Experts, ErgoMoE

    meta = dict(device="meta")
    local = L.local(tp)
    expert_map = [-1] * L.EXPERTS
    expert_map[rank * local : (rank + 1) * local] = range(local)
    t = lambda *shape, dtype=torch.bfloat16: torch.empty(*shape, dtype=dtype, **meta)  # noqa: E731
    experts = ErgoAiterMxfp4Experts.__new__(ErgoAiterMxfp4Experts)
    experts.quant_config = SimpleNamespace(w1_scale=t(1), w2_scale=t(1))
    routed = SimpleNamespace(
        _expert_map=torch.tensor(over.pop("expert_map", expert_map)),
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(fused_experts=over.pop("experts", experts))
        ),
        w13_weight=over.pop("w13", t(local * L.w1_expert_bytes(), dtype=torch.uint8)),
        w2_weight=t(1),
        expert_output_norm_scale=t(1),
    )
    moe = ErgoMoE.__new__(ErgoMoE)
    torch.nn.Module.__init__(moe)
    moe.experts = SimpleNamespace(routed_experts=routed)
    moe.gate = SimpleNamespace(weight=t(1))
    moe.router_bias = t(1)
    moe.shared_up_proj = SimpleNamespace(weight=over.pop("w_su", t(1)))
    moe.shared_down_proj = SimpleNamespace(weight=t(1))
    moe.shared_expert_output_norm = SimpleNamespace(scale=t(1))
    norm = SimpleNamespace(weight=t(1))
    res = SimpleNamespace(branch_coefficient=t(1), residual_coefficient=t(1))
    layer = SimpleNamespace(
        feed_forward=moe,
        attention=SimpleNamespace(wo=SimpleNamespace(weight=over.pop("w_o", t(1)))),
        post_attention_norm=norm, post_attention_residual=res, ffn_norm=norm,
        post_ffn_norm=norm, post_ffn_residual=res,
    )  # fmt: skip
    assert not over
    return SimpleNamespace(layers=[layer], norm=norm)


@pytest.fixture
def weight_refusals(monkeypatch):
    def run(rank=0, tp=8, mx=(False, False), **over):
        monkeypatch.setattr(
            runtime, "get_tp_group", lambda: SimpleNamespace(rank_in_group=rank)
        )
        return runtime._weight_refusals(_weights(rank, tp, **over), tp, mx)

    return run


@pytest.mark.parametrize("rank, tp", [(0, 8), (5, 8), (3, 4)])
def test_the_recipes_weights_are_taken(weight_refusals, rank, tp):
    assert weight_refusals(rank, tp) == []


def test_mxfp8_shared_expert_weights_are_taken(weight_refusals):
    fp8 = torch.empty(1, dtype=torch.float8_e4m3fn, device="meta")
    assert weight_refusals(mx=(True, False), w_su=fp8) == []
    assert "must be bf16" in weight_refusals(w_su=fp8)[0]


@pytest.mark.parametrize(
    "over, reason",
    [
        ({"expert_map": list(range(L.EXPERTS))}, "not contiguous by rank"),
        ({"expert_map": [-1] * 32 + list(range(32)) + [-1] * 192}, "not contiguous"),
        # another backend's experts (Triton's take the same weight attributes)
        (
            {
                "experts": SimpleNamespace(
                    quant_config=SimpleNamespace(w1_scale=None, w2_scale=None)
                )
            },
            "not AITER's MXFP4 experts",
        ),
        ({"w13": torch.empty(7, dtype=torch.uint8, device="meta")}, "MXFP4 experts"),
        (
            {"w_o": torch.empty(1, dtype=torch.float8_e4m3fn, device="meta")},
            "wo and the shared expert must be bf16",
        ),
    ],
)
def test_weights_the_launch_cannot_read_are_refused(weight_refusals, over, reason):
    got = weight_refusals(**over)
    assert len(got) == 1 and reason in got[0], got


# ---------------------------------------------------------------- the build


def test_expert_addressing_matches_aiters_shuffle():
    """`layout.fp4_tile_dword` / `scale_dword` / `scale_byte` address the
    bytes AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` (the layout
    of vLLM's AITER MXFP4 experts) put each weight and scale at."""
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    g = torch.Generator().manual_seed(0)
    e, n, k = 2, 64, 512  # rows a multiple of 32, K of 256
    w = torch.randint(0, 256, (e, n, k // 2), generator=g, dtype=torch.uint8)
    s = torch.randint(0, 256, (e * n, k // 32), generator=g, dtype=torch.uint8)
    ws = shuffle.shuffle_weight_a16w4(w.view(torch.float4_e2m1fn_x2), 16, False)
    ss = shuffle.shuffle_scale_a16w4(s.view(torch.float8_e8m0fnu), e, False)
    ws, ss = ws.view(torch.uint8).reshape(e, -1), ss.view(torch.uint8).reshape(-1)
    for x in range(e):
        dw = ws[x].view(torch.int32)
        for rg in range(n // 16):
            for st in range(k // 128):
                for lane in range(64):
                    gq, r = divmod(lane, 16)
                    row, col = rg * 16 + r, (st * 128 + 32 * gq) // 2
                    at = L.fp4_tile_dword(rg, k, st, lane)
                    got = dw[at : at + 4].view(torch.uint8)
                    assert torch.equal(got, w[x, row, col : col + 16])
                    word = int(
                        ss.view(torch.int32)[L.scale_dword(x, n, k, rg, st, lane)]
                    )
                    byte = (word >> (8 * L.scale_byte(rg, st))) & 0xFF
                    assert byte == int(s[x * n + row, st * 4 + gq])


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("blocks", [128, 256])
def test_scratch_and_peer_regions_do_not_overlap(tp, blocks):
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.common import guard
    from vllm.models.ergo.amd.mono.layer import (
        peer_buffer_bytes,
        peer_layout,
        scratch_bytes,
        scratch_layout,
    )

    for lay, start in [
        (scratch_layout(s, tp, blocks), 0)
        for s in range(1, runtime.max_rows(blocks, pcie_ar=False, tp_size=tp) + 1)
    ] + [(peer_layout(tp, blocks), guard.FLAG_BYTES)]:
        spans = sorted(lay.values())
        assert spans[0][0] >= start
        assert all(o % 8 == 0 for o, _ in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:])), spans
    assert peer_buffer_bytes(tp, blocks) >= guard.FLAG_BYTES + 2 * (
        scratch_bytes(peer_layout(tp, blocks)) - guard.FLAG_BYTES
    )


def test_xgmi_peer_layout_preserves_upstream_hbm_footprint():
    """xGMI PeerBuffer stays capped at upstream XGMI_S_MAX = 32 (~54 MiB/GPU),
    preventing uncached HBM inflation on 256-CU MI355X/MI350X."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import (
        XGMI_S_MAX,
        peer_buffer_bytes,
    )

    assert XGMI_S_MAX == 2 * L.TILE_M == 32
    xgmi_bytes = peer_buffer_bytes(8, 256, pcie_ar=False)
    assert 50 * 1024 * 1024 <= xgmi_bytes < 60 * 1024 * 1024, xgmi_bytes


def test_pcie_ar_dual_region_peer_and_scratch_layout(monkeypatch):
    """PCIe AR splits peer IPC into uncached posted flags + fine-grained
    payload (`addresses = [flag_addrs..., payload_addrs...]`) and stages local
    partials in non-overlapping `ar1_*` / `ar23_*` scratch regions."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.common import guard, peer
    from vllm.models.ergo.amd.mono.layer import (
        PCIE_BUFFERS,
        PCIE_MAILBOXES,
        peer_buffer_bytes,
        peer_payload_bytes,
        scratch_layout,
    )
    from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE

    flag_bytes = peer_buffer_bytes(8, 128, pcie_ar=True)
    pay_bytes = peer_payload_bytes(pcie_ar=True)
    assert flag_bytes == AR_PCIE.flag_buffer_bytes()
    assert flag_bytes >= guard.FLAG_BYTES
    assert peer_payload_bytes(pcie_ar=False) == 0
    assert pay_bytes == AR_PCIE.payload_buffer_bytes(L.MAX_TOKENS) and pay_bytes > 0

    for s in range(1, runtime.max_rows(128, True) + 1):
        lay = scratch_layout(s, 8, 128, pcie_ar=True)
        for name in PCIE_MAILBOXES + PCIE_BUFFERS:
            assert name in lay and lay[name][1] > 0, (s, name)
        spans = sorted(lay.values())
        assert all(o % 8 == 0 for o, _ in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:])), spans

    # Verify PeerBuffer dual-region address table layout without requiring GPUs.
    alloc_calls: list[tuple[int, int]] = []

    def fake_alloc(nbytes: int, flags: int = peer._DEVICE_MALLOC_UNCACHED) -> int:
        alloc_calls.append((nbytes, flags))
        return 0x1000_0000 if flags == peer._DEVICE_MALLOC_UNCACHED else 0x2000_0000

    monkeypatch.setattr(peer, "_alloc", fake_alloc)
    monkeypatch.setattr(
        peer.torch,
        "as_tensor",
        lambda obj, device=None: torch.zeros(
            obj.__cuda_array_interface__["shape"], dtype=torch.uint8
        ),
    )
    buf = peer.PeerBuffer(
        flag_bytes,
        group=None,
        rank=0,
        npes=1,
        device=torch.device("cpu"),
        payload_bytes=pay_bytes,
    )
    try:
        assert alloc_calls == [
            (flag_bytes, peer._DEVICE_MALLOC_UNCACHED),
            (pay_bytes, peer._DEVICE_MALLOC_FINEGRAINED),
        ]
        assert buf.addresses.tolist() == [0x1000_0000, 0x2000_0000]
    finally:
        # Clear without pushing fake pointers into `_RETIRED`.
        buf.local = 0
        buf.payload_local = 0


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # Activates strictly for 128-CU TP8 PCIe AR at s > 16 and s % 4 == 0
        (dict(tokens=20, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=28, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=36, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=56, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=72, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=112, tp=8, blocks=128, pcie_ar=True), True),
        (dict(tokens=112, tp=8, blocks=128, pcie_ar=True, split_mono=True), True),
        (dict(tokens=168, tp=8, blocks=128, pcie_ar=True, split_mono=True), True),
        (dict(tokens=224, tp=8, blocks=128, pcie_ar=True, split_mono=True), True),
        # Leaves s <= 16 untouched
        (dict(tokens=1, tp=8, blocks=128, pcie_ar=True), False),
        (dict(tokens=4, tp=8, blocks=128, pcie_ar=True), False),
        (dict(tokens=7, tp=8, blocks=128, pcie_ar=True), False),
        (dict(tokens=16, tp=8, blocks=128, pcie_ar=True), False),
        # Leaves non-multiple-of-4 high-batch widths untouched
        (dict(tokens=17, tp=8, blocks=128, pcie_ar=True), False),
        (dict(tokens=21, tp=8, blocks=128, pcie_ar=True), False),
        (dict(tokens=30, tp=8, blocks=128, pcie_ar=True), False),
        # Leaves 256-CU xGMI, non-PCIe, TP4, TPX, and explicit opt-out untouched
        (dict(tokens=28, tp=8, blocks=256, pcie_ar=False), False),
        (dict(tokens=28, tp=8, blocks=256, pcie_ar=True), False),
        (dict(tokens=7, tp=8, blocks=256, pcie_ar=False), False),
        (dict(tokens=28, tp=8, blocks=128, pcie_ar=False), False),
        (dict(tokens=28, tp=4, blocks=128, pcie_ar=True), False),
        (dict(tokens=28, tp=8, blocks=128, pcie_ar=True, tpx=True), False),
        (
            dict(
                tokens=28, tp=8, blocks=128, pcie_ar=True, pcie_ar_fused_ar2=False
            ),
            False,
        ),
    ],
)
def test_fused_ar2_gating(kwargs, expected):
    """Early-RS-only AR2 + pre-AG4 shared-norm fusion activates strictly for
    128-CU TP8 PCIe AR at s > 16 with s % 4 == 0."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import LayerBuild, use_fused_ar2

    assert use_fused_ar2(LayerBuild(**kwargs)) is expected


def test_pcie_ar_32cta_and_xcd_layout_bounds():
    """MAX_AR_CTAS == 32 scratch/peer layout stays strictly within PeerBuffer
    bounds while preserving XGMI_S_MAX == 32 (52.0 MiB/GPU) on 256-CU xGMI."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.common import guard
    from vllm.models.ergo.amd.mono.layer import (
        S_MAX,
        XGMI_S_MAX,
        peer_buffer_bytes,
        scratch_layout,
    )
    from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE

    assert AR_PCIE.MAX_AR_CTAS == 32
    assert AR_PCIE.ar_ctas(1, 32, 15) == 4
    assert AR_PCIE.ar_ctas(7, 32, 15) == 4
    assert AR_PCIE.ar_ctas(16, 32, 15) == 8
    assert AR_PCIE.ar_ctas(28, 32, 0b0101) == 32
    assert AR_PCIE.ar_ctas(112, 32, 0b0101) == 32
    assert AR_PCIE.ar_ctas(112, 8, 0b0101) == 8

    # Worst-case flag offset (slot=3, stage=2, cta=31, local=3) fits in PeerBuffer
    flag_bytes = peer_buffer_bytes(8, 128, pcie_ar=True)
    max_flag_i32 = (
        ((AR_PCIE.NUM_SLOTS - 1) * 3 + 2) * AR_PCIE.MAX_AR_CTAS
        + (AR_PCIE.MAX_AR_CTAS - 1)
    ) * AR_PCIE.FLAG_STRIDE_I32 + 3
    assert guard.FLAG_BYTES + (max_flag_i32 + 1) * 4 <= flag_bytes

    # Worst-case XCD arrival counter and AR2 wave-ssq offsets fit in scratch
    lay = scratch_layout(S_MAX, 8, 128, pcie_ar=True)
    max_ctr_idx = (((AR_PCIE.NUM_SLOTS - 1) * 3 + 2) * 8 + 3) * 16
    assert (max_ctr_idx + 1) * 4 <= lay["ar_xcd_ctr"][1]
    assert S_MAX * 4 * 4 <= lay["ar2_ssq_w"][1]
    for done_name in ("ar1_done", "ar2_done", "ar23_done"):
        assert lay[done_name][1] >= AR_PCIE.MAX_AR_CTAS * 8

    # 256-CU xGMI HBM footprint remains untouched at XGMI_S_MAX = 32 (52.0 MiB/GPU)
    assert XGMI_S_MAX == 32
    xgmi_bytes = peer_buffer_bytes(8, 256, pcie_ar=False)
    assert 50 * 1024 * 1024 <= xgmi_bytes < 60 * 1024 * 1024, xgmi_bytes


@pytest.mark.parametrize(
    "over, what",
    [
        ({"tokens": 0}, "rows"),
        ({"tokens": L.SINGLE_MAX_TOKENS + 1, "blocks": 128, "pcie_ar": True}, "single-kernel"),
        ({"tokens": L.MAX_TOKENS + 1}, "rows"),
        ({"tp": 2}, "tp 2"),
        ({"blocks": 64}, "blocks 64"),
        ({"tokens": 16, "tpx": True}, "TPX takes"),
        ({"tp": 4, "pcie_ar": True}, "pcie_ar requires TP8 without TPX"),
        ({"tpx": True, "pcie_ar": True}, "pcie_ar requires TP8 without TPX"),
        ({"tokens": 28, "blocks": 256, "pcie_ar": False}, "requires 128-CU"),
        ({"tokens": 28, "blocks": 256, "pcie_ar": True}, "requires 128-CU"),
        ({"tokens": 28, "blocks": 128, "pcie_ar": False}, "requires 128-CU"),
    ],
)
def test_unbuildable_launches_are_refused(over, what):
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import LayerBuild, build_layer

    with pytest.raises(ValueError, match=what):
        build_layer(LayerBuild(**{"tokens": 7, **over}))


def test_split_mono_dispatch_and_refusals():
    """Split-Mono dispatches strictly on 128-CU TP8 PCIe at >= SPLIT_MIN_TOKENS
    (or > SINGLE_MAX_TOKENS) and refuses 256-CU xGMI, TP4, TPX, and S > 224."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import LayerBuild, build_layer
    from vllm.models.ergo.amd.mono.split import build_split_layer

    assert runtime.SPLIT_MIN_TOKENS == 112
    assert L.SINGLE_MAX_TOKENS == 112
    assert L.MAX_TOKENS == 224

    # Default dispatch boundary on 128-CU TP8 PCIe
    assert not runtime.use_split_mono(56, 128, True)
    assert not runtime.use_split_mono(72, 128, True)
    assert not runtime.use_split_mono(111, 128, True)
    assert runtime.use_split_mono(112, 128, True)
    assert runtime.use_split_mono(168, 128, True)
    assert runtime.use_split_mono(224, 128, True)
    # Custom threshold (0 disables split below SINGLE_MAX_TOKENS, still splits > 112)
    assert not runtime.use_split_mono(112, 128, True, split_min_tokens=0)
    assert runtime.use_split_mono(113, 128, True, split_min_tokens=0)
    assert runtime.use_split_mono(72, 128, True, split_min_tokens=72)
    # Never dispatches on 256-CU xGMI, non-PCIe, TP4, or TPX
    assert not runtime.use_split_mono(112, 256, False)
    assert not runtime.use_split_mono(112, 256, True)
    assert not runtime.use_split_mono(112, 128, False)
    assert not runtime.use_split_mono(112, 128, True, tp_size=4)
    assert not runtime.use_split_mono(112, 128, True, tpx=True)

    # Both build_split_layer and build_layer(split_mono=True) enforce 128-CU PCIe guard
    bad_keys = [
        LayerBuild(tokens=112, tp=8, blocks=256, pcie_ar=False, split_mono=True),
        LayerBuild(tokens=112, tp=8, blocks=256, pcie_ar=True, split_mono=True),
        LayerBuild(tokens=112, tp=8, blocks=128, pcie_ar=False, split_mono=True),
        LayerBuild(tokens=112, tp=4, blocks=128, pcie_ar=True, split_mono=True),
        LayerBuild(tokens=112, tp=8, blocks=128, pcie_ar=True, tpx=True, split_mono=True),
        LayerBuild(tokens=225, tp=8, blocks=128, pcie_ar=True, split_mono=True),
    ]
    for key in bad_keys:
        with pytest.raises(ValueError):
            build_split_layer(key)
        with pytest.raises(ValueError):
            build_layer(key)


@pytest.mark.parametrize("s", [112, 168, 224])
def test_split_mono_scratch_and_peer_layout_bounds(s):
    """Split-Mono scratch/peer layout at S=112,168,224 stays non-overlapping
    and in-bounds while preserving XGMI_S_MAX=32 (52.0 MiB/GPU) on MI355X."""
    pytest.importorskip("flydsl")
    from vllm.models.ergo.amd.mono.layer import (
        PCIE_BUFFERS,
        PCIE_MAILBOXES,
        SPLIT_BUFFERS,
        XGMI_S_MAX,
        peer_buffer_bytes,
        peer_payload_bytes,
        scratch_layout,
    )
    from vllm.models.ergo.amd.mono.stages import allreduce_pcie as AR_PCIE

    lay = scratch_layout(s, 8, 128, pcie_ar=True, split_mono=True)
    for name in PCIE_MAILBOXES + PCIE_BUFFERS + SPLIT_BUFFERS:
        assert name in lay and lay[name][1] > 0, (s, name)
    spans = sorted(lay.values())
    assert all(o % 8 == 0 for o, _ in spans)
    assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:])), spans

    np_tot = -(-s // 8)
    for rdy in ("route_rdy", "bstat1_rdy", "bstat2_rdy"):
        assert lay[rdy][1] >= np_tot * 8, (s, rdy)
    assert lay["ar2_ssq_w"][1] >= s * 4 * 4
    assert lay["ar_claim"][1] >= AR_PCIE.CLAIM_WORDS * 4
    assert peer_payload_bytes(pcie_ar=True) == AR_PCIE.payload_buffer_bytes(L.MAX_TOKENS)
    assert peer_buffer_bytes(8, 128, pcie_ar=True) == AR_PCIE.flag_buffer_bytes()

    # MI355X/MI350X xGMI footprint untouched
    assert XGMI_S_MAX == 32
    xgmi_bytes = peer_buffer_bytes(8, 256, pcie_ar=False)
    assert 50 * 1024 * 1024 <= xgmi_bytes < 60 * 1024 * 1024, xgmi_bytes


@pytest.mark.parametrize("blocks", [128, 256])
@pytest.mark.parametrize(
    "key",
    [
        dict(tokens=1),
        dict(tokens=7),
        dict(tokens=14),
        dict(tokens=16),
        dict(tokens=7, tpx=True),
        dict(tokens=14, tpx=True),
        dict(tokens=7, shared_up_mxfp8=True, shared_down_mxfp8=True),
        dict(tokens=7, wo_packed=True, wqkv_packed=True),
        dict(tokens=7, tp=4),
    ],
)
def test_launch_compiles(key, blocks, monkeypatch):
    """The builds the recipe and its options take compile for gfx950 (no
    launch: the GPU tests run them), on any host: FlyDSL's own target
    override."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.ergo.amd.mono.layer import ABI, LayerBuild, build_layer

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    launch = build_layer(
        LayerBuild(**{"kv_block_size": 64, "eps": 1e-12, "blocks": blocks, **key})
    )
    flyc.compile(launch, *[0] * len(ABI), compile_only=True)


@pytest.mark.parametrize("tokens", [1, 7, 16, 28, 36, 56, 72, 112])
def test_pcie_ar_launch_compiles(tokens, monkeypatch):
    """128-CU TP8 cached-IPC 2-socket PCIe all-reduce builds compile for gfx950
    across decode and high-batch DSpark verify widths (S=1..112)."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.ergo.amd.mono.layer import ABI, LayerBuild, build_layer

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    launch = build_layer(
        LayerBuild(
            tokens=tokens,
            tp=8,
            blocks=128,
            kv_block_size=64,
            eps=1e-12,
            pcie_ar=True,
        )
    )
    flyc.compile(launch, *[0] * len(ABI), compile_only=True)


@pytest.mark.parametrize("tokens", [28, 56, 72, 112])
def test_pcie_ar2_bf16_launch_compiles(tokens, monkeypatch):
    """Optional BF16 cross-socket AR2 builds compile cleanly for high-batch S."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.ergo.amd.mono.layer import ABI, LayerBuild, build_layer

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    launch = build_layer(
        LayerBuild(
            tokens=tokens,
            tp=8,
            blocks=128,
            kv_block_size=64,
            eps=1e-12,
            pcie_ar=True,
            pcie_ar2_bf16=True,
        )
    )
    flyc.compile(launch, *[0] * len(ABI), compile_only=True)


@pytest.mark.parametrize("tokens", [112, 168, 224])
@pytest.mark.parametrize("ar2_bf16", [False, True])
def test_split_mono_launch_compiles(tokens, ar2_bf16, monkeypatch):
    """Split-Mono (HA + 4-wave AGPR HM + HB) compiles cleanly for gfx950 at c16..c32."""
    flyc = pytest.importorskip("flydsl.compiler")
    from vllm.models.ergo.amd.mono.layer import LayerBuild
    from vllm.models.ergo.amd.mono.split import build_split_layer
    from vllm.models.ergo.amd.mono.split.ha import HA_ABI
    from vllm.models.ergo.amd.mono.split.hb import HB_ABI
    from vllm.models.ergo.amd.mono.split.hm import HM_ABI

    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    ha, hm, hb = build_split_layer(
        LayerBuild(
            tokens=tokens,
            tp=8,
            blocks=128,
            kv_block_size=64,
            eps=1e-12,
            pcie_ar=True,
            pcie_ar2_bf16=ar2_bf16,
            split_mono=True,
        )
    )
    flyc.compile(ha, *[0] * len(HA_ABI), compile_only=True)
    flyc.compile(hm, *[0] * len(HM_ABI), compile_only=True)
    flyc.compile(hb, *[0] * len(HB_ABI), compile_only=True)
