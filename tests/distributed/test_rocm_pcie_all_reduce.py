# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit and 8-GPU verification tests for MI350P PCIe exact BF16->FP32 all-reduce."""

from __future__ import annotations

import importlib.util
import os
import random
import socket
import time
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators import rocm_pcie_all_reduce as pcie_ar
from vllm.distributed.device_communicators import rocm_pcie_ipc_peer as pcie_peer

TEST_WIDTHS = (1, 4, 7, 16, 28, 56, 112)
WRAPAROUND_STEPS = 32  # 8 full wraparounds of the 4-slot ring buffer
MAX_ABS_TOL = 0.015625  # 1/64 (2^-6) vs FP64 rank-order sum rounded to BF16


def _mi350p_skip_reason() -> str | None:
    ok, reason = pcie_ar.check_mi350p_pcie_support()
    if not ok:
        return reason
    if importlib.util.find_spec("flydsl") is None:
        return "requires flydsl"
    if importlib.util.find_spec("aiter") is None:
        return "requires aiter"
    return None


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_worker_pg(rank: int, world_size: int, port: int) -> torch.device:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
    )
    return device


# ---------------------------------------------------------------------------
# Pure host unit tests (run on any machine, no 8-GPU hardware required)
# ---------------------------------------------------------------------------


def test_launch_config_and_layout_bounds():
    assert pcie_ar.default_launch_config(1, "hca2") == (4, 256)
    assert pcie_ar.default_launch_config(2, "hca2") == (4, 512)
    assert pcie_ar.default_launch_config(4, "3stage") == (4, 512)
    assert pcie_ar.default_launch_config(7, "3stage") == (4, 512)
    assert pcie_ar.default_launch_config(16, "3stage") == (8, 512)
    assert pcie_ar.default_launch_config(112, "3stage") == (8, 512)
    assert pcie_ar.default_blocks(56, "3stage") == 8

    slot_b = pcie_ar._slot_bytes_for(pcie_ar.MAX_ROWS, pcie_ar.HIDDEN)
    assert slot_b % 4096 == 0
    assert slot_b >= 10 * pcie_ar.MAX_ROWS * (pcie_ar.HIDDEN // 4) * 2
    assert pcie_ar._flag_bytes_for() == pcie_ar.NUM_SLOTS * 3 * pcie_ar.MAX_CTAS * 64
    assert set(pcie_peer.MEMORY_FLAGS) == {"cached", "finegrained", "uncached"}


def test_peer_heap_rejects_unknown_memory_mode():
    with pytest.raises(ValueError, match="Unknown payload_memory"):
        pcie_peer.PeerPcieHeap(
            4096,
            4096,
            rank=0,
            npes=1,
            device=torch.device("cpu"),
            payload_memory="invalid_mode",
        )


def test_check_mi350p_pcie_support_rejects_non_rocm_or_few_gpus(monkeypatch):
    from vllm.platforms import current_platform, rocm

    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    ok, reason = pcie_ar.check_mi350p_pcie_support()
    assert not ok and "ROCm" in reason

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx950", lambda: False)
    ok, reason = pcie_ar.check_mi350p_pcie_support()
    assert not ok and "gfx950" in reason

    monkeypatch.setattr(rocm, "on_gfx950", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    ok, reason = pcie_ar.check_mi350p_pcie_support()
    assert not ok and "8 GPUs" in reason


def test_decode_row_counts():
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 4, 16, 32]
        ),
        num_speculative_tokens=6,
    )
    # 1, K and 1 + K rows per request; 32 * 6 and 32 * 7 exceed MAX_ROWS.
    assert pcie_ar.decode_row_counts(config) == {
        1, 4, 16, 32, 6, 24, 96, 7, 28, 112,
    }  # fmt: skip
    config.num_speculative_tokens = 0
    assert pcie_ar.decode_row_counts(config) == {1, 4, 16, 32}
    config.compilation_config.decode_cudagraph_capture_request_sizes = None
    assert pcie_ar.decode_row_counts(config) == set()


def test_backend_only_takes_built_rows_during_capture(monkeypatch):
    backend = object.__new__(pcie_ar.PcieAllReduceBackend)
    backend.disabled, backend.hidden = False, 64
    backend.rows, backend._ready = frozenset({7, 28}), {7}
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    def x(rows, hidden=64, dtype=torch.bfloat16):
        return torch.empty(rows, hidden, dtype=dtype)

    assert backend.should_use(x(7)) and backend.should_use(x(28))
    assert not backend.should_use(x(8))
    assert not backend.should_use(x(7, hidden=32))
    assert not backend.should_use(x(7, dtype=torch.float32))
    capturing = True
    assert backend.should_use(x(7)) and not backend.should_use(x(28))


# ---------------------------------------------------------------------------
# Live 8x MI350P PCIe multi-rank workers & pytest entrypoints
# ---------------------------------------------------------------------------


def _coherence_worker(rank: int, world_size: int, port: int) -> None:
    device = _init_worker_pg(rank, world_size, port)
    try:
        for mem in ("finegrained", "cached"):
            mismatches = pcie_peer.verify_ipc_coherence(
                rank,
                world_size,
                device,
                payload_memory=mem,
                n_bytes=256 << 10,
                verify_iters=WRAPAROUND_STEPS,
                blocks=8,
                threads=256,
            )
            for topo_name, bad in mismatches.items():
                assert bad == 0, (
                    f"IPC coherence mismatch: mem={mem}, topo={topo_name}, "
                    f"mismatches={bad}"
                )
    finally:
        dist.barrier()
        dist.destroy_process_group()


def _make_step_input(
    rows: int, hidden: int, rank: int, step: int, device: torch.device
) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(10_000 + step * 97 + rank * 13 + rows * 7)
    # Scale 0.25 keeps 8-rank sums in ~[-3, 3], matching bench_pcie_ar.py where
    # 1 BF16 ULP is <= 0.015625 (2^-6).
    return (torch.randn((rows, hidden), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )


def _check_allreduce_step(
    x_in: torch.Tensor,
    out: torch.Tensor,
    rank: int,
    world_size: int,
    label: str,
) -> float:
    # Gloo all_gather supports uint8 across all PyTorch builds (unlike bfloat16/int16).
    in_u8_cpu = x_in.view(torch.uint8).cpu().contiguous()
    out_u8_cpu = out.view(torch.uint8).cpu().contiguous()

    gathered_in = [torch.empty_like(in_u8_cpu) for _ in range(world_size)]
    gathered_out = [torch.empty_like(out_u8_cpu) for _ in range(world_size)]
    dist.all_gather(gathered_in, in_u8_cpu)
    dist.all_gather(gathered_out, out_u8_cpu)

    # 1. Exact 8-rank bit-identity
    ref_bits = gathered_out[0]
    for peer in range(1, world_size):
        assert torch.equal(ref_bits, gathered_out[peer]), (
            f"[{label}] rank {peer} output differs bitwise from rank 0"
        )

    # 2. Exact FP64 rank-order sum tolerance
    ref_bf16 = sum(t.view(torch.bfloat16).to(torch.float64) for t in gathered_in).to(
        torch.bfloat16
    )
    max_abs = float(
        (out_u8_cpu.view(torch.bfloat16).to(torch.float32) - ref_bf16.to(torch.float32))
        .abs()
        .max()
        .item()
    )
    assert max_abs <= MAX_ABS_TOL, (
        f"[{label}] rank {rank} max_abs_vs_fp64={max_abs} > {MAX_ABS_TOL}"
    )
    return max_abs


def _allreduce_worker(rank: int, world_size: int, port: int) -> None:
    device = _init_worker_pg(rank, world_size, port)
    stream = torch.cuda.Stream(device=device)
    runners = [
        ("fp32_ar2", True, TEST_WIDTHS),
        ("bf16_ar2", False, (7, 56)),
    ]
    try:
        for variant_name, ar2_fp32, widths in runners:
            ar = pcie_ar.PcieAllReduce(
                rank,
                world_size,
                device,
                max_rows=max(TEST_WIDTHS),
                hidden=pcie_ar.HIDDEN,
                ar2_fp32=ar2_fp32,
            )
            try:
                for rows in widths:
                    dist.barrier()
                    ar.reset_state()
                    dist.barrier()

                    # Eager pre-compile + correctness check (step 0)
                    x_buf = _make_step_input(rows, pcie_ar.HIDDEN, rank, 0, device)
                    out_buf = torch.empty_like(x_buf)
                    with torch.cuda.stream(stream):
                        ar(x_buf, out_buf)
                    stream.synchronize()
                    worst_abs = _check_allreduce_step(
                        x_buf,
                        out_buf,
                        rank,
                        world_size,
                        f"{variant_name}/eager/S={rows}",
                    )

                    # CUDA-graph capture + 32-step wraparound verification
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        ar(x_buf, out_buf)
                    stream.synchronize()
                    dist.barrier()

                    for step in range(1, WRAPAROUND_STEPS + 1):
                        x_step = _make_step_input(
                            rows, pcie_ar.HIDDEN, rank, step, device
                        )
                        with torch.cuda.stream(stream):
                            x_buf.copy_(x_step)
                            g.replay()
                        stream.synchronize()
                        step_abs = _check_allreduce_step(
                            x_step,
                            out_buf,
                            rank,
                            world_size,
                            f"{variant_name}/graph/S={rows}/step={step}",
                        )
                        worst_abs = max(worst_abs, step_abs)
                    if rank == 0:
                        print(
                            f"[PASS] {variant_name} S={rows:3d} "
                            f"algo={ar.algo_for(rows):6s} "
                            f"steps={WRAPAROUND_STEPS} bit_identical=True "
                            f"worst_max_abs_vs_fp64={worst_abs:.6g}",
                            flush=True,
                        )
            finally:
                ar.close()
    finally:
        dist.barrier()
        dist.destroy_process_group()


_SKIP_REASON = _mi350p_skip_reason()


@pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")
def test_dual_region_ipc_coherence():
    """Verify dual-region HIP IPC (finegrained/cached payload + uncached flags)
    across 32-step 4-slot wraparound on 8x MI350P PCIe."""
    port = _get_free_port()
    mp.spawn(
        _coherence_worker,
        args=(pcie_ar.WORLD_SIZE, port),
        nprocs=pcie_ar.WORLD_SIZE,
        join=True,
    )


@pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")
def test_rocm_pcie_all_reduce_exact_and_wraparound():
    """Verify 8-rank bit-identity and max_abs_vs_fp64 <= 0.015625 across
    S = 1, 4, 7, 16, 28, 56, 112 over 32-step CUDA-graphed ring wraparound."""
    port = _get_free_port()
    mp.spawn(
        _allreduce_worker,
        args=(pcie_ar.WORLD_SIZE, port),
        nprocs=pcie_ar.WORLD_SIZE,
        join=True,
    )


MIXED_WIDTHS = (1, 6, 7, 16, 28, 56, 112)
MIXED_STEPS = 2000


def _mixed_widths_worker(rank: int, world_size: int, port: int) -> None:
    device = _init_worker_pg(rank, world_size, port)
    stream = torch.cuda.Stream(device=device)
    order = random.Random(0)  # the same on every rank
    skew = random.Random(1 + rank)  # different on every rank
    ar = pcie_ar.PcieAllReduce(rank, world_size, device, max_rows=max(MIXED_WIDTHS))
    try:
        graphs, xs, outs, want = {}, {}, {}, {}
        for rows in MIXED_WIDTHS:
            x = _make_step_input(rows, pcie_ar.HIDDEN, rank, rows, device)
            out = torch.empty_like(x)
            with torch.cuda.stream(stream):
                ar(x, out)
            stream.synchronize()
            _check_allreduce_step(x, out, rank, world_size, f"mixed/first/S={rows}")
            graphs[rows] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[rows], stream=stream):
                ar(x, out)
            xs[rows], outs[rows], want[rows] = x, out, out.clone()
        busy = torch.ones(1024, 1024, device=device)
        bad = torch.zeros((), dtype=torch.int64, device=device)
        with torch.cuda.stream(stream):
            for _ in range(MIXED_STEPS):
                rows = order.choice(MIXED_WIDTHS)
                for _ in range(skew.randrange(4)):
                    busy @ busy
                outs[rows].zero_()
                graphs[rows].replay()
                bad += (outs[rows] != want[rows]).any()
        stream.synchronize()
        assert bad.item() == 0, f"rank {rank}: {bad.item()} of {MIXED_STEPS} wrong"
    finally:
        ar.close()
        dist.destroy_process_group()


@pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")
def test_rocm_pcie_all_reduce_mixed_widths():
    """One runner, widths in random order without a reset, ranks out of step:
    launches use 4 or 8 workgroups but must share one step count."""
    mp.spawn(
        _mixed_widths_worker,
        args=(pcie_ar.WORLD_SIZE, _get_free_port()),
        nprocs=pcie_ar.WORLD_SIZE,
        join=True,
    )


def _width_change_worker(rank: int, world_size: int, port: int) -> None:
    device = _init_worker_pg(rank, world_size, port)

    def runner():
        return pcie_ar.PcieAllReduce(rank, world_size, device, max_rows=28)

    def step(ar, rows, label):
        x = _make_step_input(rows, pcie_ar.HIDDEN, rank, 0, device)
        out = torch.empty_like(x)
        ar(x, out)
        torch.cuda.current_stream().synchronize()
        _check_allreduce_step(x, out, rank, world_size, label)

    try:
        for rows in (7, 28):  # compile first, so that only the sleep skews ranks
            ar = runner()
            step(ar, rows, f"width change/compile/S={rows}")
            ar.close()
        for late in range(4):
            ar = runner()
            step(ar, 7, f"width change/late={late}/S=7")
            dist.barrier()
            if rank % 4 == late:
                time.sleep(0.5)
            step(ar, 28, f"width change/late={late}/S=28")
            ar.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or "")
def test_rocm_pcie_all_reduce_late_rank_after_width_change():
    """After a launch of 4 workgroups, a launch of 8 must still wait for a late
    rank: no flag of the first launch may look like one of the second."""
    mp.spawn(
        _width_change_worker,
        args=(pcie_ar.WORLD_SIZE, _get_free_port()),
        nprocs=pcie_ar.WORLD_SIZE,
        join=True,
    )
