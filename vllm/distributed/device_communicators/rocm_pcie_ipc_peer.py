# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual-region symmetric HIP IPC peer heap for MI350P PCIe collectives.

On 8x MI350P (gfx950 over 2x4 PCIe Gen5 x16 sockets, non-coherent P2P), storing
bulk payloads into uncached (`0x3`) IPC peer memory defeats L2 write-combining
and turns every CU store into an individual PCIe TLP.

`PeerPcieHeap` splits symmetric peer memory into two 2 MiB-aligned HIP IPC
regions per rank:
  1. `payload` (`hipDeviceMallocFinegrained = 0x1` default, or
     `hipDeviceMallocDefault = 0x0` / `hipDeviceMallocUncached = 0x3`) so
     coalesced 16B CU stores combine into full cache-line PCIe bursts in the
     sender's L2.
  2. `flags` (`hipDeviceMallocUncached = 0x3`) for posted system-scope arrival
     flags that bypass cache on both sender and receiver.
"""

import ctypes
import functools
from typing import Any

import torch
import torch.distributed as dist

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1

HIP_DEVICE_MALLOC_DEFAULT = 0x0  # cached (write-back L2)
HIP_DEVICE_MALLOC_FINEGRAINED = 0x1  # fine-grained coherent
HIP_DEVICE_MALLOC_UNCACHED = 0x3  # uncached (flags / control words)

MEMORY_FLAGS: dict[str, int] = {
    "cached": HIP_DEVICE_MALLOC_DEFAULT,
    "finegrained": HIP_DEVICE_MALLOC_FINEGRAINED,
    "uncached": HIP_DEVICE_MALLOC_UNCACHED,
}

# HIP IPC maps peer memory in 2 MiB granules; partial trailing granules can fault.
_GRANULE = 2 << 20

# Keep closed allocations and peer mappings alive until process exit: freeing
# uncached pages on gfx950 and reusing them can expose stale cache lines.
_RETIRED: list[tuple[int, list[int]]] = []

_PROBE_CACHE: dict[tuple[Any, ...], Any] = {}


class PeerMemoryError(RuntimeError):
    """The collective HIP IPC peer handshake failed on this or another rank."""


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def hip_runtime() -> ctypes.CDLL:
    """Return the exact `libamdhip64` library already loaded by PyTorch."""
    path = None
    with open("/proc/self/maps") as maps:
        for line in maps:
            if "libamdhip64" in line:
                path = line.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    sig = {
        "hipExtMallocWithFlags": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipFree": [ctypes.c_void_p],
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _IpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipGetErrorString": [ctypes.c_int],
    }
    for name, args in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int
    return lib


def _check(err: int, what: str) -> None:
    if err:
        msg = hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{what}: {msg.decode() if msg else err}")


def _alloc_with_flags(nbytes: int, flags: int) -> tuple[int, int]:
    size = max(_GRANULE, -(-nbytes // _GRANULE) * _GRANULE)
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), size, flags),
        f"hipExtMallocWithFlags(flags=0x{flags:x}, size={size})",
    )
    _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    return int(ptr.value), size  # type: ignore[arg-type]


def _get_handle(ptr: int) -> bytes:
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(ctypes.string_at(ctypes.byref(h), _IPC_HANDLE_BYTES))


def _open_handle(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _IPC_HANDLE_BYTES)
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out), h, _IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        ),
        "hipIpcOpenMemHandle",
    )
    return int(out.value)  # type: ignore[arg-type]


class _DeviceBytes:
    """Zero-copy `__cuda_array_interface__` view over a raw device pointer."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class PeerRegion:
    """One symmetric HIP IPC memory region mapped across all `npes` ranks."""

    def __init__(
        self,
        nbytes: int,
        flags: int,
        group: dist.ProcessGroup | None,
        rank: int,
        npes: int,
        device: torch.device,
    ):
        self.rank = rank
        self.npes = npes
        self.flags = flags
        self.nbytes = nbytes
        self.device = device
        with torch.cuda.device(device):
            self.local, self.alloc_bytes = _alloc_with_flags(nbytes, flags)
            self.bytes: torch.Tensor | None = torch.as_tensor(
                _DeviceBytes(self.local, nbytes), device=device
            )
            self._opened: list[int] = []
            addresses = [self.local]
            if npes > 1:
                handles: list[Any] = [None] * npes
                dist.all_gather_object(
                    handles, (nbytes, flags, _get_handle(self.local)), group=group
                )
                addresses, failure = [], None
                try:
                    for peer, (size, pflags, handle) in enumerate(handles):
                        if size != nbytes or pflags != flags:
                            raise RuntimeError(
                                f"rank {peer} offers ({size}B, flags=0x{pflags:x}), "
                                f"this rank ({nbytes}B, flags=0x{flags:x})"
                            )
                        if peer == rank:
                            addresses.append(self.local)
                        else:
                            base = _open_handle(handle)
                            self._opened.append(base)
                            addresses.append(base)
                except RuntimeError as err:
                    failure = err
                backend = (
                    dist.get_backend(group)
                    if group is not None
                    else dist.get_backend()
                )
                ok_dev = torch.device("cpu") if backend == "gloo" else device
                ok = torch.tensor(
                    [int(failure is None)], dtype=torch.int32, device=ok_dev
                )
                dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
                if not ok.item():
                    self.close()
                    raise PeerMemoryError(
                        "peer memory handshake failed on "
                        f"{'this' if failure else 'another'} rank"
                    ) from failure
            self.addresses = torch.tensor(addresses, dtype=torch.int64, device=device)

    def close(self) -> None:
        """Retire local allocation and opened peer handles (idempotent)."""
        if self.local:
            _RETIRED.append((self.local, self._opened))
            self.bytes = None
            self.local = 0
            self._opened = []


class PeerPcieHeap:
    """Two-region symmetric HIP IPC heap for MI350P PCIe collectives.

    - `payload`: finegrained (`0x1`), cached (`0x0`), or uncached (`0x3`) bulk
      buffer where coalesced 16B CU stores combine in L2 over PCIe.
    - `flags`: uncached (`0x3`) control buffer for posted system-scope arrival
      flags.
    """

    def __init__(
        self,
        payload_bytes: int,
        flag_bytes: int,
        *,
        group: dist.ProcessGroup | None = None,
        rank: int,
        npes: int,
        device: torch.device,
        payload_memory: str = "finegrained",
    ):
        if payload_memory not in MEMORY_FLAGS:
            raise ValueError(
                f"Unknown payload_memory={payload_memory!r}; "
                f"expected one of {sorted(MEMORY_FLAGS)}"
            )
        self.payload_memory = payload_memory
        self.rank = rank
        self.npes = npes
        self.device = device
        self.payload = PeerRegion(
            payload_bytes,
            MEMORY_FLAGS[payload_memory],
            group,
            rank,
            npes,
            device,
        )
        try:
            self.flags = PeerRegion(
                flag_bytes,
                HIP_DEVICE_MALLOC_UNCACHED,
                group,
                rank,
                npes,
                device,
            )
        except Exception:
            self.payload.close()
            raise

    @property
    def payload_addresses(self) -> torch.Tensor:
        return self.payload.addresses

    @property
    def flag_addresses(self) -> torch.Tensor:
        return self.flags.addresses

    def close(self) -> None:
        self.flags.close()
        self.payload.close()


def build_ipc_probe_kernel(
    *,
    n_bytes: int,
    store_bytes: int = 16,
    store_cm: int = 0,
    use_rel_fence: bool = True,
    use_acq_fence: bool = False,
    load_cm: int = 17,
    blocks: int = 8,
    threads: int = 256,
    num_slots: int = 4,
):
    """Build a FlyDSL ring/pair peer write + flag + coherence verify kernel.

    Each rank writes a distinct per-iteration pattern (`tag * 131 + rank * 17 +
    idx`) into `dst_rank`'s payload slot, publishes an uncached flag `tag`,
    waits for `src_rank`'s flag `tag`, reads the received payload from its own
    local slot, and accumulates any mismatch count into `err_out[0]`.
    """
    key = (
        n_bytes,
        store_bytes,
        store_cm,
        use_rel_fence,
        use_acq_fence,
        load_cm,
        blocks,
        threads,
        num_slots,
    )
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
    from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
    from flydsl.expr.typing import Int32, Int64, T

    if n_bytes % 16 != 0 or store_bytes not in (4, 16):
        raise ValueError(
            f"n_bytes ({n_bytes}) must be a multiple of 16 and "
            f"store_bytes ({store_bytes}) must be 4 or 16"
        )
    n_vecs = n_bytes // 16
    # Contiguous 128B-aligned (8 x 16B) slices per CTA
    cta_vecs = -(-((n_vecs + blocks - 1) // blocks) // 8) * 8
    iters_per_thread = max(1, (cta_vecs + threads - 1) // threads)
    slot_stride_bytes = n_bytes
    flag_stride_i32 = 16  # 64B cache line per CTA

    def _uniform(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

    def _uniform64(v):
        v = fx.Int64(v)
        return (fx.Int64(_uniform(fx.Int32(v >> 32))) << 32) | fx.Int64(
            fx.Uint32(_uniform(fx.Int32(v)))
        )

    def _load_ptr64(table, idx):
        pw = fx.Vector(
            bo.buffer_load(
                bo.create_buffer_resource_from_addr(table),
                fx.Int32(idx) * 2,
                vec_width=2,
                dtype=T.i32,
            )
        )
        return (fx.Int64(_uniform(pw[1])) << 32) | fx.Int64(fx.Uint32(_uniform(pw[0])))

    @flyc.kernel
    def kprobe(
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        err_out: Int64,
        rank: Int32,
        dst_rank: Int32,
        src_rank: Int32,
        do_verify: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x

        ctr_rsrc = bo.create_buffer_resource_from_addr(step_ctrs)
        epoch = _uniform(
            fx.Int32(
                bo.buffer_load(
                    ctr_rsrc, bid, vec_width=1, dtype=T.i32, cache_modifier=16
                )
            )
        )
        tag = epoch + 1
        slot = epoch & (num_slots - 1)
        slot_off = fx.Int64(slot) * fx.Int64(slot_stride_bytes)

        dst_pay = _uniform64(_load_ptr64(payload_ptrs, dst_rank) + slot_off)
        my_pay = _uniform64(_load_ptr64(payload_ptrs, rank) + slot_off)
        dst_flg = _load_ptr64(flag_ptrs, dst_rank)
        my_flg = _load_ptr64(flag_ptrs, rank)

        dst_rsrc = bo.create_buffer_resource_from_addr(dst_pay)
        my_rsrc = bo.create_buffer_resource_from_addr(my_pay)

        base_v = bid * cta_vecs
        end_v = fx.min(base_v + cta_vecs, n_vecs)
        send_seed = tag * 131 + rank * 17
        if const_expr(store_bytes == 16):
            for i in range_constexpr(iters_per_thread):
                v = base_v + i * threads + tid
                if v < end_v:
                    w0 = send_seed + v * 4
                    vec = fx.Vector.from_elements(
                        [w0, w0 + 1, w0 + 2, w0 + 3], fx.Int32
                    )
                    bo.buffer_store(vec, dst_rsrc, v * 4, cache_modifier=store_cm)
        else:
            for lane_pass in range_constexpr(4):
                for i in range_constexpr(iters_per_thread):
                    v = base_v + i * threads + tid
                    if v < end_v:
                        idx_dw = v * 4 + lane_pass
                        bo.buffer_store(
                            send_seed + idx_dw,
                            dst_rsrc,
                            idx_dw,
                            cache_modifier=store_cm,
                        )
                rocdl.sched_barrier(0)

        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        flag_idx = (slot * blocks + bid) * flag_stride_i32
        dst_flag_addr = dst_flg + fx.Int64(flag_idx) * 4
        my_flag_addr = my_flg + fx.Int64(flag_idx) * 4

        if tid == 0:
            if const_expr(use_rel_fence):
                comm_ops.fence_system_release()
            comm_ops.store_i32_global_system_monotonic(dst_flag_addr, tag)
            cur = fx.Int32(comm_ops.load_i32_global_system(my_flag_addr))
            while cur != tag:
                rocdl.s_sleep(1)
                cur = fx.Int32(comm_ops.load_i32_global_system(my_flag_addr))
            if const_expr(use_acq_fence):
                comm_ops.fence_system_acquire()
            bo.buffer_store(tag, ctr_rsrc, bid, cache_modifier=16)
        gpu.barrier()

        if do_verify != 0:
            recv_seed = tag * 131 + src_rank * 17
            bad = fx.Int32(0)
            for i in range_constexpr(iters_per_thread):
                v = base_v + i * threads + tid
                if v < end_v:
                    got = fx.Vector(
                        bo.buffer_load(
                            my_rsrc,
                            v * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=load_cm,
                        )
                    )
                    e0 = recv_seed + v * 4
                    bad = bad + (got[0] != e0).select(fx.Int32(1), fx.Int32(0))
                    bad = bad + (got[1] != e0 + 1).select(fx.Int32(1), fx.Int32(0))
                    bad = bad + (got[2] != e0 + 2).select(fx.Int32(1), fx.Int32(0))
                    bad = bad + (got[3] != e0 + 3).select(fx.Int32(1), fx.Int32(0))
            if bad != 0:
                comm_ops.atomic_add_agent(err_out, bad)

    _STREAM = fx.Stream(None)

    @flyc.jit
    def launch(
        payload_ptrs: Int64,
        flag_ptrs: Int64,
        step_ctrs: Int64,
        err_out: Int64,
        rank: Int32,
        dst_rank: Int32,
        src_rank: Int32,
        do_verify: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kprobe(
            payload_ptrs,
            flag_ptrs,
            step_ctrs,
            err_out,
            rank,
            dst_rank,
            src_rank,
            do_verify,
        ).launch(grid=(blocks,), block=(threads,), stream=stream)

    _PROBE_CACHE[key] = launch
    return launch


def _run_compiled(launcher, *args) -> None:
    import flydsl.compiler as flyc

    cf = getattr(launcher, "_cf", None)
    if cf is not None:
        cf(*args)
        return
    launcher._cf = flyc.compile(launcher, *args)


def verify_ipc_coherence(
    rank: int,
    world_size: int,
    device: torch.device,
    *,
    group: dist.ProcessGroup | None = None,
    payload_memory: str = "finegrained",
    n_bytes: int = 256 << 10,
    verify_iters: int = 32,
    blocks: int = 8,
    threads: int = 256,
    num_slots: int = 4,
) -> dict[str, int]:
    """Verify multi-iteration dual-region IPC coherence on 8x MI350P PCIe.

    Returns `{topology_name: total_mismatches_across_all_ranks}` for both:
      - `intra_ring`: rank -> sock * 4 + (local + 1) % 4
      - `cross_pair`: rank -> rank ^ 4
    """
    if world_size != 8:
        raise ValueError(f"Expected 8 GPUs, got {world_size}")

    flag_bytes = num_slots * blocks * 16 * 4
    sock = rank // 4
    local = rank % 4
    topologies = {
        "intra_ring": (sock * 4 + (local + 1) % 4, sock * 4 + (local - 1) % 4),
        "cross_pair": (rank ^ 4, rank ^ 4),
    }

    heap = PeerPcieHeap(
        n_bytes * num_slots,
        flag_bytes,
        group=group,
        rank=rank,
        npes=world_size,
        device=device,
        payload_memory=payload_memory,
    )
    launcher = build_ipc_probe_kernel(
        n_bytes=n_bytes,
        store_bytes=16,
        store_cm=0,
        use_rel_fence=True,
        use_acq_fence=False,
        load_cm=17,
        blocks=blocks,
        threads=threads,
        num_slots=num_slots,
    )

    backend = dist.get_backend(group) if group is not None else dist.get_backend()
    reduce_dev = torch.device("cpu") if backend == "gloo" else device
    stream = torch.cuda.Stream(device=device)
    err_out = torch.zeros(1, dtype=torch.int32, device=device)
    mismatches_by_topo: dict[str, int] = {}

    try:
        for topo_name, (dst_rank, src_rank) in topologies.items():
            dist.barrier(group=group)
            torch.cuda.synchronize(device)
            assert heap.flags.bytes is not None and heap.payload.bytes is not None
            heap.flags.bytes.zero_()
            heap.payload.bytes.zero_()
            step_ctrs = torch.zeros(blocks, dtype=torch.int32, device=device)
            err_out.zero_()
            torch.cuda.synchronize(device)
            dist.barrier(group=group)

            with torch.cuda.stream(stream):
                for _ in range(verify_iters):
                    _run_compiled(
                        launcher,
                        heap.payload_addresses.data_ptr(),
                        heap.flag_addresses.data_ptr(),
                        step_ctrs.data_ptr(),
                        err_out.data_ptr(),
                        rank,
                        dst_rank,
                        src_rank,
                        1,
                        torch.cuda.current_stream(device),
                    )
            stream.synchronize()

            total_err = err_out.to(reduce_dev)
            dist.all_reduce(total_err, op=dist.ReduceOp.SUM, group=group)
            mismatches_by_topo[topo_name] = int(total_err.item())
    finally:
        heap.close()

    return mismatches_by_topo
