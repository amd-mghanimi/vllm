# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Symmetric peer memory for in-kernel TP collectives, through this process's HIP
runtime.

Supports both:
  - Single uncached IPC region (MI355X xGMI default: `payload_bytes=0`).
  - Dual-region IPC heap (MI350P PCIe: uncached `0x3` posted sync/guard flags +
    fine-grained `0x1` cached-write-combining payload buffer), exposing both
    address tables in `addresses` (`[flag_addrs..., payload_addrs...]`).

Construction is collective, and all ranks refuse together.

Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6 (MIT License,
Copyright (C) 2026, Advanced Micro Devices, Inc.): atom/mono/runtime/peer_memory.py.
"""

from __future__ import annotations

import ctypes
import functools

import torch
import torch.distributed as dist

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_DEVICE_MALLOC_DEFAULT = 0x0
_DEVICE_MALLOC_FINEGRAINED = 0x1
_DEVICE_MALLOC_UNCACHED = 0x3
# hsa_amd_link_info_type_t: HYPERTRANSPORT=0, QPI=1, PCIE=2, INFINIBAND=3, XGMI=4
_HIP_LINK_TYPE_PCIE = 2
_HIP_LINK_TYPE_XGMI = 4
# a peer maps an IPC handle in 2 MiB granules, so a partial last granule faults there
_GRANULE = 2 << 20
# closed buffers and their peer mappings, kept until the process exits: on MI355X, pages
# a kernel had used uncached, once freed and reused by ordinary allocations, gave later
# kernels stale cache lines (64-byte runs of zeros or older values)
_RETIRED: list = []


class PeerMemoryError(RuntimeError):
    """The peer handshake failed on this or another rank."""


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def hip_runtime():
    """The HIP runtime this process loaded (torch's), not a second copy."""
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
    if hasattr(lib, "hipExtGetLinkTypeAndHopCount"):
        fn = lib.hipExtGetLinkTypeAndHopCount
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        fn.restype = ctypes.c_int
    return lib


def link_info(src_dev: int = 0, dst_dev: int = 1) -> tuple[int, int] | None:
    """Return `(link_type, hop_count)` from `hipExtGetLinkTypeAndHopCount`,
    or None if unavailable."""
    try:
        lib = hip_runtime()
        if not hasattr(lib, "hipExtGetLinkTypeAndHopCount"):
            return None
        link_type = ctypes.c_uint32(0)
        hop_count = ctypes.c_uint32(0)
        err = lib.hipExtGetLinkTypeAndHopCount(
            src_dev, dst_dev, ctypes.byref(link_type), ctypes.byref(hop_count)
        )
        if err != 0:
            return None
        return int(link_type.value), int(hop_count.value)
    except Exception:
        return None


def is_pcie_link(src_dev: int = 0, dst_dev: int = 1) -> bool | None:
    """Return True if the P2P link between `src_dev` and `dst_dev` is PCIe,
    False if xGMI/non-PCIe, or None if the query is unavailable."""
    info = link_info(src_dev, dst_dev)
    if info is None:
        return None
    return info[0] == _HIP_LINK_TYPE_PCIE


def _check(err: int, what: str) -> None:
    if err:
        msg = hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{what}: {msg.decode() if msg else err}")


def _alloc(nbytes: int, flags: int = _DEVICE_MALLOC_UNCACHED) -> int:
    size = max(_GRANULE, -(-nbytes // _GRANULE) * _GRANULE)
    ptr = ctypes.c_void_p()
    _check(
        hip_runtime().hipExtMallocWithFlags(ctypes.byref(ptr), size, flags),
        f"hipExtMallocWithFlags(flags=0x{flags:x})",
    )
    _check(hip_runtime().hipMemset(ptr, 0, size), "hipMemset")
    return int(ptr.value)  # ty: ignore[invalid-argument-type]


def _alloc_uncached(nbytes: int) -> int:
    return _alloc(nbytes, _DEVICE_MALLOC_UNCACHED)


def _handle(ptr: int) -> bytes:
    h = _IpcHandle()
    _check(
        hip_runtime().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
        "hipIpcGetMemHandle",
    )
    return bytes(ctypes.string_at(ctypes.byref(h), _IPC_HANDLE_BYTES))


def _open(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _IPC_HANDLE_BYTES)
    out = ctypes.c_void_p()
    _check(
        hip_runtime().hipIpcOpenMemHandle(
            ctypes.byref(out), h, _IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        ),
        "hipIpcOpenMemHandle",
    )
    return int(out.value)  # ty: ignore[invalid-argument-type]


class _DeviceBytes:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _exchange_region(
    local: int, nbytes: int, flags: int, group, rank: int, npes: int
) -> tuple[list[int], list[int], RuntimeError | None]:
    """Exchange one symmetric HIP IPC region across `npes` ranks."""
    opened: list[int] = []
    if npes <= 1:
        return [local], opened, None
    handles: list = [None] * npes
    dist.all_gather_object(handles, (nbytes, flags, _handle(local)), group=group)
    addresses: list[int] = []
    failure: RuntimeError | None = None
    try:
        for peer, (size, pflags, handle) in enumerate(handles):
            if size != nbytes or pflags != flags:
                raise RuntimeError(
                    f"rank {peer} offers ({size} bytes, flags=0x{pflags:x}), "
                    f"this rank ({nbytes} bytes, flags=0x{flags:x}): "
                    "the ranks build their buffers in different orders"
                )
            if peer == rank:
                addresses.append(local)
            else:
                base = _open(handle)
                opened.append(base)
                addresses.append(base)
    except RuntimeError as err:  # every rank must still reach the agreement
        failure = err
    return addresses, opened, failure


class PeerBuffer:
    """One uncached buffer (and optional fine-grained payload buffer for PCIe)
    per rank and every peer's address (`addresses`, int64 on the device).
    `group` is a CPU (gloo) group of the `npes` ranks.

    When `payload_bytes == 0` (xGMI default), `addresses` has shape `[npes]`.
    When `payload_bytes > 0` (PCIe 2-region mode), `addresses` has shape
    `[2 * npes]`: `[flag_addrs..., payload_addrs...]`.
    """

    def __init__(
        self,
        nbytes: int,
        group,
        rank: int,
        npes: int,
        device: torch.device,
        *,
        payload_bytes: int = 0,
        payload_flags: int = _DEVICE_MALLOC_FINEGRAINED,
    ):
        self.rank = rank
        self.npes = npes
        self.local = _alloc(nbytes, _DEVICE_MALLOC_UNCACHED)
        # a view, not an owner of the memory under it
        self.bytes = torch.as_tensor(_DeviceBytes(self.local, nbytes), device=device)
        self._opened: list[int] = []
        self.payload_local = 0
        self.payload_bytes = None
        self._payload_opened: list[int] = []

        addresses, self._opened, failure = _exchange_region(
            self.local, nbytes, _DEVICE_MALLOC_UNCACHED, group, rank, npes
        )
        pay_addresses: list[int] = []
        if payload_bytes > 0:
            try:
                self.payload_local = _alloc(payload_bytes, payload_flags)
                self.payload_bytes = torch.as_tensor(
                    _DeviceBytes(self.payload_local, payload_bytes), device=device
                )
            except RuntimeError as err:
                failure = failure or err
            if self.payload_local:
                pay_addresses, self._payload_opened, pay_fail = _exchange_region(
                    self.payload_local, payload_bytes, payload_flags, group, rank, npes
                )
                failure = failure or pay_fail
            elif npes > 1:
                # Participate in the collective gather even if local alloc failed.
                dist.all_gather_object(
                    [None] * npes, (0, payload_flags, b""), group=group
                )

        if npes > 1:
            ok = torch.tensor([int(failure is None)], dtype=torch.int32)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if not ok.item():
                self.close()
                raise PeerMemoryError(
                    "peer memory handshake failed on "
                    f"{'this' if failure else 'another'} rank"
                ) from failure

        all_addrs = addresses + pay_addresses if payload_bytes > 0 else addresses
        self.addresses = torch.tensor(all_addrs, dtype=torch.int64, device=device)

    def close(self) -> None:
        """Drop the buffer(s), keeping memory and peer mappings in `_RETIRED`
        (idempotent)."""
        if self.local:
            _RETIRED.append((self.local, self._opened))
            self.bytes, self.local, self._opened = None, 0, []
        if self.payload_local:
            _RETIRED.append((self.payload_local, self._payload_opened))
            self.payload_bytes, self.payload_local, self._payload_opened = None, 0, []
