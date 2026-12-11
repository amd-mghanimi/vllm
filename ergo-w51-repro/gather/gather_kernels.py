"""Variants of vLLM's ROCm `cp_mha_gather_cache` kernel for the launch-config study.

baseline    vLLM main 7d183981 (2026-12-10): one program per token and KV head.
headblock   vllm#69379: one program per token and block of HEAD_BLOCK KV heads.
tokenblock  Experimental, not in any PR: one program per TOKEN_BLOCK tokens and
            HEAD_BLOCK heads. NHD only. Tests whether low KV-head counts per GPU
            (Ergo TP8 has 1) gain from blocking tokens where head blocking cannot.

The kernel bodies of `baseline` and `headblock` are copied from vLLM unchanged, so
timings compare the code that would ship. Each variant is also built with the
`do_not_specialize` list of vllm#68116 (`dns=True`), because that PR changes how
the compiler may treat the same kernel.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

# vllm#68116 @ 2026-11-17.
DNS_68116 = (
    "num_heads",
    "head_size",
    "x",
    "max_block_num",
    "k_cache_stride0",
    "k_cache_stride1",
    "k_cache_stride2",
    "v_cache_stride0",
    "v_cache_stride1",
    "v_cache_stride2",
)

# Only the integers that vary between calls of one layer: the block-table width,
# and the token count once it is a kernel argument (tokenblock).
DNS_MIN = ("max_block_num", "total_tokens")

# vllm#69379 defaults.
PR69379_ELEMENTS_PER_PROGRAM = 2048
PR69379_SHUFFLE_GROUPS_PER_PROGRAM = 32


def _baseline(
    key_cache_ptr,
    value_cache_ptr,
    key_ptr,
    value_ptr,
    block_table_ptr,
    cu_seqlens_kv_ptr,
    token_to_batch_ptr,
    seq_start_ptr,
    k_scale_ptr,
    v_scale_ptr,
    num_heads,
    head_size,
    x,
    max_block_num,
    k_cache_stride0,
    k_cache_stride1,
    k_cache_stride2,
    v_cache_stride0,
    v_cache_stride1,
    v_cache_stride2,
    DEQUANT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_FORMAT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    key_ptr_offset = key_ptr + token_id * head_size * num_heads + head_id * head_size
    value_ptr_offset = (
        value_ptr + token_id * head_size * num_heads + head_id * head_size
    )
    batch_idx = tl.load(token_to_batch_ptr + token_id)
    batch_start = tl.load(seq_start_ptr + batch_idx)
    token_start = tl.load(cu_seqlens_kv_ptr + batch_idx)
    batch_offset = token_id - token_start + batch_start
    block_offset = batch_offset // PAGE_SIZE
    block_id = tl.load(block_table_ptr + max_block_num * batch_idx + block_offset).to(
        tl.int64
    )
    slot_id = batch_offset % PAGE_SIZE

    if CACHE_FORMAT == "NHD":
        key_cache_ptr_offset = (
            key_cache_ptr
            + block_id * k_cache_stride0
            + slot_id * k_cache_stride1
            + head_id * k_cache_stride2
        )
        value_cache_ptr_offset = (
            value_cache_ptr
            + block_id * v_cache_stride0
            + slot_id * v_cache_stride1
            + head_id * v_cache_stride2
        )
        k_reg = tl.load(key_cache_ptr_offset + col_offsets)
        v_reg = tl.load(value_cache_ptr_offset + col_offsets)
        if DEQUANT:
            k_scale = tl.load(k_scale_ptr)
            v_scale = tl.load(v_scale_ptr)
            k_reg = (k_reg.to(tl.float32) * k_scale).to(key_ptr_offset.dtype.element_ty)
            v_reg = (v_reg.to(tl.float32) * v_scale).to(
                value_ptr_offset.dtype.element_ty
            )
        tl.store(key_ptr_offset + col_offsets, k_reg)
        tl.store(value_ptr_offset + col_offsets, v_reg)

    elif CACHE_FORMAT == "SHUFFLE":
        key_cache_ptr_offset = (
            key_cache_ptr
            + block_id * k_cache_stride0
            + head_id * head_size * PAGE_SIZE
            + slot_id * x
        )
        value_cache_ptr_offset = (
            value_cache_ptr
            + block_id * v_cache_stride0
            + head_id * head_size * PAGE_SIZE
            + (slot_id // x) * head_size * x
            + slot_id % x
        )
        k_reg_offset = col_offsets // x * PAGE_SIZE * x + col_offsets % x
        v_reg_offset = col_offsets * x
        k_reg = tl.load(key_cache_ptr_offset + k_reg_offset)
        v_reg = tl.load(value_cache_ptr_offset + v_reg_offset)
        if DEQUANT:
            k_scale = tl.load(k_scale_ptr)
            v_scale = tl.load(v_scale_ptr)
            k_reg = k_reg.to(tl.float32) * k_scale
            v_reg = v_reg.to(tl.float32) * v_scale
        tl.store(key_ptr_offset + col_offsets, k_reg)
        tl.store(value_ptr_offset + col_offsets, v_reg)


def _headblock(
    key_cache_ptr,
    value_cache_ptr,
    key_ptr,
    value_ptr,
    block_table_ptr,
    cu_seqlens_kv_ptr,
    token_to_batch_ptr,
    seq_start_ptr,
    k_scale_ptr,
    v_scale_ptr,
    num_heads,
    head_size,
    x,
    max_block_num,
    k_cache_stride0,
    k_cache_stride1,
    k_cache_stride2,
    v_cache_stride0,
    v_cache_stride1,
    v_cache_stride2,
    DEQUANT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    CACHE_FORMAT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)[:, None]
    col_offsets = tl.arange(0, BLOCK_SIZE)[None, :]
    head_mask = tl.broadcast_to(head_id < num_heads, (HEAD_BLOCK, BLOCK_SIZE))

    dst_offset = (
        token_id.to(tl.int64) * head_size * num_heads
        + head_id * head_size
        + col_offsets
    )
    batch_idx = tl.load(token_to_batch_ptr + token_id)
    batch_start = tl.load(seq_start_ptr + batch_idx)
    token_start = tl.load(cu_seqlens_kv_ptr + batch_idx)
    batch_offset = token_id - token_start + batch_start
    block_offset = batch_offset // PAGE_SIZE
    block_id = tl.load(block_table_ptr + max_block_num * batch_idx + block_offset).to(
        tl.int64
    )
    slot_id = batch_offset % PAGE_SIZE

    if CACHE_FORMAT == "NHD":
        key_cache_ptr_offset = (
            key_cache_ptr
            + block_id * k_cache_stride0
            + slot_id * k_cache_stride1
            + head_id * k_cache_stride2
        )
        value_cache_ptr_offset = (
            value_cache_ptr
            + block_id * v_cache_stride0
            + slot_id * v_cache_stride1
            + head_id * v_cache_stride2
        )
        k_reg = tl.load(key_cache_ptr_offset + col_offsets, mask=head_mask)
        v_reg = tl.load(value_cache_ptr_offset + col_offsets, mask=head_mask)
        if DEQUANT:
            k_scale = tl.load(k_scale_ptr)
            v_scale = tl.load(v_scale_ptr)
            k_reg = (k_reg.to(tl.float32) * k_scale).to(key_ptr.dtype.element_ty)
            v_reg = (v_reg.to(tl.float32) * v_scale).to(value_ptr.dtype.element_ty)
        tl.store(key_ptr + dst_offset, k_reg, mask=head_mask)
        tl.store(value_ptr + dst_offset, v_reg, mask=head_mask)

    elif CACHE_FORMAT == "SHUFFLE":
        key_cache_ptr_offset = (
            key_cache_ptr
            + block_id * k_cache_stride0
            + head_id * head_size * PAGE_SIZE
            + slot_id * x
        )
        value_cache_ptr_offset = (
            value_cache_ptr
            + block_id * v_cache_stride0
            + head_id * head_size * PAGE_SIZE
            + (slot_id // x) * head_size * x
            + slot_id % x
        )
        k_reg_offset = col_offsets // x * PAGE_SIZE * x + col_offsets % x
        v_reg_offset = col_offsets * x
        k_reg = tl.load(key_cache_ptr_offset + k_reg_offset, mask=head_mask)
        v_reg = tl.load(value_cache_ptr_offset + v_reg_offset, mask=head_mask)
        if DEQUANT:
            k_scale = tl.load(k_scale_ptr)
            v_scale = tl.load(v_scale_ptr)
            k_reg = k_reg.to(tl.float32) * k_scale
            v_reg = v_reg.to(tl.float32) * v_scale
        tl.store(key_ptr + dst_offset, k_reg, mask=head_mask)
        tl.store(value_ptr + dst_offset, v_reg, mask=head_mask)


def _tokenblock(
    key_cache_ptr,
    value_cache_ptr,
    key_ptr,
    value_ptr,
    block_table_ptr,
    cu_seqlens_kv_ptr,
    token_to_batch_ptr,
    seq_start_ptr,
    k_scale_ptr,
    v_scale_ptr,
    total_tokens,
    num_heads,
    head_size,
    max_block_num,
    k_cache_stride0,
    k_cache_stride1,
    k_cache_stride2,
    v_cache_stride0,
    v_cache_stride1,
    v_cache_stride2,
    DEQUANT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
):
    # Tile [TOKEN_BLOCK, HEAD_BLOCK, BLOCK_SIZE]; one block-table lookup per token.
    tok = tl.program_id(0) * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    tok_mask = tok < total_tokens
    head = tl.program_id(1) * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    col = tl.arange(0, BLOCK_SIZE)

    batch_idx = tl.load(token_to_batch_ptr + tok, mask=tok_mask, other=0)
    batch_start = tl.load(seq_start_ptr + batch_idx, mask=tok_mask, other=0)
    token_start = tl.load(cu_seqlens_kv_ptr + batch_idx, mask=tok_mask, other=0)
    pos = tok - token_start + batch_start
    block_id = tl.load(
        block_table_ptr + max_block_num * batch_idx + pos // PAGE_SIZE,
        mask=tok_mask,
        other=0,
    ).to(tl.int64)
    slot = pos % PAGE_SIZE

    t3 = block_id[:, None, None]
    s3 = slot[:, None, None]
    h3 = head[None, :, None]
    c3 = col[None, None, :]
    mask = (
        tok_mask[:, None, None] & (head < num_heads)[None, :, None] & (c3 < BLOCK_SIZE)
    )

    src_k = t3 * k_cache_stride0 + s3 * k_cache_stride1 + h3 * k_cache_stride2 + c3
    src_v = t3 * v_cache_stride0 + s3 * v_cache_stride1 + h3 * v_cache_stride2 + c3
    dst = tok.to(tl.int64)[:, None, None] * head_size * num_heads + h3 * head_size + c3

    k_reg = tl.load(key_cache_ptr + src_k, mask=mask)
    v_reg = tl.load(value_cache_ptr + src_v, mask=mask)
    if DEQUANT:
        k_scale = tl.load(k_scale_ptr)
        v_scale = tl.load(v_scale_ptr)
        k_reg = (k_reg.to(tl.float32) * k_scale).to(key_ptr.dtype.element_ty)
        v_reg = (v_reg.to(tl.float32) * v_scale).to(value_ptr.dtype.element_ty)
    tl.store(key_ptr + dst, k_reg, mask=mask)
    tl.store(value_ptr + dst, v_reg, mask=mask)


_SOURCES = {"baseline": _baseline, "headblock": _headblock, "tokenblock": _tokenblock}
VARIANTS = tuple(_SOURCES)


DNS_MODES = (False, True, "min")  # none, vllm#68116's list, DNS_MIN


def _build(fn, dns):
    if not dns:
        return triton.jit(fn)
    names = DNS_MIN if dns == "min" else DNS_68116
    params = inspect.signature(fn).parameters
    return triton.jit(do_not_specialize=[n for n in names if n in params])(fn)


KERNELS = {(name, dns): _build(fn, dns) for name, fn in _SOURCES.items() for dns in DNS_MODES}


def head_block_for_cap(num_heads: int, head_dim: int, max_elements: int) -> int:
    """vllm#69379's rule: the largest power of two of heads that fits the cap."""
    fit = max(1, max_elements // head_dim)
    return min(triton.next_power_of_2(num_heads), triton.next_power_of_2(fit + 1) // 2)


def pr69379_head_block(num_heads: int, head_dim: int, layout: str, elem_bytes: int) -> int:
    x = 16 // elem_bytes
    cap = (
        PR69379_ELEMENTS_PER_PROGRAM
        if layout != "SHUFFLE"
        else PR69379_SHUFFLE_GROUPS_PER_PROGRAM * x
    )
    return head_block_for_cap(num_heads, head_dim, cap)


@dataclass(frozen=True)
class LaunchConfig:
    variant: str
    dns: bool | str = False  # False, True (vllm#68116's list) or "min" (DNS_MIN)
    head_block: int = 1
    token_block: int = 1
    num_warps: int = 4  # Triton's default on ROCm and CUDA

    def label(self) -> str:
        parts = [self.variant]
        if self.variant != "baseline":
            parts.append(f"hb{self.head_block}")
        if self.variant == "tokenblock":
            parts.append(f"tb{self.token_block}")
        parts.append(f"w{self.num_warps}")
        if self.dns == "min":
            parts.append("dnsmin")
        elif self.dns:
            parts.append("dns")
        return "-".join(parts)


def gather(
    cfg: LaunchConfig,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_tables: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    token_to_batch: torch.Tensor,
    seq_starts: torch.Tensor,
    dequant: bool,
    kv_cache_layout: str,
    total_tokens: int,
) -> None:
    """Same contract as vLLM's `cp_mha_gather_cache`, with an explicit launch config."""
    head_dim = key.shape[2]
    x = 16 // key_cache.element_size()
    page_size = key_cache.shape[1]
    num_heads = key_cache.shape[2]
    ks = key_cache.stride()
    vs = value_cache.stride()
    kernel = KERNELS[(cfg.variant, cfg.dns)]
    common = (key_cache, value_cache, key, value, block_tables, cu_seqlens_kv)
    common += (token_to_batch, seq_starts, k_scales, v_scales)
    strides = (ks[0], ks[1], ks[2], vs[0], vs[1], vs[2])

    if cfg.variant == "baseline":
        kernel[(total_tokens, num_heads)](
            *common, num_heads, head_dim, x, block_tables.size(1), *strides,
            DEQUANT=dequant, PAGE_SIZE=page_size, CACHE_FORMAT=kv_cache_layout,
            BLOCK_SIZE=head_dim, num_warps=cfg.num_warps,
        )  # fmt: skip
    elif cfg.variant == "headblock":
        grid = (total_tokens, triton.cdiv(num_heads, cfg.head_block))
        kernel[grid](
            *common, num_heads, head_dim, x, block_tables.size(1), *strides,
            DEQUANT=dequant, PAGE_SIZE=page_size, CACHE_FORMAT=kv_cache_layout,
            BLOCK_SIZE=head_dim, HEAD_BLOCK=cfg.head_block, num_warps=cfg.num_warps,
        )  # fmt: skip
    elif cfg.variant == "tokenblock":
        if kv_cache_layout != "NHD":
            raise ValueError("tokenblock supports the NHD layout only")
        grid = (
            triton.cdiv(total_tokens, cfg.token_block),
            triton.cdiv(num_heads, cfg.head_block),
        )
        kernel[grid](
            *common, total_tokens, num_heads, head_dim, block_tables.size(1), *strides,
            DEQUANT=dequant, PAGE_SIZE=page_size, BLOCK_SIZE=head_dim,
            HEAD_BLOCK=cfg.head_block, TOKEN_BLOCK=cfg.token_block,
            num_warps=cfg.num_warps,
        )  # fmt: skip
    else:
        raise ValueError(f"unknown variant {cfg.variant!r}")
