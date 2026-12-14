"""Does the AITER unified_attention warmup cover off-grid serving batches?

usage: python ua_coverage.py <case> <warmup 0/1> <out.json>
       (normally through ua_coverage.sh, which sets up the image)
env:   NUM_BATCHES (default 400 of each kind), SEED (default 0)

Builds one attention layer and its metadata builder, which registers the
warmup. Binds a >2 GiB KV cache, as in serving, and runs the warmup registry.
Then launches random batches through `impl.causal_attention` for real and
records every Triton compile with Triton's post-compile hook.

Random batches:
- decode: one query length from {1, k, k+1}, 1..MAX_NUM_SEQS requests, and a
  log-uniform context per request up to MAX_MODEL_LEN;
- mixed (ROCM_AITER_UNIFIED_ATTN only): 1-4 prefill chunks of random length
  and decodes, within the token budget, in random order.
The speculative length k comes from the case: the script patches
`max_decode_query_len` instead of building a speculative config.
"""

import json
import math
import os
import random
import sys
import time

import torch
import triton

CASES = {
    # backend, heads, kv heads, head size, kv dtype, window, sinks, decode q
    "fa_ergo_full_fp8_k8": ("fa", 8, 1, 128, "fp8", None, False, 9),
    "fa_ergo_swa_bf16_k8": ("fa", 8, 1, 128, "auto", 1024, False, 9),
    "fa_swa_sinks_hd64": ("fa", 8, 1, 64, "auto", 128, True, 1),
    "ua_full_bf16": ("ua", 8, 1, 128, "auto", None, False, 1),
    "ua_swa_fp8_k3": ("ua", 8, 1, 128, "fp8", 1024, False, 4),
}
MAX_NUM_SEQS = 256
MAX_MODEL_LEN = 32768
BUDGET = 8192
PAGE = 16
NUM_DECODE_BATCHES = int(os.environ.get("NUM_BATCHES", 400))
NUM_MIXED_BATCHES = NUM_DECODE_BATCHES
SEED = int(os.environ.get("SEED", 0))

case, warm, out_path = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
backend, H, KV, D, kv_dtype, window, use_sinks, max_q = CASES[case]

compiles = []
phase = {"name": "setup", "batch": None}


def hook(*args, **kwargs):
    fn = kwargs.get("fn")
    compiles.append(
        {
            "kernel": getattr(fn, "name", repr(fn)),
            "phase": phase["name"],
            "batch": phase["batch"],
            "warmup": kwargs.get("is_manual_warmup"),
        }
    )
    return False


triton.knobs.runtime.jit_post_compile_hook = hook

from tests.v1.attention.utils import create_standard_kv_cache_spec, create_vllm_config
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.warmup import rocm_aiter_unified_attn_warmup as uaw
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.platforms import current_platform
from vllm.v1.attention.backends import rocm_aiter_fa, rocm_aiter_unified_attn

for module in (uaw, rocm_aiter_fa):
    module.max_decode_query_len = lambda _config: max_q
_init_threshold = rocm_aiter_fa.AiterFlashAttentionMetadataBuilder._init_reorder_batch_threshold


def _init_reorder_batch_threshold(self, *args, **kwargs):
    _init_threshold(self, *args, **kwargs)
    self.reorder_batch_threshold = max(self.reorder_batch_threshold, max_q)


rocm_aiter_fa.AiterFlashAttentionMetadataBuilder._init_reorder_batch_threshold = (
    _init_reorder_batch_threshold
)

config = create_vllm_config(
    dtype="bfloat16",
    max_model_len=MAX_MODEL_LEN,
    max_num_seqs=MAX_NUM_SEQS,
    max_num_batched_tokens=BUDGET,
    block_size=PAGE,
)
config.kernel_config.enable_jit_warmup = warm
config.cache_config.cache_dtype = kv_dtype
if backend == "fa":
    Backend = rocm_aiter_fa.AiterFlashAttentionBackend
    Builder = rocm_aiter_fa.AiterFlashAttentionMetadataBuilder
else:
    Backend = rocm_aiter_unified_attn.RocmAiterUnifiedAttentionBackend
    Builder = rocm_aiter_unified_attn.RocmAiterUnifiedAttentionMetadataBuilder
device = torch.device("cuda")
sinks = torch.randn(H, dtype=torch.float32, device=device) if use_sinks else None
registry = JitWarmupRegistry(config)
with set_current_vllm_config(config):
    layer = Attention(
        H,
        D,
        D**-0.5,
        KV,
        cache_config=config.cache_config,
        prefix="layer",
        attn_backend=Backend,
        per_layer_sliding_window=window,
        sinks=sinks,
    )
    with registry.activate():
        Builder(create_standard_kv_cache_spec(config), ["layer"], config, device)
layer.to(device)
impl = layer.impl
cache_dtype = current_platform.fp8_dtype() if kv_dtype == "fp8" else torch.bfloat16
elt = torch.finfo(cache_dtype).bits // 8
num_blocks = math.ceil(((2 << 30) + (64 << 20)) / (KV * PAGE * 2 * D * elt))
kv_cache = torch.zeros(num_blocks, KV, PAGE, 2 * D, dtype=cache_dtype, device=device)
layer.kv_cache = kv_cache

ua_warmup_s = [0.0]
_ua_compile = uaw.AITER_UNIFIED_ATTENTION_WARMUP.compile


def _timed_ua_compile(key):
    phase["name"] = "ua-warmup"
    t = time.perf_counter()
    _ua_compile(key)
    torch.accelerator.synchronize()
    ua_warmup_s[0] += time.perf_counter() - t
    phase["name"] = "warmup"


uaw.AITER_UNIFIED_ATTENTION_WARMUP.compile = _timed_ua_compile

phase["name"] = "warmup"
torch.accelerator.synchronize()
t0 = time.perf_counter()
registry.warmup()
torch.accelerator.synchronize()
warmup_s = time.perf_counter() - t0
num_warmup_batches = sum(
    len(list(uaw.warmup_batches(k.decode_query_lens, k.max_num_seqs,
                                k.max_model_len, k.max_num_batched_tokens)))
    for k in uaw.AITER_UNIFIED_ATTENTION_WARMUP._compiled_cache
)

rng = random.Random(SEED)
key_cache, value_cache = impl.attention_kv_views(kv_cache)
q_dtype = (
    current_platform.fp8_dtype()
    if getattr(layer, "query_quant", None) is not None
    else torch.bfloat16
)
decode_lens = sorted({1, max(1, max_q - 1), max_q})


def log_uniform(lo, hi):
    return int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))


def run(query_lens, contexts):
    num_seqs = len(query_lens)
    num_tokens = sum(query_lens)
    cu = torch.tensor([0] + list(_accumulate(query_lens)), dtype=torch.int32,
                      device=device)
    seq_lens = torch.tensor(contexts, dtype=torch.int32, device=device)
    width = math.ceil(MAX_MODEL_LEN / PAGE)
    block_table = torch.randint(0, num_blocks, (num_seqs, width), dtype=torch.int32,
                                device=device)
    query = torch.randn(num_tokens, H, D, dtype=torch.bfloat16, device=device).to(
        q_dtype)
    output = torch.empty(num_tokens, H, D, dtype=torch.bfloat16, device=device)
    impl.causal_attention(layer, query, key_cache, value_cache, output, cu,
                          max(query_lens), seq_lens, max(contexts), block_table)


def _accumulate(xs):
    total = 0
    for x in xs:
        total += x
        yield total


batches = []
for _ in range(NUM_DECODE_BATCHES):
    q = rng.choice(decode_lens)
    n = rng.randint(1, MAX_NUM_SEQS)
    batches.append(("decode", [q] * n,
                    [log_uniform(q, MAX_MODEL_LEN) for _ in range(n)]))
if backend == "ua":
    decode_len = max_q
    for _ in range(NUM_MIXED_BATCHES):
        m = rng.randint(1, 4)
        chunks = [log_uniform(2, BUDGET // m) for _ in range(m)]
        room = min((BUDGET - sum(chunks)) // decode_len, MAX_NUM_SEQS - m)
        d = rng.randint(0, max(0, room))
        query_lens = chunks + [decode_len] * d
        contexts = [min(MAX_MODEL_LEN, c + log_uniform(1, MAX_MODEL_LEN)) for c in chunks]
        contexts += [log_uniform(decode_len, MAX_MODEL_LEN) for _ in range(d)]
        order = list(range(len(query_lens)))
        rng.shuffle(order)
        batches.append(("mixed", [query_lens[i] for i in order],
                        [contexts[i] for i in order]))

phase["name"] = "serve"
t0 = time.perf_counter()
for i, (kind, query_lens, contexts) in enumerate(batches):
    phase["batch"] = {
        "i": i,
        "kind": kind,
        "num_seqs": len(query_lens),
        "num_tokens": sum(query_lens),
        "max_q": max(query_lens),
        "max_k": max(contexts),
    }
    run(query_lens, contexts)
torch.accelerator.synchronize()
serve_s = time.perf_counter() - t0

result = {
    "case": case,
    "warmup_enabled": warm,
    "warmup_s": round(warmup_s, 2),
    "ua_warmup_s": round(ua_warmup_s[0], 2),
    "warmup_keys": len(uaw.AITER_UNIFIED_ATTENTION_WARMUP._compiled_cache),
    "warmup_batches": num_warmup_batches,
    "warmup_compiles": sum(c["phase"] in ("warmup", "ua-warmup") for c in compiles),
    "ua_warmup_compiles": sum(c["phase"] == "ua-warmup" for c in compiles),
    "serve_batches": len(batches),
    "serve_s": round(serve_s, 2),
    "serve_compiles": [c for c in compiles if c["phase"] == "serve"],
    "seed": SEED,
    "aiter": __import__("aiter").__file__,
    "triton": triton.__version__,
}
json.dump(result, open(out_path, "w"), indent=1)
print(json.dumps({k: v if k != "serve_compiles" else len(v)
                  for k, v in result.items()}))
