# Reproducers for the `ergo-w51/*` draft PRs

Not a PR. Shared harness for the A/B commands in the `ergo-w51/*` PR descriptions.

**Hardware and model.** 8x MI355X (gfx950). `Amazon-FMR/Ergo` and `Amazon-FMR/Ergo-dspark` in a host HF hub cache (`HF_HUB=/path/to/hub`), Ergo at revision `6c3135eb42c8ef2ae46eb693e1a503f57432ff26`.

**Images.** Every arm uses the vLLM ROCm nightly at 2ef14f90f plus vllm#71245 (the ROCm Ergo model): torch 2.14 / HIP 7.16, Triton 3.8.0, AITER 0.1.31.post1, Python 3.14. A PR arm is that image with the PR's `vllm/` diff applied to the installed package. The files these PRs change are identical in the nightly and in the PRs' base (`ergo-w51/base`, vLLM main a7d961e7e), so the diffs apply as is. Two exceptions: `vllm/platforms/rocm.py` differs by unrelated methods and takes the capture-defaults diff at a line offset; `fused_moe/moe_output.py` was refactored on main after the nightly, so the in-place `masked_fill` arm uses `./build.sh diff <tag> cg4-for-image.diff` (the same one-line change against the nightly's file).

```bash
git clone -b ergo-w51/repro https://github.com/amd-mghanimi/vllm.git ergo-w51 && cd ergo-w51
cd ergo-w51-repro
./build.sh base                                                        # ergo-base
./build.sh pr ergo-gather-warmup origin/ergo-w51/base..origin/ergo-w51/gather-warmup  # a PR arm
# an AITER PR arm (AITER is installed in the same site-packages as vLLM):
git clone -b ergo-w51/ua-num-seqs-dns https://github.com/amd-mghanimi/aiter.git ../../aiter-w51
./build.sh aiter ergo-aiter-dns ../../aiter-w51 origin/ergo-w51/base..origin/ergo-w51/ua-num-seqs-dns
```

| Script | What it measures |
|---|---|
| `serve.sh <image> <out>` | starts the Ergo server (TP8+EP8, DSpark K=8, FP8 KV with BF16 sliding-window layers, prefix caching, async scheduling), waits for ready |
| `cold_start_compiles.sh <image> <out>` | empty Triton cache, short-prompt traffic after ready; prints the Triton variants compiled after ready per kernel, and TTFT per phase |
| `decode_itl.sh <image> <out> [concs]` | median ITL (one decode iteration) and output throughput at fixed 1k/1k, warm Triton cache; `COMPILATION_CONFIG` selects capture sizes |
| `gsm8k_fewshot.py` | GSM8K 5-shot accuracy and DSpark acceptance against a running server on port 8000; needs `openai/gsm8k` in the HF cache: `docker cp gsm8k_fewshot.py <name>:/tmp/ && docker exec <name> python3 /tmp/gsm8k_fewshot.py --n 400` |
| `ua_probe.py` | single GPU: AITER `unified_attention` variants over Ergo's decode domain (`--dns-num-seqs` to unspecialize `num_seqs`) |
| `ua_dns_cost.py` | single GPU: kernel time with `num_seqs` specialized vs not, A B A B |
| `router_dns_cost.py` | single GPU: router GEMM kernel time with `M` specialized vs not |
| `gather/bench_gather.py`, `gather/analyze_sweep.py` | single GPU per shard: the gather launch sweep (base's launch, vllm#69379's and the launch rule, every head block x token block x warps; bit-exact checks) and its regret tables |
| `count_graph_copies.py <trace-dir>` | copyBuffer kernels per graph replay in a rank-0 torch-profiler trace (target and drafter graphs), via correlation IDs |
| `graph_memcpy_node_cost.py` | single GPU: cost of one captured D2D copy node, untraced vs as the profiler reports it |

The numbers in the PR descriptions were measured with these server flags and traffic. Post-ready compiles were counted with a Triton post-compile hook; `cold_start_compiles.sh` counts new entries in the shared Triton cache instead, which gives the same per-rank variant count. These scripts were assembled from the ones that produced the numbers and have not yet been run end to end in this form.
