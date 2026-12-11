#!/usr/bin/env bash
# Start one Amazon-FMR/Ergo server (TP8 + EP8, DSpark K=8 drafter on ROCM_AITER_FA,
# FP8 KV with BF16 sliding-window layers) on 8x MI355X, detached, and wait until ready.
#
#   ./serve.sh <image> <out-dir>
#
# env: PORT (8000), HF_HUB (host HF hub cache, required), TRITON_CACHE (host dir;
#      default <out-dir>/triton-cache, emptied first), COMPILATION_CONFIG ('{}'),
#      MAX_MODEL_LEN (65536), EXTRA_ENV ("-e K=V ..."), EXTRA_ARGS (vllm serve flags)
# Writes <out-dir>/server.log and <out-dir>/t_ready (epoch seconds), prints the
# container name.
set -euo pipefail
image=${1:?image} out=${2:?out dir}
mkdir -p "$out"
out=$(cd "$out" && pwd)
port=${PORT:-8000}
cache=${TRITON_CACHE:-$out/triton-cache}
rm -rf "$cache" && mkdir -p "$cache"
name=ergo-ab-$port
rev=6c3135eb42c8ef2ae46eb693e1a503f57432ff26
cc=${COMPILATION_CONFIG:-}
[[ -n "$cc" ]] || cc='{}'
spec='{"method":"dspark","model":"Amazon-FMR/Ergo-dspark","num_speculative_tokens":8,"attention_backend":"ROCM_AITER_FA","draft_sample_method":"probabilistic","rejection_sample_method":"block"}'
docker rm -f "$name" >/dev/null 2>&1 || true
# shellcheck disable=SC2086
docker run -d --name "$name" \
  --device /dev/kfd --device /dev/dri --group-add video --ipc host --network host \
  --security-opt seccomp=unconfined --shm-size 128g \
  -v "${HF_HUB:?set HF_HUB to the host HF hub cache}":/root/.cache/huggingface/hub \
  -v "$cache":/triton-cache -v "$out":/out \
  -e VLLM_ROCM_USE_AITER=1 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e TRITON_CACHE_DIR=/triton-cache \
  ${EXTRA_ENV:-} \
  --entrypoint vllm "$image" serve Amazon-FMR/Ergo --revision "$rev" --tokenizer-revision "$rev" \
  --tensor-parallel-size 8 --enable-expert-parallel --moe-backend aiter \
  --attention-backend ROCM_AITER_FA --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window \
  --max-model-len "${MAX_MODEL_LEN:-65536}" --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --async-scheduling \
  --speculative-config "$spec" --compilation-config "$cc" \
  --host 0.0.0.0 --port "$port" ${EXTRA_ARGS:-} >/dev/null
setsid nohup docker logs -f "$name" > "$out/server.log" 2>&1 < /dev/null &
t0=$(date +%s)
until curl -sf "localhost:$port/health" >/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx "$name" || { echo "server exited; see $out/server.log" >&2; exit 1; }
  sleep 5
done
date +%s > "$out/t_ready"
echo "ready after $(( $(date +%s) - t0 )) s: $name" >&2
echo "$name"
