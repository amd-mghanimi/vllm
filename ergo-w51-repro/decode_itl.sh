#!/usr/bin/env bash
# Decode step time vs concurrency: median inter-token latency (one decode iteration,
# independent of acceptance length) and output throughput, fixed 1k/1k requests so
# the decode batch holds the target concurrency.
#
#   ./decode_itl.sh <image> <out-dir> [concurrencies (default "4 64 128 256")]
#
# env: as serve.sh (COMPILATION_CONFIG selects the capture sizes), TOKENIZER.
# Uses a warm Triton cache (TRITON_CACHE, default <out-dir>/../triton-cache-warm) so
# that compiles don't land in the measurements.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
image=${1:?image} out=${2:?out dir} concs=${3:-"4 64 128 256"}
mkdir -p "$out" && out=$(cd "$out" && pwd)
port=${PORT:-8000}
warm=${TRITON_CACHE:-$out/../triton-cache-warm}
mkdir -p "$warm"
# serve.sh empties TRITON_CACHE; keep a persistent copy across arms instead.
export TRITON_CACHE=$out/triton-cache
mkdir -p "$TRITON_CACHE" && cp -a "$warm/." "$TRITON_CACHE/" 2>/dev/null || true
name=$("$here/serve.sh" "$image" "$out")
grep -E "max_decode_cudagraph_capture|cudagraph_capture_sizes|Graph capturing finished|KV cache" "$out/server.log" | head -8 > "$out/capture.txt" || true
for c in $concs; do
  n=$(( c * 4 )); (( n < 16 )) && n=16
  docker exec "$name" vllm bench serve --backend vllm --base-url "http://localhost:$port" \
    --model Amazon-FMR/Ergo --tokenizer "${TOKENIZER:-Amazon-FMR/Ergo}" \
    --dataset-name random --random-input-len 1024 --random-output-len 1024 --random-range-ratio 0 \
    --ignore-eos --num-warmups "$c" --max-concurrency "$c" --num-prompts "$n" --seed 5678 \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,99 \
    --save-result --result-dir /out --result-filename "c$c.json" > "$out/c$c.log" 2>&1
done
docker rm -f "$name" >/dev/null
cp -a "$TRITON_CACHE/." "$warm/" 2>/dev/null || true
{
  echo "image: $image  compilation_config: ${COMPILATION_CONFIG:-default}"
  sed 's/^/  /' "$out/capture.txt"
  python3 - "$out" $concs <<'EOF'
import json, sys
d, concs = sys.argv[1], sys.argv[2:]
for c in concs:
    r = json.load(open(f"{d}/c{c}.json"))
    print(f"c{c}: median ITL {r['median_itl_ms']:.2f} ms, "
          f"output {r['output_throughput']:.0f} tok/s")
EOF
} | tee "$out/summary.txt"
