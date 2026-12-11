#!/usr/bin/env bash
# Cold start: which Triton kernels a fresh Ergo server compiles after it reports
# ready, and what the first requests pay for it.
#
#   ./cold_start_compiles.sh <image> <out-dir>
#
# Starts serve.sh with an empty Triton cache, then sends short-prompt traffic:
#   p0 one request; p1 16 x 1k/100 at c4 (the first requests after ready);
#   p2 128 x 1k/100 at c64; p3 the same prompts again (prefix-cache hits);
#   p4 256 x 1k/300 at c128 (decode above the default capture size); p6 4 x 60k/32 at c4.
# Every rank shares the cache directory, so each new `<kernel>.json` is one variant
# compiled after ready (on every rank).
# env: as serve.sh, plus TOKENIZER (default Amazon-FMR/Ergo; a snapshot path also works).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
image=${1:?image} out=${2:?out dir}
mkdir -p "$out" && out=$(cd "$out" && pwd)
port=${PORT:-8000}
export TRITON_CACHE=${TRITON_CACHE:-$out/triton-cache}
name=$("$here/serve.sh" "$image" "$out")
touch "$out/ready.marker"

bench() {  # phase isl osl conc n seed
  docker exec "$name" vllm bench serve --backend vllm --base-url "http://localhost:$port" \
    --model Amazon-FMR/Ergo --tokenizer "${TOKENIZER:-Amazon-FMR/Ergo}" \
    --dataset-name random --random-input-len "$2" --random-output-len "$3" --random-range-ratio 0 \
    --ignore-eos --num-warmups 0 --max-concurrency "$4" --num-prompts "$5" --seed "$6" \
    --percentile-metrics ttft,itl --metric-percentiles 50,99 \
    --save-result --result-dir /out --result-filename "$1.json" > "$out/$1.log" 2>&1
}
curl -s "localhost:$port/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"Amazon-FMR/Ergo","prompt":"Summarize the history of the transistor in three sentences.","max_tokens":64}' > "$out/p0.json"
bench p1 1024 100 4 16 101
bench p2 1024 100 64 128 102
bench p3 1024 100 64 128 102
bench p4 1024 300 128 256 103
bench p6 60000 32 4 4 105
sleep 10
docker rm -f "$name" >/dev/null

{
  echo "image: $image"
  echo "launch -> ready: see server.log; JIT warmup and capture lines:"
  grep -E "JIT kernel warmup finished|Graph capturing finished" "$out/server.log" | sed 's/^/  /' || true
  echo "Triton variants compiled after ready (per rank):"
  find "$TRITON_CACHE" -newer "$out/ready.marker" -name '*.json' ! -name '__grp__*' -printf '%f\n' \
    | sed 's/\.json$//' | sort | uniq -c | sed 's/^/  /'
  echo "  total: $(find "$TRITON_CACHE" -newer "$out/ready.marker" -name '*.json' ! -name '__grp__*' | wc -l)"
  python3 - "$out" <<'EOF'
import json, sys
d = sys.argv[1]
for p in ("p1", "p2", "p3", "p4", "p6"):
    r = json.load(open(f"{d}/{p}.json"))
    print(f"{p}: TTFT p50 {r['median_ttft_ms']:.0f} ms, p99 {r['p99_ttft_ms']:.0f} ms, "
          f"mean {r['mean_ttft_ms']:.0f} ms")
EOF
} | tee "$out/summary.txt"
