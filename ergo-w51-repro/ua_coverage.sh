#!/bin/bash
# Does vLLM's AITER unified_attention warmup (vllm-project/vllm#74219) cover
# batches that are not on its grid?
#
# usage: ua_coverage.sh <vllm-checkout> [gpu] [out-dir]
#   <vllm-checkout>  the PR branch. Its three changed files go over the image's
#                    vLLM; its tests/ provide create_vllm_config.
#   gpu              HIP device index (default 0).
#   out-dir          JSON and logs (default ./ua-coverage-out).
# env: IMG (image), CASES (ua_coverage.py case names), NUM_BATCHES, SEED.
#
# Each case runs ua_coverage.py twice in a fresh process with an empty Triton
# cache: warmup off, then on. It prints the compiles the random batches caused.
set -euo pipefail
VLLM=$(realpath "$1")
GPU=${2:-0}
OUT=$(realpath -m "${3:-ua-coverage-out}")
HERE=$(dirname "$(realpath "$0")")
IMG=${IMG:-vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8}
CASES=${CASES:-fa_ergo_full_fp8_k8 fa_ergo_swa_bf16_k8 fa_swa_sinks_hd64 ua_full_bf16 ua_swa_fp8_k3}
mkdir -p "$OUT"

docker run --rm --device /dev/kfd --device /dev/dri --group-add video \
  --ipc host --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$GPU" \
  -e NUM_BATCHES="${NUM_BATCHES:-400}" -e SEED="${SEED:-0}" \
  -v "$VLLM":/vllm:ro -v "$HERE":/repro:ro -v "$OUT":/out \
  --entrypoint bash "$IMG" -c "
set -e
SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
for f in vllm/v1/attention/backends/rocm_aiter_fa.py \
         vllm/v1/attention/backends/rocm_aiter_unified_attn.py \
         vllm/model_executor/warmup/rocm_aiter_unified_attn_warmup.py; do
  cp /vllm/\$f \$SP/\$f
done
mkdir -p /tmp/vt && cp -r /vllm/tests /tmp/vt/ && cd /tmp/vt
for c in $CASES; do for w in 0 1; do
  TRITON_CACHE_DIR=/tmp/tc-\$c-\$w PYTHONPATH=/tmp/vt \
    python3 /repro/ua_coverage.py \$c \$w /out/\$c.warm\$w.json > /out/\$c.warm\$w.log 2>&1 \
    || echo \"\$c warmup=\$w failed, see /out/\$c.warm\$w.log\"
done; done
python3 - <<'PY'
import glob, json
print(f\"{'case':24} {'batches':>7} {'compiles: no warmup':>20} {'warmup':>7} {'warmup variants':>16} {'warmup s':>9}\")
for path in sorted(glob.glob('/out/*.warm1.json')):
    on = json.load(open(path))
    off = json.load(open(path.replace('warm1', 'warm0')))
    print(f\"{on['case']:24} {on['serve_batches']:>7} {len(off['serve_compiles']):>20} \"
          f\"{len(on['serve_compiles']):>7} {on['ua_warmup_compiles']:>16} {on['ua_warmup_s']:>9}\")
PY
"
