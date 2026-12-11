#!/usr/bin/env bash
# Build the images an A/B needs, from a checkout of this fork.
#
#   ./build.sh base                                     -> ergo-base
#   ./build.sh pr <tag> <git-range> [<from-image>]      -> <tag>: <from-image> (default
#       ergo-base) with `git diff <git-range> -- vllm` applied to the installed vLLM.
#   ./build.sh aiter <tag> <aiter-checkout> <git-range> [<from-image>]
#       -> the same for an AITER checkout's `aiter/` diff, applied to the installed AITER.
#   ./build.sh diff <tag> <diff-file> [<from-image>]
#       -> a diff with site-packages-relative paths (e.g. cg4-for-image.diff).
#
# Example: ./build.sh pr ergo-gather-warmup origin/ergo-w51/base..origin/ergo-w51/gather-warmup
# The files these branches change are identical in the nightly in Dockerfile.ergo
# (vLLM, and AITER 0.1.31.post1) and in the branches' bases, so the diffs apply to
# the installed packages. Exception: moe_output.py was refactored on main after the
# nightly; for the in-place masked_fill PR use `diff ... cg4-for-image.diff`.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

build_with_diff() {  # tag from diff-file
  local ctx
  ctx=$(mktemp -d)
  cp "$3" "$ctx/pr.diff"
  [[ -s "$ctx/pr.diff" ]] || { echo "empty diff" >&2; exit 1; }
  cat > "$ctx/Dockerfile" <<EOF
FROM $2
COPY pr.diff /tmp/pr.diff
RUN cd "\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \\
 && git apply -p1 /tmp/pr.diff
EOF
  docker build -t "$1" "$ctx"
  rm -rf "$ctx"
}

case ${1:?base|pr|aiter} in
  base)
    docker build -t ergo-base -f "$here/Dockerfile.ergo" "$here"
    ;;
  pr)
    tag=${2:?tag} range=${3:?git range} from=${4:-ergo-base}
    git -C "$here" diff "$range" -- ':(top)vllm' > "/tmp/$tag.diff"
    build_with_diff "$tag" "$from" "/tmp/$tag.diff"
    ;;
  aiter)
    tag=${2:?tag} repo=${3:?aiter checkout} range=${4:?git range} from=${5:-ergo-base}
    git -C "$repo" diff "$range" -- ':(top)aiter' > "/tmp/$tag.diff"
    build_with_diff "$tag" "$from" "/tmp/$tag.diff"
    ;;
  diff)
    tag=${2:?tag} file=${3:?diff file} from=${4:-ergo-base}
    build_with_diff "$tag" "$from" "$file"
    ;;
  *) echo "usage: $0 base | pr <tag> <range> [<from>] | aiter <tag> <repo> <range> [<from>]" >&2; exit 2 ;;
esac
