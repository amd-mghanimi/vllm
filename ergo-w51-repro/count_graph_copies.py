#!/usr/bin/env python3
"""Count `__amd_rocclr_copyBuffer` kernels per CUDA-graph replay in a vLLM torch
profiler trace (one rank). Kernels are tied to their `hipGraphLaunch` through the
profiler's correlation IDs, so eager steps and copies outside the graphs are
excluded. Graphs with more than 1,000 kernels per replay are reported as the
target model's decode graph, smaller ones as the drafter's.

  python count_graph_copies.py <trace-dir-or-file> [...]
"""

import collections
import glob
import gzip
import json
import os
import statistics
import sys


def report(path: str) -> None:
    f = path if os.path.isfile(path) else sorted(glob.glob(f"{path}/*rank0*.pt.trace.json*"))[0]
    ev = json.load(gzip.open(f) if f.endswith(".gz") else open(f))["traceEvents"]
    launches = {e["args"]["correlation"] for e in ev
                if e.get("cat") == "cuda_runtime" and e["name"] == "hipGraphLaunch"}
    per = collections.defaultdict(lambda: [0, 0, 0.0])
    for e in ev:
        if e.get("cat") == "kernel" and e.get("args", {}).get("correlation") in launches:
            p = per[e["args"]["correlation"]]
            p[0] += 1
            if "copyBuffer" in e["name"]:
                p[1] += 1
                p[2] += e.get("dur", 0)
    print(f)
    for label, group in (("target graph", [v for v in per.values() if v[0] > 1000]),
                         ("drafter graph", [v for v in per.values() if v[0] <= 1000])):
        if not group:
            print(f"  {label}: none")
            continue
        print(f"  {label}: {len(group)} replays, kernels/replay {statistics.median(g[0] for g in group):.0f}, "
              f"copyBuffer/replay {statistics.median(g[1] for g in group):.0f} "
              f"(min {min(g[1] for g in group)}, max {max(g[1] for g in group)}), "
              f"copy time/replay {statistics.median(g[2] for g in group):.0f} us (traced)")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
