"""Cost of one captured device-to-device copy node on this GPU, without the profiler.

Two hipGraphs with `n` repetitions of `route_major_moe_output`'s index build at a
decode shape (tokens x top-k int32): `arange`, `topk_ids < 0`, then the out-of-place
`masked_fill` (clone + fill, as in the image) or the in-place `masked_fill_` (the
patch). Replays are timed with events; the difference per repetition is the cost of
one clone node. Then the same replays under torch.profiler, to show what a trace
reports for those copy kernels.

  python3 graph_memcpy_node_cost.py --tokens 36 --topk 8 --n 63
"""

import argparse
import json

import torch


def build(tokens, topk, n, inplace, topk_ids):
    outs = []
    for _ in range(n):
        idx = torch.arange(tokens * topk, dtype=torch.int32, device="cuda").view(tokens, topk)
        skipped = topk_ids < 0
        if inplace:
            idx.masked_fill_(skipped, -1)
        else:
            idx = idx.masked_fill(skipped, -1)
        outs.append(idx)
    return outs


def time_graph(g, iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / iters  # us per replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=36)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--n", type=int, default=63)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    topk_ids = torch.randint(-1, 256, (a.tokens, a.topk), dtype=torch.int32, device="cuda")
    res = {"args": vars(a)}
    graphs = {}
    for inplace in (False, True):
        build(a.tokens, a.topk, a.n, inplace, topk_ids)  # warm
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            build(a.tokens, a.topk, a.n, inplace, topk_ids)
        graphs[inplace] = g
    for rep in range(3):  # interleave to cancel drift
        for inplace in (False, True):
            res.setdefault("inplace" if inplace else "clone", []).append(time_graph(graphs[inplace], a.iters))
    c, i = min(res["clone"]), min(res["inplace"])
    res["us_per_clone_node_untraced"] = (c - i) / a.n
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            graphs[False].replay()
        torch.cuda.synchronize()
    cps = [ev for ev in prof.events() if "copyBuffer" in ev.name]
    res["copybuffer_traced_mean_us"] = sum(ev.device_time_total for ev in cps) / max(len(cps), 1)
    res["copybuffer_traced_per_replay"] = len(cps) / 10
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
