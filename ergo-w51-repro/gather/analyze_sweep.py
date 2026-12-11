#!/usr/bin/env python3
"""Regret tables for `cp_mha_gather_cache` launch policies from bench_gather.py output.

Regret of a policy on a case = its median time / the fastest correct config measured
for that case. A default is justified on a (GPU arch, Triton) cell when its max
regret and geomean regret stay under the thresholds over every case in the cell.

  python analyze_sweep.py ../results/sweep.jsonl --mode cold > ../results/sweep.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

PR_ELEMENTS = 2048
PR_SHUFFLE_GROUPS = 32
NHD_CAPS = [128, 256, 512, 1024, 2048, 4096, 8192]
SHUFFLE_GROUPS = [4, 8, 16, 32, 64, 128]
ELEMENT_TARGETS = [256, 512, 1024, 2048, 4096, 8192]


def np2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def pow2_floor(n: int) -> int:
    return 1 << (max(1, n).bit_length() - 1)


def head_block_for_cap(h: int, d: int, cap: int) -> int:
    return min(np2(h), np2(max(1, cap // d) + 1) // 2)


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def load(path: str, mode: str):
    """{cell: {case: {cfg: median us}}}; repeated rows (runs) are averaged geometrically."""
    samples: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for cell, case, cfg, t in _rows(path, mode):
        samples[cell][case][cfg].append(t)
    return {
        cell: {case: {cfg: geomean(ts) for cfg, ts in cfgs.items()} for case, cfgs in cases.items()}
        for cell, cases in samples.items()
    }


def load_many(paths, mode: str):
    """Like load() over several files, averaging a config measured in more than one."""
    samples: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in paths:
        for cell, case, cfg, t in _rows(path, mode):
            samples[cell][case][cfg].append(t)
    return {
        cell: {case: {cfg: geomean(ts) for cfg, ts in cfgs.items()} for case, cfgs in cases.items()}
        for cell, cases in samples.items()
    }


def _rows(path: str, mode: str):
    for line in open(path):
        r = json.loads(line)
        if not r.get("correct") or mode not in r:
            continue
        env, c, g = r["env"], r["case"], r["cfg"]
        cell = (env["arch"], env["triton"], env.get("hip"))
        case = (
            c["num_heads"], c["head_dim"], c["kv_dtype"], c["layout"],
            c["total_tokens"], c["num_requests"], c["page_size"], c["seq_start"],
        )  # fmt: skip
        cfg = (g["variant"], g["dns"], g["head_block"], g["token_block"], g["num_warps"])
        yield cell, case, cfg, r[mode]["median_us"]


def policy_cfg(name: str, case: tuple, **kw):
    h, d, dt, layout = case[:4]
    shuffle = layout == "shuffle"
    elem = 1 if dt == "fp8" else 2
    x = 16 // elem
    if name == "main":
        return ("baseline", False, 1, 1, 4)
    if name == "main+68116":
        return ("baseline", True, 1, 1, 4)
    if name in ("pr69379", "pr69379+68116"):
        cap = PR_SHUFFLE_GROUPS * x if shuffle else PR_ELEMENTS
        return ("headblock", name.endswith("68116"), head_block_for_cap(h, d, cap), 1, 4)
    if name in ("rule", "rule+dnsmin"):
        # The proposed launch rule (bench/launch_rule.py, the vLLM patch).
        e = 512 if shuffle else 2048
        hb = min(np2(h), pow2_floor(max(1, e // d)))
        w = min(8, max(1, np2(-(-hb * d * elem // (256 if shuffle else 512)))))
        return ("headblock", "min" if name.endswith("dnsmin") else False, hb, 1, w)
    if name == "cap":
        cap = kw["groups"] * x if shuffle else kw["cap"]
        return ("headblock", False, head_block_for_cap(h, d, cap), 1, kw.get("warps", 4))
    if name == "elements":
        # One rule for every geometry: fill E elements with heads first, then tokens.
        e, w = kw["elements"], kw["warps"]
        hb = min(np2(h), pow2_floor(max(1, e // d)))
        tb = 1 if shuffle else pow2_floor(max(1, e // (hb * d)))
        if tb == 1:
            return ("headblock", False, hb, 1, w)
        return ("tokenblock", False, hb, tb, w)
    raise ValueError(name)


def oracle(cfgs: dict, variant: str | None = None) -> float | None:
    ts = [t for cfg, t in cfgs.items() if variant is None or cfg[0] == variant]
    return min(ts) if ts else None


def summarize(cases: dict, pick) -> dict:
    regrets, speedups, worst = [], [], (0.0, None)
    for case, cfgs in cases.items():
        cfg = pick(case)
        if cfg is None or cfg not in cfgs:
            continue
        t = cfgs[cfg]
        best = oracle(cfgs)
        base = cfgs.get(("baseline", False, 1, 1, 4))
        regrets.append(t / best)
        if base:
            speedups.append(base / t)
        if t / best > worst[0]:
            worst = (t / best, case)
    return {
        "n": len(regrets),
        "geo_regret": geomean(regrets),
        "max_regret": max(regrets) if regrets else float("nan"),
        "geo_speedup_vs_main": geomean(speedups),
        "worst": worst[1],
    }


def fmt_case(case) -> str:
    if case is None:
        return "-"
    h, d, dt, lay, t, r = case[:6]
    return f"{h}x{d} {dt} {lay} T={t} R={r}"


def row(name: str, s: dict) -> str:
    return (
        f"| {name} | {s['n']} | {s['geo_speedup_vs_main']:.3f} | {s['geo_regret']:.3f} "
        f"| {s['max_regret']:.3f} | {fmt_case(s['worst'])} |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--mode", default="cold", choices=["cold", "warm"])
    p.add_argument("--max-regret", type=float, default=1.05)
    p.add_argument("--geo-regret", type=float, default=1.02)
    args = p.parse_args()

    cells: dict = defaultdict(lambda: defaultdict(dict))
    for cell, cases in load_many(args.jsonl, args.mode).items():
        cells[cell].update(cases)

    hdr = "| Policy | Cases | Geomean speedup vs main | Geomean regret | Max regret | Worst case |\n|---|---:|---:|---:|---:|---|"
    for cell, cases in sorted(cells.items()):
        arch, triton_v, hip = cell
        print(f"## {arch}, Triton {triton_v}, HIP {hip} ({args.mode}, {len(cases)} cases)\n")
        print(hdr)
        for name in ("main", "main+68116", "pr69379", "pr69379+68116", "rule", "rule+dnsmin"):
            print(row(name, summarize(cases, lambda c, n=name: policy_cfg(n, c))))
        for variant in ("headblock", "tokenblock"):
            s = summarize(cases, lambda c, v=variant: min(
                ((t, cfg) for cfg, t in cases[c].items() if cfg[0] == v),
                default=(None, None), key=lambda tc: tc[0],
            )[1])
            print(row(f"oracle {variant}", s))
        print()

        print("### The NHD cap and the SHUFFLE group count, num_warps 4\n")
        print("| Constant | Cases | Geomean speedup vs main | Geomean regret | Max regret | Worst case |\n|---|---:|---:|---:|---:|---|")
        nhd = {c: v for c, v in cases.items() if c[3] != "shuffle"}
        shf = {c: v for c, v in cases.items() if c[3] == "shuffle"}
        for cap in NHD_CAPS:
            mark = " (PR)" if cap == PR_ELEMENTS else ""
            print(row(f"NHD cap {cap}{mark}", summarize(nhd, lambda c, k=cap: policy_cfg("cap", c, cap=k, groups=0))))
        for g in SHUFFLE_GROUPS:
            mark = " (PR)" if g == PR_SHUFFLE_GROUPS else ""
            print(row(f"SHUFFLE groups {g}{mark}", summarize(shf, lambda c, k=g: policy_cfg("cap", c, cap=0, groups=k))))
        print()

        print("### Best single rule: E elements per program (heads first, then tokens) x num_warps\n")
        ranked = []
        for e in ELEMENT_TARGETS:
            for w in (1, 2, 4, 8):
                s = summarize(cases, lambda c, e=e, w=w: policy_cfg("elements", c, elements=e, warps=w))
                if s["n"]:
                    ranked.append((s["max_regret"], s["geo_regret"], e, w, s))
        # Rules whose config was not measured on some case rank after full coverage.
        ranked.sort(key=lambda r: (r[4]["n"] < len(cases), r[0], r[1]))
        print(hdr)
        for mr, gr, e, w, s in ranked[:10]:
            if s["n"] < len(cases):
                ok = "partial"
            else:
                ok = "pass" if mr <= args.max_regret and gr <= args.geo_regret else "fail"
            print(row(f"E={e}, warps={w} [{ok}]", s))
        print()

        print("### Per geometry, largest token count, one request\n")
        print("| Geometry | main µs | PR µs | PR speedup | Best µs | Best config |\n|---|---:|---:|---:|---:|---|")
        largest = defaultdict(lambda: None)
        for c in cases:
            if c[5] != 1:
                continue
            k = c[:4]
            if largest[k] is None or c[4] > largest[k][4]:
                largest[k] = c
        for k, c in sorted(largest.items()):
            cfgs = cases[c]
            base = cfgs.get(("baseline", False, 1, 1, 4))
            pr = cfgs.get(policy_cfg("pr69379", c))
            best_cfg, best = min(cfgs.items(), key=lambda kv: kv[1])
            v, dns, hb, tb, w = best_cfg
            label = f"{v} hb{hb} tb{tb} w{w}{' dns' if dns else ''}"
            sp = f"{base / pr:.2f}" if base and pr else "-"
            print(
                f"| {fmt_case(c)} | {base or float('nan'):.1f} | {pr or float('nan'):.1f} "
                f"| {sp} | {best:.1f} | {label} |"
            )
        print()


if __name__ == "__main__":
    main()
