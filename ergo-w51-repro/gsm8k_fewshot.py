"""GSM8K 5-shot smoke check against the running server (completions API, greedy),
in the style of lm_eval's gsm8k task: 5 train exemplars as "Question: ...\nAnswer: ...",
stop at the next "Question:", exact match on the last number. Runs inside the server
container (reads the cached parquet). Also reports DSpark acceptance over the run from
/metrics, which makes it the real-text acceptance workload for CG3.

  python3 gsm8k_fewshot.py --n 400 --conc 64 --out /results/gsm8k.json
"""

import argparse
import concurrent.futures as cf
import glob
import json
import re
import time
import urllib.request

import pandas as pd

ROOT = "/root/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/*/main/"
URL = "http://localhost:8000"


def num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s or "")
    return m[-1].replace(",", "").rstrip(".") if m else None


def metrics():
    txt = urllib.request.urlopen(URL + "/metrics").read().decode()
    out = {}
    for line in txt.splitlines():
        for key in ("spec_decode_num_accepted_tokens_total", "spec_decode_num_drafts_total"):
            if line.startswith("vllm:" + key + "{"):
                out[key] = out.get(key, 0.0) + float(line.split()[-1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    train = pd.read_parquet(glob.glob(ROOT + "train-*.parquet")[0])
    test = pd.read_parquet(glob.glob(ROOT + "test-*.parquet")[0]).iloc[: a.n]
    shots = "".join(f"Question: {q}\nAnswer: {ans}\n\n" for q, ans in zip(train.question[:5], train.answer[:5]))

    def run(row):
        q, gold = row
        body = {"model": "Amazon-FMR/Ergo", "prompt": shots + f"Question: {q}\nAnswer:", "max_tokens": a.max_tokens,
                "temperature": 0, "stop": ["Question:", "\n\n"]}
        req = urllib.request.Request(URL + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=3600))
        text = d["choices"][0]["text"]
        pred = num(text.split("####")[-1]) if "####" in text else num(text)
        g = gold.split("####")[-1].strip().replace(",", "")
        try:
            ok = pred is not None and float(pred) == float(g)
        except ValueError:
            ok = False
        return ok, d["usage"]["completion_tokens"], text[-200:]

    m0, t0 = metrics(), time.time()
    with cf.ThreadPoolExecutor(a.conc) as ex:
        res = list(ex.map(run, zip(test.question, test.answer)))
    secs, m1 = time.time() - t0, metrics()
    acc_tok = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
    drafts = m1["spec_decode_num_drafts_total"] - m0["spec_decode_num_drafts_total"]
    doc = {"n": a.n, "correct": sum(r[0] for r in res), "acc": sum(r[0] for r in res) / a.n,
           "gen_tokens": sum(r[1] for r in res), "secs": round(secs, 1),
           "mean_acceptance_length": 1 + acc_tok / drafts if drafts else None,
           "samples": [r[2] for r in res[:3]]}
    print(json.dumps({k: v for k, v in doc.items() if k != "samples"}))
    if a.out:
        json.dump(doc, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
