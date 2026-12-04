#!/usr/bin/env python3
"""quick.py LABEL : limit-only speed test, ~1.5 min.
  single_peak : Basalt 'struct' JSON prompt, temperature 0, natural stop (~7.2K tokens), 2 runs.
                tok/s = generated tokens / decode time (first token -> end), same as basalt-bench.
  c8_peak     : 8 concurrent copies of the struct prompt, 2048 tokens each, 2 rounds. tok/s = total tokens / wall time.
  prefill16k  : cold 16K-token prompt (Basalt prefill body + 4 random ids), 2 runs. tok/s = prompt tokens / TTFT.
Warm-up: one short struct request (256 tokens). Appends one JSON line to results.jsonl."""
import os, random, sys, time
import concurrent.futures as cf
from common import M, Clocks, header, ids, run_item, save, stream

label = sys.argv[1] if len(sys.argv) > 1 else "quick"
res = header("quick", label)
print(f"quick {label} on {res['container']}  free MiB {res['free_mib']}", flush=True)
clk = Clocks()
struct = ids("struct.ids")
pre, body, post = [[int(x) for x in s.split(",")] for s in open(os.path.join(__import__("common").BASALT, "prefill.ids")).read().strip().split("\n")]


def gen_struct(n, seed, ignore_eos=False):
    return stream("/v1/completions", {"model": M, "prompt": struct, "max_tokens": n, "temperature": 0,
                                      "seed": seed, "ignore_eos": ignore_eos})


gen_struct(256, 1)  # warm-up


def single():
    runs = []
    for i in range(2):
        n, tf, te = gen_struct(8192, 1)
        runs.append((n, round(n / (te - tf), 1)))
    return {"tok_s": round(sum(r[1] for r in runs) / 2, 1), "runs": [r[1] for r in runs], "tokens": runs[0][0]}


def c8():
    runs = []
    for k in range(2):
        t = time.time()
        with cf.ThreadPoolExecutor(8) as ex:
            out = list(ex.map(lambda i: gen_struct(2048, 100 + i, True)[0], range(8)))
        runs.append(round(sum(out) / (time.time() - t)))
    return {"tok_s": round(sum(runs) / 2), "runs": runs}


def prefill():
    runs = []
    for i in range(2):
        p = pre + [random.randint(1000, 100000) for _ in range(4)] + (body * 2)[:16384] + post
        _, tf, _ = stream("/v1/completions", {"model": M, "prompt": p, "max_tokens": 1, "temperature": 0})
        runs.append((len(p), round(len(p) / tf)))
    return {"tok_s": round(sum(r[1] for r in runs) / 2), "runs": [r[1] for r in runs], "tokens": runs[0][0]}


run_item("single_peak", single, 2, clk, res)
run_item("c8_peak", c8, 16, clk, res)
run_item("prefill16k", prefill, 2, clk, res)
clk.stop = True
print(f"\n== {label}: single peak {res['single_peak']['tok_s']}  |  8-way peak {res['c8_peak']['tok_s']}  |  "
      f"prefill 16K {res['prefill16k']['tok_s']} tok/s")
save(res)
