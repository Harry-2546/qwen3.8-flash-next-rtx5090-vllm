#!/usr/bin/env python3
"""normal.py LABEL : everyday speed test with the two prompts used before, ~1.5 min.
  TCP prompt   = old fastprobe.py (11-21): "...TCP congestion control..." single, 8-way over 16 technical topics.
  story prompt = clktest.py (11-27): "Write a long story about a lighthouse keeper." single, 8-way with seeds.
All: thinking off, temperature 0.6, 1024 tokens with ignore_eos, fixed seeds.
single: 3 runs each, tok/s = tokens / wall time (as in both old scripts).
8-way : 16 requests through 8 threads, 2 rounds each, tok/s = total tokens / wall time.
Warm-up: one TCP request (1024 tokens), discarded. Appends one JSON line to results.jsonl."""
import sys, time
import concurrent.futures as cf
from common import M, Clocks, header, post, run_item, save

label = sys.argv[1] if len(sys.argv) > 1 else "normal"
res = header("normal", label)
print(f"normal {label} on {res['container']}  free MiB {res['free_mib']}", flush=True)
clk = Clocks()

TCP = "Write a detailed, well-structured explanation of %s for a university student."
TOPICS = ["TCP congestion control", "photosynthesis", "the French Revolution", "binary search trees", "how vaccines work",
          "the Roman aqueducts", "quantum entanglement", "compound interest", "plate tectonics", "the history of jazz",
          "garbage collection in Java", "the water cycle", "Byzantine fault tolerance", "black holes", "supply and demand",
          "the immune system"]
STORY = "Write a long story about a lighthouse keeper. (%s)"


def chat(content, seed):
    t = time.time()
    r = post("/v1/chat/completions", {"model": M, "messages": [{"role": "user", "content": content}], "max_tokens": 1024,
                                      "temperature": 0.6, "ignore_eos": True, "seed": seed,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    return r["usage"]["completion_tokens"], time.time() - t


chat(TCP % TOPICS[0], 1)  # warm-up


def single(prompt_of):
    def f():
        runs = []
        for i in range(3):
            n, dt = chat(prompt_of(i), 10 + i)
            runs.append(round(n / dt, 1))
        return {"tok_s": round(sum(runs) / 3, 1), "runs": runs}
    return f


def c8(prompt_of):
    def f():
        runs = []
        for k in range(2):
            t = time.time()
            with cf.ThreadPoolExecutor(8) as ex:
                out = list(ex.map(lambda i: chat(prompt_of(k * 16 + i), 100 + k * 16 + i)[0], range(16)))
            runs.append(round(sum(out) / (time.time() - t)))
        return {"tok_s": round(sum(runs) / 2), "runs": runs}
    return f


run_item("tcp_single", single(lambda i: TCP % TOPICS[0]), 3, clk, res)
run_item("story_single", single(lambda i: STORY % f"s{i}"), 3, clk, res)
run_item("tcp_c8", c8(lambda i: TCP % TOPICS[i % 16]), 32, clk, res)
run_item("story_c8", c8(lambda i: STORY % f"c{i}"), 32, clk, res)
clk.stop = True
print(f"\n== {label}: TCP single {res['tcp_single']['tok_s']} / 8-way {res['tcp_c8']['tok_s']}  |  "
      f"story single {res['story_single']['tok_s']} / 8-way {res['story_c8']['tok_s']} tok/s")
save(res)
