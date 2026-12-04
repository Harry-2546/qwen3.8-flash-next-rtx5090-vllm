# Speed-test scripts

Two short scripts against an OpenAI-compatible vLLM server, plus a comparison tool. Python 3 standard library only.

| Script | What it measures | Time |
|---|---|---|
| `quick.py LABEL` | Best case only: single stream and 8 concurrent on a structured-JSON prompt at temperature 0 (MTP acceptance ~98%), and a cold 16K-token prefill | ~40 s |
| `normal.py LABEL` | Everyday text: an explanatory prompt (TCP congestion control, 16 topics for 8-way) and a creative-story prompt, temperature 0.6, 1,024 tokens each, single stream and 8 concurrent | ~1 min |
| `compare.py A B [quick\|normal]` | Mean of all runs per label, difference per item, `*` at 1% or more | — |

Each item also records the MTP acceptance length and rate (from `/metrics`) and the median GPU clock per card. If another client's requests overlap an item (counted from `/metrics`), the item is marked `foreign` and re-run, up to twice. Results are appended to `results.jsonl` next to the scripts.

## Setup

- `BENCH_URL` (default `http://localhost:8036`) and `BENCH_MODEL` (default `vllm/qwen3.8-flash-next`).
- `quick.py` uses the pre-tokenized prompts from Basalt's benchmark (`data/bench/struct.ids`, `prefill.ids`, MIT licensed): clone [jesdga95/basalt](https://github.com/jesdga95/basalt) and set `BASALT_FIXTURES` to its `data/bench` directory (default `~/basalt/data/bench`). The token ids are for the Qwen3.8-Flash-Next tokenizer and chat template.
- Run on the serving machine (it calls `nvidia-smi` for clocks).

## Notes on reading the numbers

- With speculative decoding, tok/s depends on how predictable the output is. On the same server (12-04): JSON 682, explanatory text 462, story 375 tok/s single stream. Compare runs of the same script only.
- `quick.py` single-stream tok/s counts decode time only (first token to last), like `basalt-bench`. `normal.py` uses wall time per request, like our older scripts.
- Decide 1% differences with alternated repeats (A, B, A, B, ...) and `compare.py`, not one run per arm.
