# Lessons

Roughly in order of how much time each one cost us. Each has the symptom we saw, the cause, what we did, and how to check for it on your own setup.

## Silent failures

### 1. The YaRN override that did nothing

- **Symptom:** none. The server started with a 524K window, and needle tests at 275K and 483K passed.
- **Cause:** the model config is composite, and the language-model fields live on `text_config`. `--hf-overrides '{"rope_parameters": {…}}'` is accepted and silently ignored, so the model ran on native RoPE past its 262K training window. The MTP drafter had the same problem separately.
- **Fix:** nest the override, `{"text_config": {"rope_parameters": {…}}}`, and repeat the model's own M-RoPE fields, because the override replaces the whole dict. We patched the drafter to inherit the corrected override on 10-31. The equivalent upstream fix (vllm#58094) was merged on 11-09.
- **Check:** read the rope type and scaling factor the engine logs at startup. Don't rely on needle tests: single-needle retrieval is the easiest long-context task and passes without YaRN on this model.

### 2. Throughput halved above 8 concurrent requests

- **Symptom:** 16-way throughput of 552 tok/s, below 8-way.
- **Cause:** CUDA graphs were captured up to 32 tokens. With 3 draft tokens each request takes 4 tokens per step, so anything above 8 requests ran outside the graphs.
- **Fix:** cap concurrency at 8 (or capture larger graphs, at the cost of memory). 16-way went from 552 to 1,136 tok/s.
- **Check:** largest capture size ≥ max concurrency × (1 + draft tokens).

### 3. Reasoning history dropped

- **Symptom:** on multi-turn conversations, earlier turns' reasoning disappeared from the prompt.
- **Cause:** the build we served then only read `reasoning` from client messages, and our client sent `reasoning_content`. Current upstream accepts both.
- **Check:** send a two-turn conversation with reasoning in the first assistant message and look at the rendered prompt.

### 4. torch.compile was never on

- **Cause:** the model defaults to breakable CUDA graphs, which turns off torch.compile and every compile-time fusion without saying so.
- **Result:** turning compile on was slower here (−2.7% single, −4.5% 8-way), so we left it off. But know which mode you are in before measuring a fusion.

## Memory

### 5. `--kv-cache-memory` reserves nothing for you

Setting the KV size by hand skips memory profiling. At 5.0e9 per card we had 1–2 GB left, and a 512 MiB workspace allocation failed with 400 MB free plus 543 MB in fragments. Dropping to 4.8e9 and turning on `expandable_segments` fixed it. We have had no OOM since. If you set the KV size, leave headroom deliberately and turn on `expandable_segments`.

### 6. The host-RAM budget is real

The n-gram embedding table is 26.9 GiB of pinned host memory, the CPU KV tier is 56 GB, and the engine needs the rest. With 125 GB there is no room for a second instance. Earlier, at the RAM kit's XMP 3600 profile, memtester found bit-33 flips that had already crashed git and the compiler. We run it at 3200.

## The CPU KV tier

### 7. Don't test a cache tier with exact output equality

At temperature 0, a full prefill and a GPU prefix hit of the same prompt already differ by a word or two: different kernel paths, different numerics, and MTP with probabilistic draft sampling on top. Over 25 trials, a GPU hit matched a CPU-tier hit exactly only about a third of the time, with or without our load-ordering fix, and every answer was correct.

How we check the tier instead:
- push the prefix out of the GPU pool with other long prompts.
- confirm through `external_prefix_cache_hits_total` that the next request was served from the CPU tier.
- check that the answer is correct and that TTFT dropped (0.4–0.5 s instead of 4.3 s for 52,800 tokens).

### 8. Speculative decoding + async scheduling + CPU offload has a race

On 11-24 all four GPUs hit an illegal memory access in the same second, with five CPU→GPU prefix loads in flight. A finished request's KV blocks can be freed and reused by a CPU-tier load while that request's last MTP draft forward is still queued on the GPU ([vllm#59768](https://github.com/vllm-project/vllm/issues/59768)). We first capped in-flight loads at 2, then replaced the cap with an ordering fix that costs nothing measurable. We never reproduced the crash on demand, so we can't prove it was this race. The unit test shows the overwrite (30 of 30 without the fix, 0 with it).

## Hardware

### 9. Sort Xids into hardware and software before debugging

- Xid 13 and 43 on all four GPUs in the same second: software. Every card ran the same bad kernel.
- Xid 62, 109 or 154 on one GPU only: that GPU. Ours is GPU0. It crashed at a +300 MHz core offset on 10-31 and halted its micro-controller once in production on 11-26. It gets no core overclock now.
- Register dumps are not fingerprints: on this driver, crashes with and without KV offloading showed the same ESR words. We matched a crash to an upstream issue that way once and had to take it back.

### 10. The slowest GPU sets the step time

Under tensor parallelism every layer ends in an all-reduce, so each step waits for the slowest rank. A +8.1% core clock gave only +2.6% more decode steps per second, and capping the fastest card down to the slowest's frequency cost nothing. What helps is raising the slowest card. See [`CLOCKS.md`](CLOCKS.md).

## Measuring

### 11. Noise is bigger than most changes

The same configuration measured twice gave 8-way results 4% apart, and three single-stream runs spread 7%. Our rules:
- warm up before measuring. b12x tunes kernels on first use: one config ramped 343 → 365 → 382 tok/s over three runs.
- alternate A/B/A/B rather than running A three times and then B.
- set a decision threshold (1%) and re-test anything that only won once.
- report the spread, not only the mean.

### 12. Gains don't add

Batch-sharded sampling was +4.8% at 8-way on its own and +0.9% once the quantized draft head was in, because both relieved the same bottleneck. Re-measure every kept change on top of the final stack.

### 13. Short tests can't pick a draft count

With sampling, the same prompt accepts anywhere from 0.5 to 2.8 draft tokens per step from one run to the next, and one or two requests that stop early can hold 40% of a short test's steps. Step time is stable (0.1–0.4% between runs), so tok/s noise is almost all acceptance. A 15-call test pointed us to 4 drafts. 240 paired agent requests showed 3 drafts 6% faster.
- Fixing the seed doesn't help if the prompt carries anything that changes per run (ours had a cache-busting nonce). Greedy decoding or forcing every call to its length cap make runs repeatable but inflate acceptance far above real traffic.
- What worked: pick the requests that hit their length cap on every run and whose acceptance was steady, and pair A and B by request. Our 24-call set has 3.2% run-to-run noise instead of 8.7%.
- For a draft-count or drafter change, confirm on full-size rounds with paired requests and a bootstrap interval.

### 14. Decompose a benchmark before quoting it

A community headline of 549 tok/s turned out to be about 76% JSON-copying tasks, where speculative decoding does unusually well. Our agent's turns accept fewer draft tokens. Benchmark on your own traffic.

### 15. Log lines are not evidence

We once took a count of "was not prepared before its first use" warnings as a sign of a missing patch. A run with the patch logged the same 284 lines. A log line is evidence only if it appears in the failing case and not in the passing one.

## Working with upstream

### 16. Check claims against the code at a commit

"Fixed on main" was wrong once: the FP8 draft-head problem we thought upstream had fixed was still there, line for line. "We found it first" needs dates on both sides. Of three issues we thought we had found before upstream, two were already fixed on main when we hit them (our image was older), and the third holds only as an earlier fix: our drafter patch was 9 days before the upstream merge, but the upstream PR had been open since September.

### 17. Keep patches as files, not as an image

Our first stack, a community image, had replaced 11 core vLLM files and could not take upstream fixes without redoing its work. The 11-28 stack mounted 17 read-only files over an unmodified nightly. When a newer nightly arrived, carrying the patches over took minutes: 9 of 16 files were unchanged upstream and the other 7 applied cleanly. It still works at a larger size: moving 63 mounted files to the 12-23 nightly, 39 were unchanged upstream, 16 merged cleanly, 3 needed a hand merge and 5 are our own new files.

## Agent workloads

### 18. Time to first token matters more than decode speed

An agent turn sends ~150K tokens of history and adds ~3K. With a prefix-cache hit that is 0.5–0.8 s to first token, and a miss is a multi-second prefill. In our 11-05 comparison an engine with 1.7× faster short-context decode lost by 12% per request on our traffic, entirely on time to first token. Optimize for cache hits first: prefix caching, a CPU tier, and keeping sessions short enough to stay cached.

### 19. YaRN does not make prefill slower, long sessions do

Turning YaRN off or using a smaller factor did not change prefill speed (±10%, within noise). What helps with several long sessions at once is making them fit the KV pool together, e.g. by compressing context earlier on the client side.

## Kernel work (12-07 to 12-24)

### 20. A microbenchmark with weights in L2 picks the wrong kernel

- **Symptom:** our bf16 hyper-connection kernels were 30–40% faster than the existing ones in a microbenchmark and 3% slower in the real step (12-07). MoE split-K at 4 rows saved 0.4 µs per call and made the served step 4.6% slower (12-21).
- **Cause:** a microbenchmark that calls the same weights again and again keeps them in L2. In the model every layer reads its own weights cold.
- **Check:** rotate 40 or more weight copies so each call reads from memory, and treat that only as a screen. Decide on served rounds.

### 21. Time off the critical path is not saved

Removing 108 µs per step of kernels on the shared-expert branch changed nothing, because that branch runs on a second stream under the routed experts. Rank targets by each kernel's exclusive time (the part of its time when nothing else runs), not by its total time.

### 22. Compare a number only with one from the same script

Our replay step time (24 agent calls, single stream) and our concurrency probe at one request read about 2.5% apart on the same build. A before taken from one and an after taken from the other would invent or hide a gain of that size. Every number in these pages names its script, and old numbers are only compared with new ones from the same one.

### 23. A faster draft can be a worse draft

Running the drafter's attention projections in MXFP8 made each step 0.6% shorter and the drafts less often accepted, for no net gain. What works for draft and sampling changes: the same 24 calls on every round, acceptance paired per request, and a t-value, not a comparison of round means.

### 24. Hiding a small kernel can speed up the collective after it

After one 3 µs GEMM per GDN layer moved onto a second stream (together with a wider GEMV tile and a bug fix), the all-reduce's exclusive time per step went from 538 to 408 µs, with the same 102 calls and no change to the all-reduce. The most likely reason is that the ranks reached it closer together and waited less for the slowest one, so part of the gain showed up in the collective, not in the layers that changed. When ranks wait on each other, look at what makes them arrive at different times.

### 25. Splitting a fused kernel across two streams is usually slower

The sparse-attention prepare kernel runs two independent parts in one grid. Launching the second part on its own stream, to overlap it with the indexer's work, was bit-identical and 0.8–3.1 µs per layer slower: the fused kernel already ran both parts in parallel, and the split only added a launch and an event wait. Overlap helps when the two pieces were running one after the other, not when one grid was already doing both.

### 26. Check that the reference itself is deterministic

A bit-identity test of the split kernel failed on the selected block indices. The top-k kernel behind them writes its results with atomic adds, so the set is stable but the order changes from run to run. The test now sorts each row before comparing, and still compares the attention output bit for bit. Before blaming a change, run the unchanged path twice.
