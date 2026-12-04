# Qwen3.8-Flash-Next on 4× RTX 5090: 460 tok/s, 524K context, vLLM recipe

How we serve Qwen3.8-Flash-Next (NVFP4 checkpoint, BF16 vision tower) on four consumer Blackwell cards over plain PCIe, at its full 524K context, with vision, tool calling, reasoning and MTP speculative decoding. The page gives the exact launch command, the reason and the measurement behind every flag, the patches, and scripts to reproduce the numbers.

It is written from running this since late October as the backend of one long-context agent (about 15,400 requests in the week of 11-21 alone). Every number here was measured on this machine. Raw measurements are in [`llm-inference-bench`](https://github.com/Harry-2546/llm-inference-bench), and the hardware build is in [`rtx-5090-p2p-pex88096-consumer-platform`](https://github.com/Harry-2546/rtx-5090-p2p-pex88096-consumer-platform).

## Speed (2026-12-04)

Two settings of the same server, differing only in the number of MTP draft tokens (`DRAFTS=3` or `4` in `serve.sh`). Single stream / 8 concurrent, tok/s:

| Test | 3 drafts (default) | 4 drafts |
|---|---|---|
| Explanatory text (temperature 0.6, 1,024 tokens) | **462 / 1,778** | 418–426 / 1,616–1,634 ¹ |
| Creative story (temperature 0.6, hard to predict) | **375 / 1,568** | 328–333 / 1,371–1,386 ¹ |
| Structured JSON (temperature 0, best case for MTP) | 682 / 2,824 | **761 / 3,012** |
| Agent-workload replay (120 calls shaped like our agent's traffic, warm prefix cache), single stream | **370–385** | 361–377 |

¹ Measured on 11-30 on the previous image, whose decode step is 4.6% slower at the same draft count. Not re-measured on the current one. Even scaled by that 4.6%, 4 drafts stays below 3 on these rows.

**Which one to use.** 3 drafts unless nearly all of your output is JSON or another fixed format. A fourth draft makes every step 10% longer and only pays off when it is almost always accepted: JSON accepts 98% of drafts, explanatory text about 58%, agent traffic about 40%.

| Prefill | |
|---|---|
| Cold 16K-token prompt | 14,330 tok/s |
| Cold 60K-token prompt, time to first token | 4.23 s |
| Cold prompt ≤ 1.5K tokens, time to first token | 0.03–0.10 s |

How we measured: tok/s depends on how predictable the text is (with 3 drafts, acceptance length 2.2 for the story, 2.75 for the explanation, 3.9 out of 4 for the JSON). We report all of them instead of one headline. The 3-draft rows are the mean of 2 runs after a warm-up, against the production server. Prefill does not depend on the draft count (16K: 14,330 vs 14,290 tok/s). The scripts are in [`bench/`](bench/): `quick.py` runs the JSON rows and the 16K prefill in about 40 s, `normal.py` the everyday rows in about 1 min. The agent replay and its method are in [`llm-inference-bench/pc2/bench-2026-12-04`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/bench-2026-12-04).

**What changed on 12-04.** We moved to a newer nightly, added a one-line-scope kernel dispatch change for SM120 and went from 4 to 3 draft tokens. Per decode step this is 4.6% faster at the same draft count. With 3 drafts, agent-workload decode is about 6% faster again (paired over 240 requests, 95% CI +2.4% to +10.0%). Structured JSON went the other way, 10% lower than with 4 drafts (682 vs 761). We serve an agent, so production runs 3.

## Setup

| | |
|---|---|
| Hardware | 4× RTX 5090 32 GB behind a Broadcom PEX88096 PCIe switch (no NVLink), i7-12700K, 128 GB DDR4 (125 GiB visible) |
| Engine | upstream vLLM nightly `1b7ddf0ef7` (2026-12-02), unmodified image, 17 patched files mounted read-only |
| Context | 524,288 tokens (YaRN ×2). 742,617 tokens of fp8 KV on the GPUs, plus a 56 GB KV tier in host RAM |
| Features | vision, tool calling, reasoning parser, prefix caching, MTP speculative decoding |
| Quality (12-04) | GSM8K 96.8% (250 questions), wikitext perplexity 5.388 (256 × 100 tokens), needle 6/6 at 32K and 128K |

## Read next

- [`RECIPE.md`](RECIPE.md): the serving command, flag by flag, with the reason and the measurement behind each one. Also the patches and the per-GPU memory budget.
- [`LESSONS.md`](LESSONS.md): the mistakes that cost us the most time, how each one showed up, and how to check for it.
- [`JOURNEY.md`](JOURNEY.md): dated timeline from a community image to upstream vLLM, including what we tried and dropped.
- [`CLOCKS.md`](CLOCKS.md): per-GPU clock tuning so the four tensor-parallel ranks run in step.
- [`serve.sh`](serve.sh): the launch script. [`build_patches.sh`](build_patches.sh) builds the 17 files it mounts.
- [`bench/`](bench/): the speed-test scripts behind the tables above.

## The short version

If you only read one section:

1. **Use upstream vLLM and mount the few unmerged fixes you need over an unmodified image.** Each patch stays a separate, reviewable file, and upgrading is a three-way merge of those files. The community image we started on replaced 11 core vLLM files, so no upstream fix could be taken without redoing its work.
2. **Put the YaRN override under `text_config`.** On this composite config a top-level `rope_parameters` override is accepted and silently ignored. Needle tests still pass at 483K, so nothing looks wrong.
3. **Check what the MoE kernel pads.** The b12x W4A16 MoE path rounded this model's per-rank expert width from 160 up to 192, which cost 3.2 GiB per card and about 6% of decode speed. Two small patches remove it (see RECIPE).
4. **Capture CUDA graphs for short prefills too, but stop at 2048 tokens.** Prefill graphs every 128 tokens up to 2048 cut first-token time for short prompts by 25–56%. A 4096-token graph was slower than running without one, even when full.
5. **Measure with alternated repeats.** Run-to-run noise here is 2–5%, larger than most single changes. A/B/A/B with warm-ups, a 1% threshold, and re-test anything that only won once.
6. **Pick the draft count on your own traffic.** Short benchmarks with sampling are dominated by how many drafts get accepted, which swings from 0.5 to 2.8 per step between two runs of the same prompt. A 15-call test pointed us to 4 drafts. 240 paired agent requests showed 3 is 6% faster.
7. **Gains don't add.** Batch-sharded sampling was +4.8% alone and +0.9% on top of the quantized draft head. Re-measure each kept change on top of the others.
8. **Size the GPU KV cache by hand and leave headroom.** `--kv-cache-memory` skips profiling and reserves nothing for activations. We keep at least 0.6 GB free per card under load and use `expandable_segments` against fragmentation.
9. **A host-RAM KV tier is worth it for agent workloads.** It turned resumed 120K–190K-token sessions from multi-second prefills into sub-second loads. Check it with a forced eviction, not with output equality (see LESSONS).
10. **The slowest GPU sets the step time.** Under tensor parallelism every step waits at the all-reduce. Raising any card but the slowest does nothing. Lowering the fastest to the slowest's clock costs nothing.
11. **Separate hardware faults from software faults before you debug.** Xid 13/43 on all four GPUs in the same second was software. Xid 62/109/154 on one GPU was that GPU.

## What is not here

- The checkpoint itself: a Qwen3.8-Flash-Next NVFP4 checkpoint (NVFP4 experts, MXFP8 linear layers). Building a directory with the original-precision vision tower is described in [`llm-inference-bench/pc2/fast-2026-11`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/fast-2026-11) (`tools/mk_bf16vis.py`).
- The patch sources. They are the upstream PR diffs listed in RECIPE plus small local fixes, published as diffs against the image in [`llm-inference-bench/pc2/recipe-2026-12-04`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-04).

## License

MIT for the text and scripts in this repository.
