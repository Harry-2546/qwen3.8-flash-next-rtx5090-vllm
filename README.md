# Qwen3.8-Flash-Next on 4× RTX 5090: 590 tok/s, 524K context, vLLM recipe

How we serve Qwen3.8-Flash-Next (NVFP4 checkpoint, BF16 vision tower) on four consumer Blackwell cards over plain PCIe, at its full 524K context, with vision, tool calling, reasoning and MTP speculative decoding. The page gives the exact launch command, the reason and the measurement behind every flag, the patches, and scripts to reproduce the numbers.

It is written from running this since late October as the backend of one long-context agent (about 15,400 requests in the week of 11-21 alone). Every number here was measured on this machine, with its date and method. Raw measurements are in [`llm-inference-bench`](https://github.com/Harry-2546/llm-inference-bench), and the hardware build is in [`rtx-5090-p2p-pex88096-consumer-platform`](https://github.com/Harry-2546/rtx-5090-p2p-pex88096-consumer-platform).

## Speed of the published build (2026-12-23)

[`serve.sh`](serve.sh) and [`build_patches.sh`](build_patches.sh) build and launch the 12-23 production build `prodn101e` from the patch set in [`llm-inference-bench/pc2/recipe-2026-12-23`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-23). That is the bold column, and every headline number on this page is from it. Production moved to `prodn105` on 12-24 with five more changes (the last bullet below). They are not in the published set yet, so the 12-24 column is marked as such and can only be checked against the method and the raw rows, not rebuilt.

| Test | 11-21 | 12-22 (`prodn83`) | 12-23 (`prodn101e`, published) | 12-24 (`prodn105`), not in the published set yet |
|---|---|---|---|---|
| Single stream, tok/s | 379.3 | 584.5 | **590.2** | 610.9 |
| 8 concurrent, tok/s | 1,375 | 2,156 | **2,254** | 2,278 |
| Cold 60K-token prompt, time to first token | 4.65 s | 3.79 s | 3.79 s | 3.78–3.82 s |

The same `fastprobe.py` on all four dates, unchanged since 11-21: explanation prompts, 1,024 tokens, temperature 0.6, thinking off, mean of 3 runs after 3 warm-ups. The 12-22 to 12-24 runs were on the live server minutes after each deploy. Single-stream runs of one build spread by ±4%, so the 12-24 changes, each under 2%, were measured with alternated step-time rounds instead (below and in JOURNEY).

- **Reproduced from this repo** (12-24, 23:32–23:57 UTC): `build_patches.sh` and `serve.sh` as published, fresh compile and tuning caches, on the same machine after one card was replaced. fastprobe 591.1 tok/s single stream (596.5 / 591.8 / 584.9) and 2,267 at 8-way, cold 60K TTFT 3.80 s, mini2 step 4.471 ms, c8step 4.376 ms at one request and 9.09–9.14 ms at 8. Gate: GSM8K 96.8, BFCL 94.5 / 97.0, IFEval prompt-strict 86.14 (instruction-strict 90.41), needle 9/9 at 32K, 128K and 460K. No errors in the log.
- **Decode step** on the same 24 agent-shaped calls as on 12-04: 6.05 ms (12-04 config) → 5.56 ms (12-08) → 4.47 ms (12-23), −26%. At 1, 6 and 8 concurrent requests the 12-23 step is 4.37, 8.06 and 9.15 ms. Not in the published set yet: the 12-24 build reaches 4.39 ms on the 24 calls (−27%) and 4.28–4.30, 7.97–8.02 and 9.05–9.09 ms at 1, 6 and 8 requests. Re-measured after replacing one card (12-24, 21:51–21:53 UTC): 605.2 / 2,265 tok/s on the same fastprobe, the same speed within noise.
- **Structured JSON** (quick.py, temperature 0, the 12-23 build on a test container): 902.8–904.0 tok/s single stream, 4,123–4,286 at 8-way, 16K prefill about 15,800 tok/s. The 12-24 build, not in the published set yet: 921–922 and 4,185–4,256.
- **Quality gate** on the 12-23 build: GSM8K 96.8, BFCL 94.0 / 96.0, IFEval prompt-strict 85.77, needle 9/9 at 32K, 128K and 460K.
- Every number, the scripts and the raw rows: [`llm-inference-bench/pc2/prod-2026-12-24`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/prod-2026-12-24).

**What changed since 12-08**, in short (dated, with each change's measured effect, in JOURNEY):

- Four nightly upgrades, the patches carried over by three-way merge each time. Now `c389fd6fa` (12-23).
- Our own CUDA in FlashInfer's PCIe IPC all-reduce. The shared-expert add of every MoE layer happens inside the all-reduce kernel (D17, −1.1% per step, bit-identical). An int8 all-reduce with one fp32 scale per 128 values takes 16–32 rows (D60, −2.7% at 8 requests when it covered 24–32 rows, another −1.1% at 5 requests after it was extended to 16).
- Our own Triton kernels: an MXFP8 weight GEMV for the small decode linears, MXFP8 quantization fused into the hyper-connection up kernel, and a top-k/top-p filter over 256 candidates instead of the full vocabulary.
- Sparse logits for speculative decoding. The verify step samples from each rank's top 64 and the drafter keeps the exact global top 20. The sparse verify path only runs for greedy or top-k up to 20, where it gives the same distribution as full logits, so rejection sampling stays exact. Block verification raised accepted drafts enough for +3.9% decode on paired agent calls.
- Memory: FP8 indexer KV, the bf16 hyper-connection copy dropped, load-time temporaries freed. The GPU KV pool went from 619,343 to 913,690 tokens.
- More work on parallel streams and fewer collectives (12-24, not in the published set yet): the small `in_proj_ba` projection of every GDN layer runs on its own stream under the larger `in_proj_qkvz`, and the drafter's two input projections share one all-gather and run their GEMMs on two streams. Together with a wider GEMV tile for 1–4 rows, the one-request step went from 4.37 to 4.29 ms.

## Speed of the published 12-08 config

Two settings of the same server, differing only in the number of MTP draft tokens (`DRAFTS=3` or `4` in `serve-2026-12-08.sh`). Single stream / 8 concurrent, tok/s:

| Test | 3 drafts (default) | 4 drafts |
|---|---|---|
| Explanatory text (temperature 0.6, 1,024 tokens) | **499 / 1,824** | 418–426 / 1,616–1,634 ¹ |
| Creative story (temperature 0.6, hard to predict) | **409 / 1,610** | 328–333 / 1,371–1,386 ¹ |
| Structured JSON (temperature 0, best case for MTP) | 746 / 2,906 | **761 / 3,012** ² |
| Agent-workload replay (120 calls shaped like our agent's traffic, warm prefix cache), single stream | **370–385** ² | 361–377 ² |

¹ Measured on 11-30 on the previous image, whose decode step is about 14% slower at the same draft count. Not re-measured since.

² Measured on 12-04, before the 12-07 and 12-08 kernel changes (decode step 6.05 ms, now 5.56 ms). Not re-measured since. The 3-draft agent replay should be higher now.

**Which one to use.** 3 drafts unless nearly all of your output is JSON or another fixed format. A fourth draft makes every step 10% longer and only pays off when it is almost always accepted: JSON accepts 98% of drafts, explanatory text about 58%, agent traffic about 40%.

| Prefill | |
|---|---|
| Cold 16K-token prompt | 14,340 tok/s |
| Cold 60K-token prompt, time to first token | 4.23 s |
| Cold prompt ≤ 1.5K tokens, time to first token | 0.03–0.10 s |

How we measured: tok/s depends on how predictable the text is (with 3 drafts, acceptance length 2.2 for the story, 2.75 for the explanation, 3.9 out of 4 for the JSON). We report all of them instead of one headline. The 3-draft rows are the mean of 2 runs after a warm-up, against the production server (12-08). Prefill does not depend on the draft count (16K: 14,330 vs 14,290 tok/s on 12-04). The scripts are in [`bench/`](bench/): `quick.py` runs the JSON rows and the 16K prefill in about 40 s, `normal.py` the everyday rows in about 1 min. The agent replay and its method are in [`llm-inference-bench/pc2/bench-2026-12-04`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/bench-2026-12-04).

**What changed on 12-07 and 12-08.** Decode step 6.05 → 5.56 ms (−8%), same quality, measured as alternated restarts against the previous production config. Four changes, all in RECIPE:

- On this PCIe-only TP4 box vLLM sent every tensor-parallel all-gather through NCCL, about 10 per decode step (logits and the MTP drafter), because its own custom all-gather is disabled on more than two PCIe GPUs. Routing the small ones through FlashInfer's PCIe IPC all-gather, as proposed in [vllm#65359](https://github.com/vllm-project/vllm/issues/65359), took 2.5% off every step.
- Hyper-connection weights read as FP8 with a per-row scale for decode (M ≤ 16): −2.9%.
- The tiny `in_proj_ba` GDN projection as a bf16 GEMV instead of MXFP8 quantize + GEMM: −1.7%.
- The n-gram embedding all-reduce through FlashInfer's PCIe IPC all-reduce, and [vllm#72079](https://github.com/vllm-project/vllm/pull/72079): about −1.1% together.

**What changed on 12-04.** We moved to a newer nightly, added a one-line-scope kernel dispatch change for SM120 and went from 4 to 3 draft tokens. Per decode step this is 4.6% faster at the same draft count. With 3 drafts, agent-workload decode is about 6% faster again (paired over 240 requests, 95% CI +2.4% to +10.0%). Structured JSON went the other way, 10% lower than with 4 drafts (681 vs 761). We serve an agent, so production runs 3.

## Setup

| | |
|---|---|
| Hardware | 4× RTX 5090 32 GB behind a Broadcom PEX88096 PCIe switch (no NVLink), i7-12700K, 128 GB DDR4 (125 GiB visible) |
| Engine | upstream vLLM nightly `c389fd6fa` (2026-12-23), unmodified image, 73 patched or added files mounted read-only (the published 12-23 set). The 12-08 config: nightly `1b7ddf0ef7`, 24 files |
| Context | 524,288 tokens (YaRN ×2). 619,343 tokens of fp8 KV on the GPUs (913,690 in production since 12-22), plus a 56 GB KV tier in host RAM |
| Features | vision, tool calling, reasoning parser, prefix caching, MTP speculative decoding |
| Quality (12-08) | GSM8K 97.2% (250 questions), BFCL 93.0 / 96.0 (multiple / simple, 200 each), IFEval prompt-strict 84.7 (541), needle 9/9 at 32K, 128K and 460K. 12-04: GSM8K 96.8%, wikitext perplexity 5.388 |

## Read next

- [`RECIPE.md`](RECIPE.md): the serving command, flag by flag, with the reason and the measurement behind each one. Also the patches and the per-GPU memory budget.
- [`LESSONS.md`](LESSONS.md): the mistakes that cost us the most time, how each one showed up, and how to check for it.
- [`JOURNEY.md`](JOURNEY.md): dated timeline from a community image to upstream vLLM, including what we tried and dropped.
- [`CLOCKS.md`](CLOCKS.md): per-GPU clock tuning so the four tensor-parallel ranks run in step.
- [`serve.sh`](serve.sh): the launch script for the 12-23 build. [`build_patches.sh`](build_patches.sh) builds the 73 files it mounts and checks their hashes. [`serve-2026-12-08.sh`](serve-2026-12-08.sh) and [`build_patches-2026-12-08.sh`](build_patches-2026-12-08.sh) do the same for the 12-08 config, with its 3/4-draft switch.
- [`bench/`](bench/): the speed-test scripts behind the tables above.
- [`llm-inference-bench/pc2/prod-2026-12-24`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/prod-2026-12-24): production on 12-24, every change since 12-08 with its measured effect.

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
12. **Compare a number only with one from the same script.** Our replay step time and our concurrency probe at one request differ by about 2.5% on the same build. The −27% above is replay against replay.

## What is not here

- The checkpoint itself: a Qwen3.8-Flash-Next NVFP4 checkpoint (NVFP4 experts, MXFP8 linear layers). Building a directory with the original-precision vision tower is described in [`llm-inference-bench/pc2/fast-2026-11`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/fast-2026-11) (`tools/mk_bf16vis.py`).
- The patch sources. For the 12-08 config they are the upstream PR diffs listed in RECIPE plus small local fixes, published as diffs against the image in [`llm-inference-bench/pc2/recipe-2026-12-08`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-08).
- The patch sources of the 12-23 build are published as five diffs against the image plus our modules in [`llm-inference-bench/pc2/recipe-2026-12-23`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-23), with a table of what every file does. The five 12-24 changes are not published yet. Production also mounts one local workaround for a hardware issue on one of our cards, which is not part of the published set.

## License

MIT for the text and scripts in this repository.
