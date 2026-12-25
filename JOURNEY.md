# How we got here

Dates are 2026, times UTC. Hardware build and PCIe bring-up are in [`rtx-5090-p2p-pex88096-consumer-platform`](https://github.com/Harry-2546/rtx-5090-p2p-pex88096-consumer-platform).

## Late October: a community image

The first working stack was a community vLLM image built for this model on 4× RTX 5090 (QWEN-PEDIA r10: vLLM TP4 + expert parallelism, NVIDIA's NVFP4 checkpoint, MTP with 3 draft tokens). It reached 116 decode steps/s against its author's 106 and about 1,200 tok/s at 8-way.

The first week was spent finding things that were silently wrong:

- **10-30:** throughput collapsed above 8 concurrent requests. CUDA graphs only covered 32 tokens, i.e. 8 requests × 4 tokens. Capping concurrency at 8 took 16-way from 552 to 1,136 tok/s.
- **10-30:** reasoning from earlier turns disappeared when the client sent `reasoning_content`.
- **10-30:** GPU memory clock +2000 MHz: +2.5% aggregate decode.
- **10-31:** YaRN had never been active. The top-level override was ignored, so the 524K window ran on native RoPE, and the needle tests passed anyway. Fixed for the model and for the MTP drafter.
- **10-31:** a +300 MHz core offset crashed GPU0 (Xid 109, then a GPU reset). Core overclocking was dropped for that card.

## Early November: comparing engines

- **11-05:** a day-long run of a replay trace built from the statistics of 5,130 real agent requests (prompt lengths, per-turn growth, tool gaps and concurrency), comparing r10 against Basalt 0.2.1, an alternative inference engine, in six layouts. On our traffic, r10 was about 12% faster per single-session request and tied overall. Basalt won only with three long sessions running at once, which was 0.3% of real traffic. r10 stayed.
- **11-05:** memtester found bit flips in host RAM at the kit's XMP 3600 profile, which explained two earlier segfaults and a compiler crash. RAM went to 3200.
- **11-06:** two candidate replacements, both rejected:
  - plain upstream v0.32 with NVIDIA's NVFP4 checkpoint: the CPU KV tier worked, but decode was 20–33% slower. On the main-session phase it decoded 232 tok/s against r10's 298. Turning on FlashInfer's PCIe IPC all-reduce brought it to 303 (+31%), because upstream disables its custom all-reduce on more than two PCIe-only GPUs.
  - NVIDIA's FP4-Local checkpoint on another community image: a third less KV and twice the time to first token.
- **11-06:** the first launch on an upstream nightly went into production instead (`h01`: nightly `a2bcb56`, b12x MoE and linear layers, pure TP4, FlashInfer PCIe IPC all-reduce, 32 GB CPU KV tier, MTP 3 with probabilistic draft sampling). On the full replay, request latency weighted by real traffic went from 6.00 s on r10 to 4.39 s (−27%), and the three overlapping long sessions from 526 s to 159 s. The baseline is the r10 community image, not stock vLLM. The replay is a trace built from the statistics of 5,130 real agent requests (11-01 to 11-05): prompt lengths, per-turn growth, tool gaps and concurrency. Its prompts are not copied from those requests. In those logs one request was in flight 85.5% of the time, which is why we optimize single-stream latency first.

The obstacle with r10 was structural. It replaced 11 core vLLM files, so the KV-tier fixes in later vLLM releases could not be taken without redoing its work.

## 11-20 → 11-21: upstream vLLM

One day, about 30 configurations with NVIDIA's FP4-Local checkpoint, on the upstream nightly `8586ccb` with unmerged fixes mounted as files over the unmodified image:

- #66277 was required. Without it, b12x linear layers crash at concurrency ≥ 2.
- The phase-split MXFP8 stack (#68472–#68474): +1.9% at 8-way.
- NVFP4 draft lm_head: +1.2% / +2.4%.
- `--max-num-batched-tokens 4096`: cold 60K TTFT from 6.8 s to 4.65 s.
- Dropped: torch.compile and its fusions, 4 draft tokens, batch-sharded sampling, b12x all-reduce.

Result: 379 tok/s single stream, 1,375 tok/s at 8-way, +11.6% / +3.6% over the NVFP4 baseline, with quality on par (GSM8K 96.8%, GPQA 92.42%). This recipe went into production on 11-21, serving an NVFP4 checkpoint in the same format.

The same day, hardening for long agent sessions:
- 56 GB CPU KV tier.
- KV memory down to 4.8e9 per card for headroom.
- BF16 vision tower.
- `expandable_segments` with a local patch, after a fragmentation OOM.

## 11-21 → 11-27: production

About 15,400 requests over six days.

- **11-24 22:53:** illegal memory access on all four GPUs while five CPU→GPU prefix loads were in flight. It matched a known race between speculative decoding and the CPU tier. **11-25:** in-flight loads capped at 2 as a mitigation.
- **11-26 17:00:** Xid 62 on GPU0 only (micro-controller halt), host rebooted. Same card as the 10-31 crash, treated as hardware.
- Prefix cache hit rates: 93.6% GPU, 26.7% CPU tier. Over a 281-request sample: 89.4% of prompt tokens from the GPU cache, 4.9% from the CPU tier, 5.7% recomputed.

## 11-27: re-verification and changes

Production was stopped overnight to re-run everything on the same machine:

- The recipe reproduced its 11-21 speed within noise.
- Six upstream fixes we had written were tested on GPU, end to end.
- Six of our own earlier claims were corrected. One example: an FP8 draft-head failure we had blamed on a missing SM120 kernel was really a backend-selection problem.

Changes that followed:

- **Production:** the in-flight cap was replaced by a load-ordering fix for the CPU tier, and the M-RoPE cache fix (vllm#62409) went in. Speed unchanged, needle 9/9, CPU-tier hits correct.
- **Newest nightly `de7cf7f`:** all 15 patched files merged without conflicts and the recipe ran unchanged. Decode speed was the same and cold prefill 3.7% slower, so production stays on `8586ccb`.
- **GPU clocks:** tuned so all four cards run at the same frequency under load. See [`CLOCKS.md`](CLOCKS.md).

## 11-28 → 11-29: no MoE padding, and a correction

- **11-28:** the b12x W4A16 MoE path padded each rank's expert width from 160 to 192. Removing the padding gave +6% decode and 3.9 GB more free memory per card. The same night, four more changes measured above noise: 4 draft tokens (+12.8% on structured JSON), two CTAs per SM for small MoE calls (+4.3%), 8192-token prefill chunks (cold 60K TTFT −3.6%) and dropping the M-RoPE cache patch, which this model does not need. Production moved to all of them.
- **11-29:** the first no-padding kernel gave wrong prefill results (wikitext-2 NLL 1.534 vs 1.421 padded). At K = 32 the shared-memory swizzle spilled into the next row. A one-line fix went upstream as flashinfer#10147, and production has run the fixed version since. Our 11-28 speed numbers were measured on the first version.

## 12-02 → 12-04: decode step time, and back to 3 drafts

- **12-02:** an agent-workload replay harness: 120 calls per round shaped like our agent's real traffic, on a second port so live requests never mix in, with a counter check that drops any round that saw a foreign request.
- **12-03:** a decode trace showed where a step goes: 228 small dense GEMMs run at 28% of peak bandwidth, the hyper-connection chain takes about 1.7 ms, and all-reduce 1.3 ms. Launch gaps are only 226 µs, so the bottleneck is small kernels below bandwidth, not launch overhead.
- **12-03:** about 30 configurations. Two were kept: the newer nightly `1b7ddf0ef7` with the patches ported (−2.3% step time), and enabling the HC small-M kernel on SM120 (−2.2% more). GEMM tile overrides, adaptive verification, sparse draft top-k, ReplaySSM, a DFlash2 drafter and several scheduler PRs did not help (table in RECIPE).
- **12-04:** a 15-call test had pointed to 4 drafts. Full-size paired runs over 240 requests showed 3 drafts 6.0% faster on agent traffic (95% CI +2.4% to +10.0%), while structured JSON stays 10% faster with 4. Production went back to 3 drafts at 13:26 UTC. We also built a 24-call test from the requests that behave the same on every run, which cut the short test's noise from 8.7% to 3.2%.

## 12-07 → 12-08: decode kernels and PCIe collectives

- **12-07:** a trace showed the two parallel MoE branches (shared expert and router + experts) taking about 27 µs each, and hyper-connections about 1.3 ms per step. Our own bf16 kernels looked 30–40% faster in a microbenchmark but were slower in the real step: the microbenchmark kept the weights in L2. With 40 rotated weight copies the existing CuTe kernels were already near bandwidth, so only reading fewer bytes could help. FP8 hyper-connection weights for decode (−2.9%) and a bf16 GEMV for the tiny `in_proj_ba` (−1.7%) went to production.
- **12-08:** an old trace showed about 10 NCCL all-gathers per decode step, about 280 µs in total including waits. vLLM's custom all-gather is disabled on more than two PCIe GPUs, and FlashInfer's PCIe IPC all-gather was not wired in. We routed the small ones through it, following [vllm#65359](https://github.com/vllm-project/vllm/issues/65359): −2.5%. With the n-gram embedding all-reduce on IPC and [vllm#72079](https://github.com/vllm-project/vllm/pull/72079), the step went from 5.77 to 5.56 ms. Quality gate and 460K needle unchanged.

## 12-09 → 12-24: own kernels, sparse logits, four nightlies

The patch set grew from 24 to 73 files in these two weeks, and the 12-23 set is now published as diffs against the image in [`llm-inference-bench/pc2/recipe-2026-12-23`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-23). Every speed change went live only after alternated rounds against the build before it and a quality gate (GSM8K, BFCL, IFEval, needle at 460K). From 12-20 on, a second probe measures step time with 1–8 requests running at once, independent of acceptance. Numbers and raw rows: [`llm-inference-bench/pc2/prod-2026-12-24`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/prod-2026-12-24).

- **12-09:** nightly `f07ca06331` (replay step −4.4%), FP8 sparse-attention indexer KV (−0.6%, KV +5.8%), FP8 hyper-connection weights in prefill too, so the bf16 copy and its ~600 MiB per card are gone, and a GDN context-parallel prefill threshold of 4096 tokens (16K prefill +4%). Replay step 5.56 → 5.28 ms, KV 619,343 → 733,706 tokens.
- **12-10 → 12-11:** the router on the low-latency GEMM from [vllm#64905](https://github.com/vllm-project/vllm/pull/64905) with an SM120 switch, the HC kernel from [vllm#73348](https://github.com/vllm-project/vllm/pull/73348), and the drafter vocabulary cut to its first 65,536 rows ([vllm#67897](https://github.com/vllm-project/vllm/pull/67897) + [vllm#70255](https://github.com/vllm-project/vllm/pull/70255)). Tokens outside the cut get draft probability 0, so the output distribution is unchanged: step −3.9%, agent-shaped decode +4.5%.
- **12-11:** D17, our first CUDA change. Every MoE layer added the shared-expert output to the routed output and then all-reduced. The add now happens inside FlashInfer's PCIe IPC all-reduce kernel, which reads a second input and adds it before pushing to the other ranks. Bit-identical, step −1.1%.
- **12-12:** nightly `b94097132064`. Same speed, but backports now start from newer code.
- **12-15:** an FP8 decode kernel for the sparse attention, the next GEMM's MXFP8 input quantization fused into our FP8 hyper-connection up kernel, and our Triton MXFP8 GEMV for the N=2560, K=1536 linears at M ≤ 32 (−1.3%).
- **12-16:** sparse verify logits. Each rank keeps its top 64 target logits, packs value and global index into one int64 and all-gathers that instead of full rows. 8-way peak +4%, step −0.6%.
- **12-19:** the drafter keeps the exact global top 20 the same way (per-rank top 20, one all-gather, one Triton kernel), so rejection sampling stays exact. Step −1.0%, and paired over the same 24 agent calls the drafts accepted per step rose by 0.115 (t 4.1). A per-rank top-5 union of the same size lost 30% acceptance, probably because the draft vocabulary is sorted by frequency and the top tokens sit on rank 0.
- **12-20:** a new probe, `c8step.py`, because the 8-way tok/s peak swings ±4% with acceptance and hid 1% changes. With it: the router GEMM for 17–32 rows (8 requests −2.4%, 4 requests −3.0%), top-k and top-p over the 256 kept candidates in one Triton kernel (−0.6% / −1.1%), and D60, an int8 all-reduce for 24–32 rows with one fp32 scale per 128 values (8 requests −2.7%). Below about 16 rows int8 is slower: the time goes into waiting for all slots of a group to arrive, and fewer bytes don't help.
- **12-22:** hyper-connection sequence parallelism for prefill chunks of 1,024 tokens or more, a bf16 GDN state cache, nightly `5abeebdb5`, decode graphs for 5 and 7 requests, and KV 6.7e9 bytes (913,690 tokens). Against the 12-20 build: 1 request −1.5%, 8 requests −2.9%. The fastprobe run right after deploy gave 584.5 tok/s single stream and 2,156 at 8-way, against 379.3 and 1,375 with the same script on 11-21.
- **12-23:** nightly `c389fd6fa`, draft steps reusing the first step's sparse-attention top-k, draft decode graphs for 1–8 requests, re-tiled hyper-connection kernels, a FlashInfer CuTe-DSL GEMM for the draft attention projections, 8 bit-exact changes in the sampling chain, and block verification. Block verification alone: +3.9% decode on paired agent calls (t 2.9). fastprobe 588.4 / 2,260 tok/s (8-way +4.8%). Later that day D60 was extended down to 16 rows (5 requests −1.07%). Replay step 4.47 ms, against 6.05 ms for the 12-04 config.
- **12-24:** three changes, each against the build before it in the same batch of alternated rounds. First: a 512-wide K tile in our MXFP8 GEMV for 1–4 rows, the small `in_proj_ba` projection of every GDN layer on its own CUDA stream so it runs under the much larger `in_proj_qkvz` (bit-identical), and the GDN null-block fix of [vllm#75056](https://github.com/vllm-project/vllm/pull/75056). One request −1.73%, 8 requests −0.78%. A profile showed where part of the gain came from: the all-reduce took 408 instead of 538 µs of exclusive time per step with the same 102 calls and no change to it, most likely because the four ranks now arrive at each one closer together (the profile compares `n101d` with `n103`, which also differ by the 12-23 int8 all-reduce change, and arrival skew between cards could not be measured directly). Second: the drafter's `fc_embedding` and `fc_hidden` outputs share one all-gather instead of two, −0.44% at one request and −0.59% at 8. Third: those two GEMMs on two streams, −0.25% at one request. Replay step 4.39 ms, fastprobe 610.9 / 2,278 tok/s. These three are not in the published set yet.

What did not work, and why, is the more useful half:

- **Microbenchmarks with weights in L2 mislead.** MoE split-K at 4 rows saved 0.4 µs per call in a microbenchmark and made the served step 4.6% slower. We now screen with cold-L2 microbenchmarks and decide only on served rounds.
- **Time off the critical path is not saved.** Removing 108 µs of kernels on the shared-expert branch changed nothing, because that branch runs on its own stream under the routed experts. We rank targets by exclusive time per kernel, not total time.
- **A faster draft can be a worse draft.** MXFP8 GEMVs for the bf16 draft layers made steps 0.6% shorter and drafts less accepted, for no net gain. Draft changes are judged on per-request paired acceptance over the same 24 calls, not on round means.
- Also flat or slower: L2 prefetch of the next layer's weights (+2% step), NVFP4 copies of the dense linears, a third async-scheduling slot, 2 draft tokens at 5+ requests (8-way −11%).

## What is next (12-24)

- About 0.4 ms per single-stream step is still all-reduce, 102 calls at about 4 µs each. Timestamps inside the kernel show every rank waiting about 1 µs at the second of its two rendezvous points, even the fastest, so that part is the protocol's PCIe round trip. A one-hop variant is faster only at 1 row. Overlapping the second hop with the work after it is the next CUDA target.
- Publish the 12-24 changes the same way as the 12-23 set, and send the upstreamable parts.
- Keep rebasing on nightlies. A KV-write kernel fix for SM120 FP8 KV ([vllm#74134](https://github.com/vllm-project/vllm/pull/74134)) only arrives with a new image.
- Watch GPU0.

## What was next on 12-08

- Fewer, larger GEMMs. About 1 ms of every step is the fixed cost of 228 small GEMM calls, which tile tuning cannot remove. Merging calls can.
- Prefill still reads the bf16 hyper-connection weights. Moving prefill to the FP8 copy would let us drop the bf16 one and get about 650 MiB per card back. (Done 12-09.)
- Tune FlashInfer's PCIe IPC all-gather for our exact shapes (it runs on its seed policy now).
- Send the SM120 HC dispatch change upstream, and get the other patches merged so the image needs fewer of them.
- Watch GPU0.
