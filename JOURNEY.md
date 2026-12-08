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

- **11-05:** a day-long replay of real agent traffic, comparing r10 against Basalt 0.2.1, an alternative inference engine, in six layouts. On our traffic, r10 was about 12% faster per single-session request and tied overall. Basalt won only with three long sessions running at once, which was 0.3% of real traffic. r10 stayed.
- **11-05:** memtester found bit flips in host RAM at the kit's XMP 3600 profile, which explained two earlier segfaults and a compiler crash. RAM went to 3200.
- **11-06:** two candidate replacements, both rejected:
  - plain upstream v0.32 with NVIDIA's NVFP4 checkpoint: the CPU KV tier worked, but decode was 20–33% slower.
  - NVIDIA's FP4-Local checkpoint on another community image: a third less KV and twice the time to first token.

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

## What is next

- Fewer, larger GEMMs. About 1 ms of every step is the fixed cost of 228 small GEMM calls, which tile tuning cannot remove. Merging calls can.
- Prefill still reads the bf16 hyper-connection weights. Moving prefill to the FP8 copy would let us drop the bf16 one and get about 650 MiB per card back.
- Tune FlashInfer's PCIe IPC all-gather for our exact shapes (it runs on its seed policy now).
- Send the SM120 HC dispatch change upstream, and get the other patches merged so the image needs fewer of them.
- Watch GPU0.
