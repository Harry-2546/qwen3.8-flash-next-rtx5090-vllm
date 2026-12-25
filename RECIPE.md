# The recipe

The full command is [`serve.sh`](serve.sh). This page explains each part.

**Which config this is.** The flag explanations below were written for the 12-08 config and still apply. `serve.sh` and `build_patches.sh` now build the 12-23 production build (nightly `c389fd6fa`, 73 files), whose patch set, new flags and per-file table are in [`llm-inference-bench/pc2/recipe-2026-12-23`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-23). The 12-08 scripts are kept as `serve-2026-12-08.sh` and `build_patches-2026-12-08.sh`, and the engine and patch section right below describes that 12-08 set. What production added, with dates and measured effects, is in [`JOURNEY.md`](JOURNEY.md) and [`llm-inference-bench/pc2/prod-2026-12-24`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/prod-2026-12-24). "Measured" means an A/B on this machine, alternated where the difference was near the noise. Everything else is marked as carried over or not separately measured.

## Engine and patches

**Image:** `vllm/vllm-openai:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84` (2026-12-02), never modified. Patched Python files are bind-mounted read-only over `site-packages`, so the image stays pristine and every change is a file you can diff. [`build_patches.sh`](build_patches.sh) copies the image's own files out, applies our diffs and checks that 24 files result. On our machine its output is byte-identical to what production mounts.

| Patch | Files | Why | Status |
|---|---|---|---|
| [vllm#66277](https://github.com/vllm-project/vllm/pull/66277) | 12 files together with the next row | b12x kernels are unloaded after CUDA-graph capture. With `--linear-backend b12x` the server hits an illegal memory access at concurrency ≥ 2 on `8586ccb`, and dies with an illegal instruction on the first request on `1b7ddf0ef7`. Without b12x linear layers the model is 4–5% slower. | open. In service since 11-21 |
| [vllm#68472](https://github.com/vllm-project/vllm/pull/68472) (#68473 folded in) and our MXFP8 part (#68474, closed in favor of [vllm#70536](https://github.com/vllm-project/vllm/pull/70536)) | (see above), includes `phase_split.py`, which the image does not have | Per-phase activation format for linear layers (`quantization_config.linear.phase`), served by b12x NVFP4 W4A16 and MXFP8 kernels. Measured +1.9% at 8-way. | open. In service since 11-21 |
| Local: `expandable_segments` with `SimpleCPUOffloadConnector` | 1 (`config/vllm.py`) | vLLM refuses `expandable_segments:True` with any KV connector unless the cumem allocator is on, which OOMs at load here. For this connector the check is a false positive (plain `cudaHostRegister`, no RDMA registration). Discussion: [vllm#42405](https://github.com/vllm-project/vllm/issues/42405). | our PR [vllm#70698](https://github.com/vllm-project/vllm/pull/70698) (open). In service since 11-21 |
| Local: CPU→GPU load ordering in `SimpleCPUOffloadWorker` | 1 (`simple_kv_offload/worker.py`) | A CPU-tier load can overwrite blocks that a still-queued MTP draft forward of a finished request is reading ([vllm#59768](https://github.com/vllm-project/vllm/issues/59768)). Records a compute event before each step's forward and makes loads wait on it. No measurable speed cost. | local. In service since 11-27, replacing `--max-num-inflight-kv-loads 2` |
| Local: no padding in the b12x W4A16 MoE path | 2 (vLLM `quantization/utils/b12x_moe.py`, FlashInfer `experimental/b12x/moe/_shared/kernels/w4a16/kernel.py`), enabled by `NOPAD_ALIGN=32` and `B12X_K32_TILES=1` | vLLM rounds each rank's expert intermediate size up to a multiple of 64 (160 → 192 here) because the FlashInfer kernel only has K tiles of 64 and 128. The vLLM patch makes the alignment 32, and the FlashInfer patch adds two tile shapes with K = 32 and lets them pass the fit check. Measured over 4 alternated groups: single +6.2%, 8-way +5.7%, cold 60K TTFT −3.6%, and 3.9 GB more free memory per card. The register counts for the new tiles are a safe 255, not tuned. **Correction (11-29):** the first version gave wrong prefill results (wikitext-2 NLL 1.534 vs 1.421 padded), because at K = 32 the activation shared-memory swizzle spills into the next row once route blocks reach 16 rows. The FlashInfer file now includes a one-line fix, NLL 1.4206. The speed numbers in this row are from the first version. A clean A/B of the fixed version plus an N tail for FC1 against padding (11-29): single stream +5.1%, 8-way +8.1%, 4 GB more free memory per card ([`llm-inference-bench/pc2/nopad-2026-11-28`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/nopad-2026-11-28)). | swizzle fix upstream as [flashinfer#10147](https://github.com/flashinfer-ai/flashinfer/pull/10147), the unpadded tiles and the FC1 N tail as [flashinfer#10148](https://github.com/flashinfer-ai/flashinfer/pull/10148) (both open). Fixed version in service since 11-29 |
| Local: small TP all-gathers over FlashInfer PCIe IPC | 2 (`distributed/device_communicators/cuda_communicator.py`, `flashinfer_pcie_ipc_all_reduce.py`), enabled by `D7_AG_MAXB=2097152` | vLLM's own custom all-gather turns itself off on more than two PCIe-only GPUs, so every `tensor_model_parallel_all_gather` here went through NCCL: about 10 per decode step, 15–80 µs each (logits `[M, 62080]` and the MTP drafter's `[M, 640]` and `[M, 4, 640]`). FlashInfer 0.7.6 already ships `PcieIpcAllGatherWorkspace`, but vLLM does not call it for TP. The patch sends gathers of at most 2 MB per rank through it, viewed as bf16 (it moves opaque 16-byte packs, so any dtype is bit-exact), and leaves larger ones on NCCL, as [vllm#65359](https://github.com/vllm-project/vllm/issues/65359) found larger IPC gathers can be slower. The workspace is created next to the PCIe IPC all-reduce one and rebound with it around graph capture. Seed launch policy, not tuned. Measured: decode step −2.5% (5.765 → 5.621 ms over 3 alternated restarts each). Related upstream work: [vllm#68432](https://github.com/vllm-project/vllm/pull/68432) (EP AG/RS) and [vllm#59730](https://github.com/vllm-project/vllm/pull/59730) (small gathers via the custom all-gather). | local. In service since 12-08 |
| Local: n-gram embedding all-reduce over PCIe IPC | 1 (`models/qwen4_exp/common/ngram_embedding.py`), enabled by `D7_PLEAR=1` | The per-step all-reduce of the n-gram embedding rows has a width other than the hidden size, so the FlashInfer PCIe IPC all-reduce declines it and it runs as an NCCL tree all-reduce (about 34 µs). Viewing it as `[-1, 2560]` lets IPC take it. Each row has one owner rank and zeros elsewhere, so the sum is exact. Measured about −0.6%, kept as part of the stack below. | local. In service since 12-08 |
| [vllm#72079](https://github.com/vllm-project/vllm/pull/72079) | 1 (`models/qwen4_exp/nvidia/ops/hc.py`) | One tile per stream and scalar injection in `hc_combine_norm`. Merged upstream after our image. Measured about −0.5%. | merged on main. In service since 12-08 |
| Local: decode kernels for hyper-connections, small linears and the shared-expert gate | 2 new modules (`d7opt.py`, `d7pre.py`) and changes to `hyperconnection.py`, `kernels/linear/mxfp8/b12x.py`, `models/qwen3_moe.py`. Enabled by `D7_PDL=1 D7_HC8=1 D7_SMALLLIN=1 D7_SMALLLIN_MAXW=163840 D7_SHGATE=1` | (1) The hyper-connection down/up projections read a second copy of their weights in FP8 with one scale per row, for 1 ≤ M ≤ 16, through Triton split-K kernels with PDL: −2.9% per step. bf16 versions of the same kernels lost to the existing CuTe kernels once weights were cold in L2, so only fewer bytes helped. Prefill still uses the bf16 weights, which costs about 650 MiB per card. (2) MXFP8 linears with at most 163,840 weight elements (only GDN `in_proj_ba`, N = 24) keep a dequantized bf16 copy and run a bf16 GEMV for M ≤ 32, instead of a quantize kernel plus a b12x GEMM: −1.7% more. FP8 times a power-of-two scale is exact in bf16, and the activations are no longer quantized. (3) The shared-expert gate GEMV, sigmoid and multiply as one kernel: exact, not on the critical path. Together −4.6% per step, quality unchanged. Upstream [vllm#72110](https://github.com/vllm-project/vllm/pull/72110) and [#72279](https://github.com/vllm-project/vllm/pull/72279) work on FP8 HC weights for SM100. `d7opt.py` still holds some knobs for variants we measured and dropped, all off by default. | local, not sent upstream. In service since 12-07 |
| Local: HC small-M kernel on SM120 | 1 (`models/qwen4_exp/nvidia/hyperconnection.py`) | The hyper-connection up/gate-mix step has a small-M kernel that upstream enables only on SM90 and SM100, though its support check accepts SM80 and newer. It uses only `mma.sync` bf16, `cp.async` and PDL. Enabling it on SM120 for M ≤ 16: decode step −2.2% at 2K, 32K and 100K context. Upstream's own small-M tests pass on SM120. The `HC120_SMALL_M_MAX` env var in the diff is a test knob (32 measured the same as 16). | local, not sent upstream yet. In service since 12-03 |

That is 24 files. The diffs against the image are in [`llm-inference-bench/pc2/recipe-2026-12-08`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/recipe-2026-12-08) (`port1b7d.diff`, `hc120.diff`, `phase_split.py`, and `speed1208.diff` for the 12-07 and 12-08 changes, applied in that order). The `D7_` prefix of the environment variables, the `d7opt.py` and `d7pre.py` module names and the `torch.ops.d7` namespace are only our label for the round of kernel work that started on 12-07. Every `D7_` variable is off unless set. How the 11-28 set was built is in [`pc2/fast-2026-11`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/fast-2026-11) and [`pc2/nopad-2026-11-28`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/nopad-2026-11-28).

**Upgrading.** On 12-03 we moved the patches from `8586ccb` to `1b7ddf0ef7` by applying each "old image → our file" diff onto the new image's copy. 9 of 16 files were unchanged upstream and the other 7 applied cleanly. Decode step time went down 2.3% from the newer nightly alone, with quality unchanged. Cold 60K prefill is the same as before (4.23 s vs 4.24–4.31 s). An earlier attempt on `de7cf7f` (11-27) had been 3.7% slower in cold prefill. The cause was a GDN prefill change upstream ([vllm#69401](https://github.com/vllm-project/vllm/pull/69401)), and our fix is [vllm#70703](https://github.com/vllm-project/vllm/pull/70703) (open). On that older nightly it gave cold 60K TTFT −3.3%. On current main, single long prompts no longer reach the affected route at 8192-token chunks, and the PR's measured gain is 3.6% lower time to finish two concurrent cold prefills that share one step.

## Model

| Setting | Value | Why |
|---|---|---|
| Checkpoint | NVFP4 checkpoint (NVFP4 experts, MXFP8 linear layers), with the BF16 vision tower swapped in | The quantized vision tower (FP8 attention + W4A16 MLP) fails the default TP "weights" encoder mode on TP4 (`features size is not multiple of 16`). The alternative, `--mm-encoder-tp-mode data`, costs about 1% (measured −1.1% single, −0.7% 8-way). The BF16 tower uses 0.09 GiB less per card and keeps the original precision. |
| `--quantization modelopt_mixed` | | Mixed NVFP4 / MXFP8 checkpoint |
| `--served-model-name` | anything | The bench scripts default to `vllm/qwen3.8-flash-next` |

## Parallelism and scheduling

| Flag | Why |
|---|---|
| `--tensor-parallel-size 4` | The weights (19.6 GiB per card) don't fit on fewer cards with room for 524K of KV. |
| `--async-scheduling` | Overlaps scheduling with the forward pass. |
| `--max-num-seqs 8` | Our workload runs a single request 85% of the time and 4 or more only 4% of the time. Decode CUDA graphs are captured for 1, 2, 3, 4, 6 and 8 requests. |
| `--max-num-batched-tokens 8192` | Measured against 4096 (11-28): cold 60K TTFT −3.6%, 16K prefill +2.6%, decode unchanged. Earlier, 4096 against 2048 had cut cold 60K TTFT by 32% (6.8 → 4.65 s). |

## Context and position encoding

```
--max-model-len 524288
--hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
```

The override must be nested under `text_config`. The top-level form starts without a warning and does nothing (see LESSONS). The override replaces the whole `rope_parameters` dict, so it repeats the model's own M-RoPE fields. The speculative config repeats `max_model_len` so the MTP drafter gets the same window.

## KV cache

| Flag | Why |
|---|---|
| `--kv-cache-dtype fp8` | Halves KV size. Quality checked on needle and long-context tests. |
| `--kv-cache-memory 5000000000` | 619,343 tokens, 1.18× one full-length request. Lowered from 6e9 on 12-07 and 12-08: the FP8 hyper-connection copy takes about 650 MiB per card, and after 12 hours of traffic free memory had drifted down by about 0.5 GB. With 5e9 we see 1.1–1.25 GB free per card after a benchmark run. Before that: 742,617 tokens, 1.42× one full-length request. A fixed size skips memory profiling, so it reserves no headroom. We lowered it from 6.5e9 when we moved to 8192-token prefill chunks, to keep headroom for their larger activations. It leaves 1.9 GB free per card after start and about 1.0 GB after a benchmark run. |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | A 512 MiB QSA-indexer workspace OOMed on a card that had 400 MB free plus 543 MB in fragments. No OOM since. Needs the local patch above. |
| `--enable-prefix-caching` | Agent turns resend 100K+ tokens of history and add ~3K. |
| `--kv-offloading-backend native --kv-offloading-size 56` + `VLLM_USE_SIMPLE_KV_OFFLOAD=1` | 56 GB host-RAM tier (14 GB per rank). Measured: a 52,800-token prefix evicted from the GPU comes back in 0.4–0.5 s instead of a 4.3 s prefill. Over 281 agent requests: 89.4% of prompt tokens hit the GPU cache, 4.9% the CPU tier, 5.7% were recomputed. |
| `--enable-prompt-tokens-details` | Reports cached tokens per request, which is how we measure the above. |

## Speculative decoding

```
--speculative-config '{"method":"qwen4_exp_mtp","num_speculative_tokens":3,"max_model_len":524288,"moe_backend":"b12x","draft_sample_method":"probabilistic","draft_lm_head_quantization":"nvfp4"}'
```

**Two settings (12-08 config).** `serve-2026-12-08.sh` takes `DRAFTS=3` (default) or `DRAFTS=4`, and nothing else changes. The 12-23 `serve.sh` runs 3 drafts only, because its draft and sampling changes were only measured at 3. The speed table in the README shows both. Use 4 only when nearly all output is JSON or another fixed format.

| | 3 drafts | 4 drafts |
|---|---|---|
| Decode step at 2K context | 5.91 ms | 6.51 ms |
| Best for | agent turns, chat, explanations, writing | JSON, structured extraction, fixed templates |
| Agent replay, paired over 240 requests | **+6.0%** (95% CI +2.4% to +10.0%) | baseline |
| Structured JSON single stream | 681 tok/s | **761 tok/s** |
| Quality gate (GSM8K 250 / wikitext ppl / needle) | 96.8 / 5.388 / 6/6 | 97.6 / 5.412 / 6/6 |

Switching means a restart (about 5 minutes here), because the draft count is fixed when the engine starts and both settings don't fit on the cards at once.

- **Draft count history.** This is the setting we changed most often:
  - 11-21: 4 drafts was −3% single and −2 to −7% at 8-way, so we used 3.
  - 11-28: on the unpadded MoE kernel, 4 drafts was +12.8% on structured JSON single stream, +5% at 8-way, and +5.7% on 8 everyday prompts at temperature 0. We switched to 4.
  - 12-04: we replayed agent-shaped traffic with both settings, same prompts, 240 request pairs. 3 drafts was **+6.0% (95% CI +2.4% to +10.0%)**. A same-config control on two days differed by 1.2%. Structured JSON still favors 4 (761 vs 681 tok/s single), because it accepts 3.9 tokens per step and agent traffic accepts about 1.3. We serve an agent, so we went back to 3.
  - A 3-draft step is 9.3% shorter than a 4-draft step here (5.91 vs 6.51 ms at 2K context). The fourth draft only pays off when it is usually accepted.
- `draft_lm_head_quantization: nvfp4`: measured +1.2% single, +2.4% 8-way. FP8 also works with our fix at the same speed. That fix is now part of [vllm#74668](https://github.com/vllm-project/vllm/pull/74668) (open), which replaced our [vllm#70709](https://github.com/vllm-project/vllm/pull/70709) (closed).

## Kernels and compilation

| Setting | Why |
|---|---|
| `--moe-backend b12x --linear-backend b12x` | SM120 kernels. Without b12x linear layers: −4 to −5%. |
| `VLLM_B12X_MOE_FP4_FORCE_A16=1` | MoE experts as W4A16. Part of the 11-21 baseline, not re-measured on its own since. |
| `B12X_W4A16_SMALL_M_OCCUPANCY=2` | Two CTAs per SM for small-M W4A16 MoE calls. Measured +4.3% single stream on 11-28 with the unpadded width (160) and the first no-padding kernel, not re-measured since. Its kernel-level effect depends on the call shape: on the padded width (192) it is slower at a single stream, so don't set it without the no-padding patch. |
| `--quantization-config '{"linear":{"phase":{"decode":"mxfp8","prefill":"mxfp8"}}}'` | MXFP8 activations in both phases (needs the phase patches). Unquantized decode activations measured the same. |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8],"prefill_cudagraph_capture_token_sizes":[128,256,...,2048]}'` (every 128 tokens, full list in `serve.sh`) | Full graphs for decode, and graphs for prefill chunks up to 2048 tokens. Without prefill graphs a short prompt waits on host-side kernel launches: about 0.17 s to first token for anything from 49 to 2,300 tokens. Measured against no prefill graphs: 1.5K prompt 0.165 → 0.128 s with sizes [512, 2048]. Every 128 tokens then gave 0.6K 0.117 → 0.051 s and 1.2K 0.124 → 0.089 s, for 1.2 GiB of graph memory per card (0.37 GiB more than [512, 2048]). Decode speed unchanged. The model defaults to breakable graphs, so torch.compile is off. Turning it on was −2.7% single and −4.5% 8-way. |
| `VLLM_USE_DEEP_GEMM=0`, `VLLM_MOE_USE_DEEP_GEMM=0` | DeepGEMM targets SM90/SM100. Keep it out of kernel selection. |
| `VLLM_GDN_FUSE_IN_PROJ=1` | Carried over from the community recipe, not separately measured. |

## Communication (PCIe only)

| Setting | Why |
|---|---|
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`, `VLLM_CUSTOM_AR_ALLOW_PCIE=1` | Upstream disables custom all-reduce on more than two PCIe-only GPUs. Plain v0.32 without it (and without SM120 GEMM tuning) decoded 20–33% slower than the community image. We did not separate the two causes. FlashInfer's PCIe IPC all-reduce was 4% faster than b12x's. |
| `NCCL_PROTO=Simple` | Carried over from the community recipe. Measured +1.5% on 11-20. `NCCL_PROTO=LL` was 18% slower. |
| `D7_AG_MAXB=2097152`, `D7_PLEAR=1` | Small all-gathers and the n-gram embedding all-reduce over FlashInfer PCIe IPC instead of NCCL (patches above). −2.5% and about −0.6% per step. |
| (removed) `VLLM_CUSTOM_ALL_GATHER=1` | Carried over from the community recipe. This vLLM does not know the variable and logs a warning for it, so it never did anything. |
| `VLLM_DISABLE_EAGLE_BLOCK_DROP=1` | Carried over. Has no effect on nightlies after vllm#66234 (block dropping removed). |

## Serving features

```
--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
--engram-config '{"cpu_offload": true}'
```

The n-gram embedding table (26.9 GiB) lives in pinned host RAM. With the 56 GB KV tier, that is why 128 GB of host memory is not optional.

## Per-GPU memory (31.40 GiB visible)

| Item | GiB |
|---|---|
| CUDA context, NCCL | ~1.5 |
| Weights (no MoE padding, 22.78 with it) | 19.57, plus about 0.6 for the FP8 hyper-connection copy |
| KV cache (fp8, 619,343 tokens) | 4.66 |
| CUDA graphs (decode + 16 prefill sizes) | 1.22 |
| Activations, allocator cache and free | ~3.5, of which 1.0–1.9 free |

The 95 GiB checkpoint by component: MoE experts 59.9, n-gram embedding 26.9 (host RAM), GDN 2.0, MTP 1.5, hyper-connections 1.2, embedding 1.2, lm_head 1.2, QSA attention 0.6, vision 0.3.

## Host and GPU settings

- PCIe: BAR1 resized to 32 GiB per card at boot, ACS off on the switch (see the hardware repo).
- GPU memory clock +2000 MHz on all cards: +2.5% aggregate decode when measured on 10-30. +2500 and +3000 gave nothing more.
- GPU core clocks: tuned so all four cards run at the same frequency under load. See [`CLOCKS.md`](CLOCKS.md).
- Host RAM at DDR4-3200, not its XMP 3600: at 3600, memtester found bit-33 flips that had already crashed git and the compiler.
- Persistence mode on.

## Tried and dropped

| Change | Result |
|---|---|
| Batch-sharded sampling (vllm#61018) | +4.8% at 8-way alone, +0.9% on top of the NVFP4 draft head, −2.8% single |
| torch.compile, all-reduce/RMSNorm fusion | −2.5 to −4.5% |
| b12x PCIe all-reduce | −4% vs FlashInfer PCIe IPC |
| bf16 Triton split-K kernels for the hyper-connection projections (12-07) | 30–40% faster in a microbenchmark with weights hot in L2, 3% slower in the real decode step. The existing CuTe kernels are already near memory bandwidth |
| SiLU writing straight into b12x's zero-padded down-projection input | b12x requires a contiguous input and rejects it at startup |
| Small-linear bf16 GEMV threshold at 1.1M weight elements (adds the shared-expert layers) | no further gain, 120 MiB less free memory |
| `HC120_SMALL_M_MAX=32` (12-08 re-test) | same step time as 16 |
| Prefill chunk 6144 / 3072 (against 4096) | −5% at 8-way / +3 s TTFT |
| Quantized vision tower with `--mm-encoder-tp-mode data` | works, ~1% slower than BF16 vision |
| `--enable-cumem-allocator` (to allow `expandable_segments` without a patch) | OOM at weight load |
| `--max-num-inflight-kv-loads 2` | Used 11-25 → 11-27 as a mitigation for vllm#59768, replaced by the load-ordering fix |
| M-RoPE cache sizing ([vllm#62409](https://github.com/vllm-project/vllm/pull/62409)) | In service 11-27 to 11-29. With YaRN the cache already has 524,288 rows and covers the whole window, so this model does not need it, and it doubles the cache |
| Prefill CUDA graph at 4096 tokens ([512, 2048, 4096]) | Slower than no graph above 2K: 3K prompt +40%, 12K +18%, cold 60K +15% (the 60K chunks fill the graph exactly, so it is not padding waste) |
| Default prefill graph sizes | OOM at startup with the padded MoE weights |
| Prefill graphs every 256 tokens to 2048 | Works. Every 128 is 12–16% faster on 0.3K–0.6K prompts for about 0.3 GiB more |
| Dense GEMM tile / split-K overrides chosen by microbenchmark (12-03) | −3% in isolation, +1.1% to +1.5% slower in the engine |
| Adaptive verification ([vllm#71326](https://github.com/vllm-project/vllm/pull/71326)) | Step −0.5%, but acceptance fell to 0.23 per step and JSON single stream −42% |
| Sparse draft top-k 64 ([vllm#69276](https://github.com/vllm-project/vllm/pull/69276)) | +1.8% step time, net −1% to +3% at 3 drafts. Not used |
| ReplaySSM ([vllm#69775](https://github.com/vllm-project/vllm/pull/69775)) | Needs two local fixes to start with MTP on this model, then +3.5% slower step: it forces the Triton GDN spec-decode path |
| DFlash2 drafter ([vllm#66787](https://github.com/vllm-project/vllm/pull/66787) + [vllm#70653](https://github.com/vllm-project/vllm/pull/70653)) | Acceptance about 0.08 per step. Cause not found yet |
| Scheduler and IPC changes (#71075, #54406, #68441, #68445), IRQ placement, `B12X_AUTOTUNE_EXHAUSTIVE=1` | No change at a single stream |

The 12-03/04 rows come from about 30 configurations tested against an agent-workload replay, written up in [`llm-inference-bench/pc2/bench-2026-12-04`](https://github.com/Harry-2546/llm-inference-bench/tree/master/pc2/bench-2026-12-04).
