#!/bin/bash
# Qwen3.8-Flash-Next (NVFP4 checkpoint, BF16 vision tower) on 4x RTX 5090, TP4, 524K context.
# Production configuration as of 2026-12-23. RECIPE.md explains the flags, JOURNEY.md the changes.
#
# PATCH_DIR must hold the 73 files build_patches.sh makes from the unmodified image and
# llm-inference-bench/pc2/recipe-2026-12-23:
#   ./build_patches.sh ~/qwen-patches /path/to/llm-inference-bench/pc2/recipe-2026-12-23
# That is 60 files under vllm/ and 3 under flashinfer/ (mounted at their site-packages paths),
# 6 modules and the d73k package (mounted at the top of site-packages), and d17fi/ (our copy of
# FlashInfer's PCIe IPC all-reduce CUDA sources, mounted at /d17fi and JIT-built from there).
# The 12-08 configuration, with the 3/4-draft switch, is serve-2026-12-08.sh.
#
# Host: ~125 GiB RAM visible (27 GiB pinned n-gram embedding + 56 GB CPU KV tier), persistence mode on.
set -euo pipefail
IMG=vllm/vllm-openai:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247
SITE=/usr/local/lib/python3.14/dist-packages
PATCH_DIR="${PATCH_DIR:?set PATCH_DIR to the directory build_patches.sh made}"
MODEL="${MODEL:?set MODEL to the model directory, as seen inside the container under /root/.cache/huggingface}"
NAME="${NAME:-qwen-flash-next}"
PORT="${PORT:-8036}"
CTX=524288   # YaRN x2 over the 262,144-token native window, for the model and the drafter

MOUNTS=()
while IFS= read -r -d '' f; do
  rel="${f#"$PATCH_DIR"/}"; MOUNTS+=(-v "$f:$SITE/$rel:ro")
done < <(find "$PATCH_DIR/vllm" "$PATCH_DIR/flashinfer" -name '*.py' -print0)
for m in d7opt.py d7pre.py d50k.py d73.py d75k.py d100k.py d73k; do
  MOUNTS+=(-v "$PATCH_DIR/$m:$SITE/$m:ro")
done
MOUNTS+=(-v "$PATCH_DIR/d17fi:/d17fi:ro")
[ "${#MOUNTS[@]}" -eq 142 ] || { echo "expected 71 mounts from $PATCH_DIR, got $((${#MOUNTS[@]}/2))"; exit 1; }

# Compile/tuning caches survive container restarts. b12x tunes kernels on first use, and the
# D17/D60 all-reduce is JIT-built into the FlashInfer cache on the first start.
CACHE="${CACHE:-$HOME/.cache/qwen-flash-next}"
mkdir -p "$CACHE"/{flashinfer,triton,vllm}
MOUNTS+=(-v "$CACHE/flashinfer:/root/.cache/flashinfer" -v "$CACHE/triton:/root/.triton" -v "$CACHE/vllm:/root/.cache/vllm")

# 3 MTP drafts. The drafter drafts from the first 65,536 vocabulary rows, its later steps reuse the
# first step's sparse-attention top-k, and the target verifies with block verification.
SPEC="{\"method\":\"qwen4_exp_mtp\",\"num_speculative_tokens\":3,\"max_model_len\":$CTX,\"moe_backend\":\"b12x\",\"draft_sample_method\":\"probabilistic\",\"draft_lm_head_quantization\":\"nvfp4\",\"draft_token_map_static_rows\":65536,\"index_share_for_mtp_iteration\":true,\"rejection_sample_method\":\"block\"}"
# Decode graphs for 1-8 requests (the drafter follows the same list). Prefill graphs every 128 tokens up to 2048.
GRAPHS='{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8],"prefill_cudagraph_capture_token_sizes":[128,256,384,512,640,768,896,1024,1152,1280,1408,1536,1664,1792,1920,2048]}'
# Must be nested under text_config: a top-level rope_parameters override is silently ignored.
YARN='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'

# Every D* switch is off unless set. Each line names the change, RECIPE.md has the table.
LOCAL=(
  -e NOPAD_ALIGN=32 -e B12X_K32_TILES=1                     # MoE without padding (160, not 192)
  -e D9_GDN_CP_MIN_TOKENS=4096                              # GDN context-parallel prefill from 4096 tokens
  -e D7_PDL=1 -e D7_HC8=1 -e D7_HC8PRE=1 -e D7_HC8_MAXM=32  # FP8 hyper-connection weights, decode and prefill
  -e D20_UPQ=1                                              # next GEMM's MXFP8 quantization fused into HC up
  -e D75_NW8=1 -e D76_SMALLBK=1                             # HC kernel tiles above / below 16 rows
  -e D7_SMALLLIN=1 -e D7_SMALLLIN_MAXW=163840               # bf16 GEMV for the tiny in_proj_ba
  -e D26_GEMV=1 -e D58_BK=1                                 # Triton MXFP8 GEMV for N=2560, K=1536 at M <= 32
  -e D7_SHGATE=1                                            # shared-expert gate in one kernel
  -e D10_LL_SM120=1 -e D47_LLMAX=32 -e D42_SPLITK=2,4       # low-latency router GEMM up to 32 rows
  -e D10_LMHEAD=nvfp4                                       # NVFP4 copy of the main lm_head
  -e D22_QSAFP8=1                                           # FP8 sparse-attention decode kernel
  -e D35_PLETP=1 -e D69_PLETP_SP=1                          # n-gram embedding projection split by rows
  -e D67_HCSP_AR=1                                          # all-reduce under HC sequence parallel prefill
  -e D73_LIN=1                                              # draft attention projections on a CuTe-DSL GEMM
  -e D54_EMPTY=1                                            # free load-time temporaries
  -e D7_AG_MAXB=2097152 -e D7_AG_LOG=0 -e D7_PLEAR=1        # small all-gathers and n-gram all-reduce over PCIe IPC
  -e D17_ARADD=1                                            # shared-expert add inside the all-reduce kernel
  -e D60_I8=1 -e D60_MINN=40960                             # int8 all-reduce for 16-32 rows
  -e D39_SPARSE=1 -e D43_FUSE=1                             # verify step samples from each rank's top 64
  -e D40_DRAFT=1 -e D40_K=20 -e D40_G=20                    # drafter keeps the exact global top 20
  -e D50_FILTER=1                                           # top-k/top-p over the kept candidates
  -e D100_L1=1 -e D100_L2=1 -e D100_L3=1 -e D100_L4=1 -e D100_L5=1 -e D100_L6=1 -e D100_M1=1 -e D100_M2=1  # bit-exact sampling-chain changes
)

docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc host --shm-size 64m --ulimit memlock=-1:-1 -p "$PORT":8000 \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_USE_SIMPLE_KV_OFFLOAD=1 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=1 \
  -e B12X_W4A16_SMALL_M_OCCUPANCY=2 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 \
  -e NCCL_PROTO=Simple \
  -e VLLM_MOE_USE_DEEP_GEMM=0 -e VLLM_USE_DEEP_GEMM=0 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  "${LOCAL[@]}" \
  -v "${HF_HOME:-$HOME/.cache/huggingface}":/root/.cache/huggingface \
  "${MOUNTS[@]}" \
  --entrypoint vllm "$IMG" serve \
  --model "$MODEL" --served-model-name "${SERVED_NAME:-vllm/qwen3.8-flash-next}" \
  --host 0.0.0.0 --port 8000 \
  --quantization modelopt_mixed \
  --tensor-parallel-size 4 --async-scheduling --max-num-seqs 8 \
  --max-model-len "$CTX" --hf-overrides "$YARN" \
  --kv-cache-dtype fp8 --kv-cache-memory 6700000000 \
  --mamba-ssm-cache-dtype bfloat16 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-hc-sp \
  --kv-offloading-size 56 --kv-offloading-backend native \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload": true}' \
  --compilation-config "$GRAPHS" \
  --speculative-config "$SPEC" \
  --moe-backend b12x --linear-backend b12x \
  --max-num-batched-tokens 8192 \
  --quantization-config '{"linear":{"phase":{"decode":"mxfp8","prefill":"mxfp8"}}}'

echo "started $NAME on :$PORT (first start takes ~5 min, longer while b12x tunes kernels and the all-reduce is JIT-built)"
