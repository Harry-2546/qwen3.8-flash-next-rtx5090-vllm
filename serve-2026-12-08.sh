#!/bin/bash
# Qwen3.8-Flash-Next (NVFP4 checkpoint, BF16 vision tower) on 4x RTX 5090, TP4, 524K context.
# Production configuration as of 2026-12-08. RECIPE.md explains every flag.
#
# PATCH_DIR must hold the 24 patched files: 22 under PATCH_DIR/vllm/... and PATCH_DIR/flashinfer/...
# at their site-packages paths, plus d7opt.py and d7pre.py at the top. build_patches-2026-12-08.sh makes them
# from the unmodified image and llm-inference-bench/pc2/recipe-2026-12-08:
#   ./build_patches-2026-12-08.sh ~/qwen-patches /path/to/llm-inference-bench/pc2/recipe-2026-12-08
#
# Host: ~125 GiB RAM visible (27 GiB pinned n-gram embedding + 56 GB CPU KV tier), persistence mode on.
set -euo pipefail
IMG=vllm/vllm-openai:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84
SITE=/usr/local/lib/python3.14/dist-packages
PATCH_DIR="${PATCH_DIR:?set PATCH_DIR to the directory holding the 24 patched files}"
MODEL="${MODEL:?set MODEL to the model directory, as seen inside the container under /root/.cache/huggingface}"
NAME="${NAME:-qwen-flash-next}"
PORT="${PORT:-8036}"
DRAFTS="${DRAFTS:-3}"   # MTP draft tokens: 3 for agent/chat traffic, 4 for mostly-JSON output (RECIPE.md)
CTX=524288   # YaRN x2 over the 262,144-token native window, for the model and the drafter

MOUNTS=()
while IFS= read -r -d '' f; do
  rel="${f#"$PATCH_DIR"/}"; MOUNTS+=(-v "$f:$SITE/$rel:ro")
done < <(find "$PATCH_DIR/vllm" "$PATCH_DIR/flashinfer" -name '*.py' -print0; printf '%s\0' "$PATCH_DIR/d7opt.py" "$PATCH_DIR/d7pre.py")
[ "${#MOUNTS[@]}" -eq 48 ] || { echo "expected 24 patched files in $PATCH_DIR, got $((${#MOUNTS[@]}/2))"; exit 1; }

# Compile/tuning caches survive container restarts. b12x tunes kernels on first use.
CACHE="${CACHE:-$HOME/.cache/qwen-flash-next}"
mkdir -p "$CACHE"/{flashinfer,triton,vllm}
MOUNTS+=(-v "$CACHE/flashinfer:/root/.cache/flashinfer" -v "$CACHE/triton:/root/.triton" -v "$CACHE/vllm:/root/.cache/vllm")

# 3 drafts: +6% over 4 on agent traffic (paired). 4 drafts: +12% on structured JSON. See RECIPE.
[ "$DRAFTS" = 3 ] || [ "$DRAFTS" = 4 ] || { echo "DRAFTS must be 3 or 4"; exit 1; }
SPEC="{\"method\":\"qwen4_exp_mtp\",\"num_speculative_tokens\":$DRAFTS,\"max_model_len\":$CTX,\"moe_backend\":\"b12x\",\"draft_sample_method\":\"probabilistic\",\"draft_lm_head_quantization\":\"nvfp4\"}"
# Decode graphs for 1-8 requests. Prefill graphs every 128 tokens up to 2048 (4096 was slower than none).
GRAPHS='{"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8],"prefill_cudagraph_capture_token_sizes":[128,256,384,512,640,768,896,1024,1152,1280,1408,1536,1664,1792,1920,2048]}'
# Must be nested under text_config: a top-level rope_parameters override is silently ignored.
YARN='{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}'

docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc host --shm-size 64m --ulimit memlock=-1:-1 -p "$PORT":8000 \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_USE_SIMPLE_KV_OFFLOAD=1 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=1 \
  -e NOPAD_ALIGN=32 -e B12X_K32_TILES=1 \
  -e B12X_W4A16_SMALL_M_OCCUPANCY=2 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 -e VLLM_CUSTOM_AR_ALLOW_PCIE=1   -e D7_AG_MAXB=2097152 -e D7_AG_LOG=0 -e D7_PLEAR=1   -e D7_PDL=1 -e D7_HC8=1 -e D7_SMALLLIN=1 -e D7_SMALLLIN_MAXW=163840 -e D7_SHGATE=1 \
  -e NCCL_PROTO=Simple \
  -e VLLM_DISABLE_EAGLE_BLOCK_DROP=1 -e VLLM_MOE_USE_DEEP_GEMM=0 -e VLLM_USE_DEEP_GEMM=0 \
  -e VLLM_GDN_FUSE_IN_PROJ=1 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -v "${HF_HOME:-$HOME/.cache/huggingface}":/root/.cache/huggingface \
  "${MOUNTS[@]}" \
  --entrypoint vllm "$IMG" serve \
  --model "$MODEL" --served-model-name "${SERVED_NAME:-vllm/qwen3.8-flash-next}" \
  --host 0.0.0.0 --port 8000 \
  --quantization modelopt_mixed \
  --tensor-parallel-size 4 --async-scheduling --max-num-seqs 8 \
  --max-model-len "$CTX" --hf-overrides "$YARN" \
  --kv-cache-dtype fp8 --kv-cache-memory 5000000000 \
  --kv-offloading-size 56 --kv-offloading-backend native \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --engram-config '{"cpu_offload": true}' \
  --compilation-config "$GRAPHS" \
  --speculative-config "$SPEC" \
  --moe-backend b12x --linear-backend b12x \
  --max-num-batched-tokens 8192 \
  --quantization-config '{"linear":{"phase":{"decode":"mxfp8","prefill":"mxfp8"}}}'

echo "started $NAME on :$PORT (first start takes ~5 min, longer while b12x tunes kernels)"
