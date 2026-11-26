#!/usr/bin/env bash
# Serve Arctic-Text2SQL-R1 as an OpenAI-compatible endpoint with vLLM.
#
#   ./scripts/serve_arctic.sh                                   # 7B, bf16
#   MODEL=Snowflake/Arctic-Text2SQL-R1-14B ./scripts/serve_arctic.sh
#   QUANT=fp8 ./scripts/serve_arctic.sh                         # online FP8 (Hopper/Ada; weight-only on Ampere)
#   QUANT=bitsandbytes ./scripts/serve_arctic.sh                # online 4-bit, smallest memory, some quality loss
#   MODEL=./out/arctic-W4A16 QUANT=prequantized ./scripts/serve_arctic.sh   # output of scripts/quantize.py
#
# Do NOT enable a reasoning parser here: Arctic emits <think>…</think><answer>…</answer> in-text and the
# pipeline parses that itself.
set -euo pipefail

MODEL="${MODEL:-Snowflake/Arctic-Text2SQL-R1-7B}"
SERVED_NAME="${SERVED_NAME:-arctic}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
QUANT="${QUANT:-none}"                 # none | fp8 | bitsandbytes | prequantized (awq/gptq/compressed-tensors)
GPU_UTIL="${GPU_UTIL:-0.60}"           # fraction of GPU memory; lower it when sharing a GPU with the orchestrator
MAX_LEN="${MAX_LEN:-12288}"            # schema prompt + up to 4096 reasoning/answer tokens
TP="${TP:-1}"                          # tensor parallel size (use 2+ for the 32B model)
DTYPE="${DTYPE:-bfloat16}"
KV_DTYPE="${KV_DTYPE:-auto}"           # auto | fp8
MAX_SEQS="${MAX_SEQS:-32}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(serve "$MODEL" --served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT"
      --dtype "$DTYPE" --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL"
      --tensor-parallel-size "$TP" --max-num-seqs "$MAX_SEQS" --kv-cache-dtype "$KV_DTYPE")

case "$QUANT" in
  none|prequantized) ;;                # prequantized checkpoints carry their own quantization_config
  fp8|bitsandbytes)  args+=(--quantization "$QUANT") ;;
  *) echo "unknown QUANT=$QUANT (none|fp8|bitsandbytes|prequantized)" >&2; exit 2 ;;
esac

echo "+ vllm ${args[*]} $EXTRA_ARGS"
# shellcheck disable=SC2086
exec vllm "${args[@]}" $EXTRA_ARGS
