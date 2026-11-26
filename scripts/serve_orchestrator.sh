#!/usr/bin/env bash
# Serve the small tool-calling orchestrator (default: Qwen3.5-4B) with vLLM, OpenAI-compatible.
#
#   ./scripts/serve_orchestrator.sh
#   QUANT=fp8 ./scripts/serve_orchestrator.sh
#   # text-only Qwen3 fallback (no reasoning parser, hermes tool parser):
#   MODEL=Qwen/Qwen3-4B-Instruct-2507 TOOL_PARSER=hermes REASONING_PARSER= ./scripts/serve_orchestrator.sh
#
# The pipeline sends chat_template_kwargs={"enable_thinking": false} per request (config:
# orchestrator.extra_body) to keep latency inside the 30 s Learn budget.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
SERVED_NAME="${SERVED_NAME:-orchestrator}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"
QUANT="${QUANT:-none}"                 # none | fp8 | bitsandbytes | prequantized
GPU_UTIL="${GPU_UTIL:-0.25}"
MAX_LEN="${MAX_LEN:-16384}"
TP="${TP:-1}"
DTYPE="${DTYPE:-bfloat16}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"      # Qwen3.5 -> qwen3_coder ; Qwen3-*-2507 -> hermes
REASONING_PARSER="${REASONING_PARSER-qwen3}"   # set empty for models without <think> output
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(serve "$MODEL" --served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT"
      --dtype "$DTYPE" --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL"
      --tensor-parallel-size "$TP" --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
[[ -n "$REASONING_PARSER" ]] && args+=(--reasoning-parser "$REASONING_PARSER")

case "$QUANT" in
  none|prequantized) ;;
  fp8|bitsandbytes)  args+=(--quantization "$QUANT") ;;
  *) echo "unknown QUANT=$QUANT (none|fp8|bitsandbytes|prequantized)" >&2; exit 2 ;;
esac

echo "+ vllm ${args[*]} $EXTRA_ARGS"
# shellcheck disable=SC2086
exec vllm "${args[@]}" $EXTRA_ARGS
