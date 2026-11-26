#!/usr/bin/env bash
# Start both servers on ONE GPU (Arctic 7B + 4B orchestrator fit on a 40-80 GB card), wait until healthy.
#   ARCTIC_QUANT=fp8 ORCH_QUANT=fp8 ./scripts/serve_all.sh      # for 24 GB cards
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/../logs"

QUANT="${ARCTIC_QUANT:-none}" GPU_UTIL="${ARCTIC_GPU_UTIL:-0.55}" "$here/serve_arctic.sh" \
  >"$here/../logs/arctic.log" 2>&1 & A=$!
# start the second server only after the first has allocated its memory (vLLM profiles free memory at startup)
wait_ready() { for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; sleep 2; done; return 1; }
wait_ready "${ARCTIC_PORT:-8001}" || { echo "Arctic failed to start; see logs/arctic.log" >&2; kill $A; exit 1; }
QUANT="${ORCH_QUANT:-none}" GPU_UTIL="${ORCH_GPU_UTIL:-0.25}" "$here/serve_orchestrator.sh" \
  >"$here/../logs/orchestrator.log" 2>&1 & O=$!
wait_ready "${ORCH_PORT:-8002}" || { echo "Orchestrator failed to start; see logs/orchestrator.log" >&2; kill $A $O; exit 1; }

echo "Both endpoints are up: Arctic :${ARCTIC_PORT:-8001}, orchestrator :${ORCH_PORT:-8002}"
trap 'kill $A $O 2>/dev/null || true' INT TERM
wait
