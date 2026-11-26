#!/usr/bin/env bash
# Fetch the evaluation bundle used by OmniSQL / Arctic-Text2SQL-R1 (22 GB: BIRD, Spider, Spider2.0-SQLite,
# Spider-DK/Syn/Realistic, EHRSQL, ScienceBenchmark), then print benchmarks.yaml entries for it.
# Needs: pip install -U huggingface_hub   (and ~50 GB free disk)
set -euo pipefail
DEST="${1:-data}"
mkdir -p "$DEST"
huggingface-cli download seeklhy/OmniSQL-datasets data.zip --repo-type dataset --local-dir "$DEST"
unzip -q -n "$DEST/data.zip" -d "$DEST"
python "$(dirname "$0")/inspect_bundle.py" "$DEST"
