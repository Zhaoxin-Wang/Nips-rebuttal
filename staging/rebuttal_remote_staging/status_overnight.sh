#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_night_001

echo "=== GPU ==="
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader
echo "=== TMUX ==="
tmux list-sessions -F '#{session_name} #{session_attached} #{session_windows}' 2>/dev/null | grep '^n23359_g' || true
echo "=== LATEST EVENTS ==="
for log in "$ROOT"/logs/*.log; do
    [[ -f "$log" ]] || continue
    echo "--- $(basename "$log")"
    tail -n 3 "$log"
done
echo "=== RESULTS ==="
find "$ROOT/results" -maxdepth 2 -type f \
    \( -name 'latest_result.json' -o -name 'final_summary.json' \) \
    -print | sort
