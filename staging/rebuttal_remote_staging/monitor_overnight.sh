#!/usr/bin/env bash
set -u

ROOT=/mnt/data/dzh/DualLoRA/rebuttal_20260725_night_001
CODE="$ROOT/code"
PYTHON=/home/ps/micromamba/envs/dzh/bin/python
LOG="$ROOT/logs/monitor.log"

while true; do
    "$PYTHON" "$CODE/aggregate_overnight.py"
    {
        echo "[$(date --iso-8601=seconds)]"
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
        tmux list-sessions -F '#{session_name}' 2>/dev/null | grep '^n23359_g' || true
    } >>"$LOG"
    if ! tmux list-sessions -F '#{session_name}' 2>/dev/null | grep -q '^n23359_g'; then
        break
    fi
    sleep 300
done

"$PYTHON" "$CODE/aggregate_overnight.py"
