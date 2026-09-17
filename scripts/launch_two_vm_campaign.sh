#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
host="${1:?Usage: bash scripts/launch_two_vm_campaign.sh a30|h100}"
mode=launch
if [[ "$host" == worker-* ]]; then
    mode=worker
    host="${host#worker-}"
fi
case "$host" in a30|h100) ;; *) echo "Invalid host: $host" >&2; exit 2;; esac
campaign=".runtime/campaigns/corrected-v2-20260917"
test -f "$campaign/manifest.json"
if [[ "$mode" == worker ]]; then
    code=0
    .venv/bin/python scripts/two_vm_campaign.py run --host "$host" --campaign "$campaign" >> "$campaign/launcher/$host.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$campaign/launcher/$host.exit.tmp"
    mv "$campaign/launcher/$host.exit.tmp" "$campaign/launcher/$host.exit"
    exit "$code"
fi
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
case "$host:$gpu" in a30:*A30*|h100:*H100*) ;; *) echo "Host/GPU mismatch: $host / $gpu" >&2; exit 2;; esac
session="fidelity-corrected-$host"
if tmux has-session -t "$session" 2>/dev/null; then
    echo "Queue already running: $session" >&2
    exit 1
fi
mkdir -p "$campaign/launcher"
# A fixed script path is safe inside tmux; the child owns its exit-code file.
tmux new-session -d -s "$session" "bash scripts/launch_two_vm_campaign.sh worker-$host"
echo "Started $session; status: .venv/bin/python scripts/two_vm_campaign.py status"
