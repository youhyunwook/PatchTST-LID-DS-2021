#!/usr/bin/env bash
# P2 full grid (resumable). nohup setsid ./scripts/run_all.sh > run_all.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
P="${PARALLEL:-3}"
./scripts/ppe.sh train --seeds 42 --sources pt_mean pt_lin mamba pt_lin_p4 pt_lin_ov --parallel "$P"
./scripts/ppe.sh train --seeds 43 44 --sources pt_mean pt_lin mamba --parallel "$P"
./scripts/ppe.sh report || true
echo "[$(date '+%F %T')] all done"
