#!/usr/bin/env bash
# ./scripts/ppe.sh <command>  (= python -m ppe ...). Other experiment folders are only imported / read.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
E=$PWD/..
export PYTHONPATH="$PWD/src:$E/syscall_semantic_graph/src:$E/loso_unseen_attack/src:$E/round4/src:$E/src"
export LOSO_OUT="$PWD" R4_OUT="$PWD/_r4_out"
exec "$PY" -m ppe "$@"
