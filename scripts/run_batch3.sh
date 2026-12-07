#!/usr/bin/env bash
# shrink-toward-equal-weights variant of the converged stack (waits for batch 2 to finish)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/lib"
PY=.venv/bin/python
mkdir -p work/logs
while pgrep -f run_batch2.sh > /dev/null; do sleep 20; done
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f,me:mlpte_s3,dh: --center 1 --C 0.01,0.03,0.1 --tag _ctr > work/logs/stackg_ctr.txt 2>&1
