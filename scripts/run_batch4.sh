#!/usr/bin/env bash
# converged stack with the new public members (ss: sametsssx, nx: next2060 v3)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/lib"
PY=.venv/bin/python
mkdir -p work/logs
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f,me:mlpte_s3,dh: --C 0.03 --tag _v9 > work/logs/stackg_v9.txt 2>&1
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f,me:mlpte_s3,dh:,ss: --C 0.03 --tag _v9nx > work/logs/stackg_v9nx.txt 2>&1
