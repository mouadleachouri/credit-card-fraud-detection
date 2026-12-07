#!/usr/bin/env bash
# converged-stack re-checks, run one after another on the GPU
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/lib"
PY=.venv/bin/python
mkdir -p work/logs
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f --C 0.02,0.03,0.05 --tag _all > work/logs/stackg_all.txt 2>&1
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f,me:mlpte_s3,dh: --gap 0.012 --C 0.02,0.03,0.05 --tag _g12 > work/logs/stackg_g12.txt 2>&1
$PY stacking/stack_gpu.py --exclude am:sameer_glm10f,me:mlpte_s3,dh: --gap 0.005 --C 0.02,0.03,0.05 --tag _g05 > work/logs/stackg_g05.txt 2>&1
C=0.03 $PY stacking/l2_extra.py "both=dv:llr_std|lse_mean|ll0_mean+mj:llr_std|lse_mean|ll0_mean,fld=mj:F,lse=dv:lse_mean+mj:lse_mean" > work/logs/l2_extra.txt 2>&1
