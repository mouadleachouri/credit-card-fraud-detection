#!/usr/bin/env bash
# GLM boost with a converged GLM stage (same caches as glmboost_cnt_pool_joint)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/lib"
PY=.venv/bin/python
mkdir -p work/logs
CA=cache_te,cache_digit,cache_digit2,cache_cnt,cache_pooled,cache_joint
TOL=1e-7 $PY models/train_glmboost.py glmb_joint_conv_C0.01 0.01 $CA > work/logs/glmconv_c01.txt 2>&1
TOL=1e-7 $PY models/train_glmboost.py glmb_joint_conv_C0.003 0.003 $CA > work/logs/glmconv_c003.txt 2>&1
