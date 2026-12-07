#!/usr/bin/env bash
# Target-first GPT-2 member (megayak's lm_member.py, patched for this machine), seed 1234.
# 1) self-check, 2) full run (replica on the original 20k rows, folds 0-4, then a full-data refit).
# Resumable: re-running this script continues from the last finished epoch / fold.
# Keeps the laptop from sleeping while it runs. Log: work/lm/out/lm_s1234/run.log
set -euo pipefail
cd "$(dirname "$0")"
export SEED=1234 TAG=lm_s1234
PY=../.venv/bin/python  # the repo's environment
$PY lm_member.py check
exec systemd-inhibit --what=sleep:idle --who=fraud-lm --why="GPT-2 training" \
    $PY lm_member.py run --folds 0,1,2,3,4,all
