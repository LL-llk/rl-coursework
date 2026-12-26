#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
PY=/root/autodl-tmp/rl-coursework/env/bin/python
export CUDA_VISIBLE_DEVICES=
while pgrep -f scripts/queues/delay_study.sh > /dev/null; do sleep 20; done
for a in a2c a2ctr; do $PY scripts/launch_grid.py configs/openai_tune_$a.yaml --out results/raw/openai_tune --jobs 22 || exit 1; done
$PY scripts/select_baseline.py && $PY scripts/archive_superseded.py || exit 1
$PY scripts/launch_grid.py configs/openai_a2c_cem.yaml --out results/raw/openai_fig3 --jobs 22 --seeds 0 1 2 3 4 5
echo "a2c_tr done $(date)"
