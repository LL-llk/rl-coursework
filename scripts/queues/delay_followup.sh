#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
while pgrep -f 'queues/(a2c_tr|noobsnorm)\.sh' > /dev/null; do sleep 20; done
cp staging_followup/src/*.py src/ && cp staging_followup/select_delay.py scripts/ && cp staging_followup/tests/*.py tests/ && cp staging_followup/configs/*.yaml configs/ || exit 1
export CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/rl-coursework/env/bin/python
$PY scripts/launch_grid.py configs/delay_followup.yaml --out results/raw/delay_followup --jobs 22
echo "followup done $(date)"
$PY scripts/launch_grid.py configs/delay_tune.yaml --out results/raw/delay_tune --jobs 22 || exit 1
echo "tune done $(date)"
$PY scripts/select_delay.py || exit 1
$PY scripts/launch_grid.py configs/delay_confirm.yaml --out results/raw/delay_confirm --jobs 22
echo "confirm done $(date)"
