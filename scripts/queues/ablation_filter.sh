#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
export CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/rl-coursework/env/bin/python
nice -n 10 $PY scripts/launch_grid.py configs/ablation_filter.yaml --out results/raw/ablation_filter --jobs 22 > results/ablation_filter.log 2>&1
echo "all done $(date)" >> results/ablation_filter.log
