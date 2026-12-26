#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
export CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/rl-coursework/env/bin/python
nice -n 10 $PY scripts/launch_grid.py configs/filter_test.yaml --out results/raw/filter_test --jobs 22 > results/filter_test.log 2>&1
nice -n 10 $PY scripts/launch_grid.py configs/sac_bpql.yaml --out results/raw/sac_bpql --jobs 22 > results/sac_bpql.log 2>&1
echo "all done $(date)" >> results/sac_bpql.log
