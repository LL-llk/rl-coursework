#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
export CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/rl-coursework/env/bin/python
until grep -q "all done" results/sac_bpql.log 2>/dev/null; do sleep 300; done
nice -n 10 $PY scripts/launch_grid.py configs/followup_k.yaml --out results/raw/followup_k --jobs 22 > results/followup_k.log 2>&1
echo "all done $(date)" >> results/followup_k.log
