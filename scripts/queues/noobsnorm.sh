#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
while pgrep -f scripts/queues/a2c_tr.sh > /dev/null; do sleep 20; done
CUDA_VISIBLE_DEVICES= /root/autodl-tmp/rl-coursework/env/bin/python scripts/launch_grid.py configs/openai_noobsnorm.yaml --out results/raw/openai_noobsnorm --jobs 22
echo "noobsnorm done $(date)"
