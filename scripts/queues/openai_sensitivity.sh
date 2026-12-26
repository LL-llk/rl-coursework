#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
PY=/root/autodl-tmp/rl-coursework/env/bin/python
export CUDA_VISIBLE_DEVICES=
$PY scripts/launch_grid.py configs/openai_sensitivity.yaml --out results/raw/openai_sensitivity --jobs 23
$PY scripts/launch_grid.py configs/openai_tune_a2c.yaml --out results/raw/openai_tune --jobs 23
echo "sensitivity done $(date)"
