#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
PY=/root/autodl-tmp/rl-coursework/env/bin/python
export CUDA_VISIBLE_DEVICES=
$PY scripts/launch_grid.py configs/openai_diagnosis.yaml --out results/raw/openai_diagnosis --jobs 22
echo "diagnosis done $(date)"
$PY scripts/launch_grid.py configs/delay_main.yaml --out results/raw/delay_main --jobs 22
echo "main done $(date)"
$PY scripts/launch_grid.py configs/delay_ablation.yaml --out results/raw/delay_ablation --jobs 22
echo "delay study done $(date)"
