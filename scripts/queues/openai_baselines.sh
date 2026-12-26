#!/bin/bash
cd "$(dirname "$0")/../.."
P=/root/autodl-tmp/rl-coursework/env/bin/python
export CUDA_VISIBLE_DEVICES=
until grep -q "seeds 3 4 5 done" results/openai_overnight.log; do sleep 20; done
set -e
for a in a2c cem; do $P -u scripts/launch_grid.py configs/openai_tune_$a.yaml --out results/raw/openai_tune --jobs 23; done
$P scripts/select_baseline.py
$P -u scripts/launch_grid.py configs/openai_a2c_cem.yaml --out results/raw/openai_fig3 --jobs 23 --seeds 0 1 2 3 4 5
echo "baselines done $(date)"
