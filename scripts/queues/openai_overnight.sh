#!/bin/bash
cd "$(dirname "$0")/../.."
P=/root/autodl-tmp/rl-coursework/env/bin/python
export CUDA_VISIBLE_DEVICES=
$P scripts/random_policy_raw.py results/raw/random_policy_raw.csv
for seeds in "0 1 2" "3 4 5"; do
  for c in openai_table1 openai_fig3; do
    $P -u scripts/launch_grid.py configs/$c.yaml --out results/raw/$c --jobs 23 --seeds $seeds
  done
  echo "seeds $seeds done $(date)"
done
