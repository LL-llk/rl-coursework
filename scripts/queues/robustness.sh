#!/bin/bash
cd /root/autodl-tmp/rl-coursework-full
until grep -q '^finished:' results/predict_test.log; do sleep 30; done
cp dev/src/openai_style.py dev/src/delay.py dev/src/predictor.py src/ && cp dev/tests/*.py tests/ || exit 1
export CUDA_VISIBLE_DEVICES=
PY=/root/autodl-tmp/rl-coursework/env/bin/python
$PY scripts/eval_changed_delay.py 22
$PY scripts/launch_grid.py configs/noise_test.yaml --out results/raw/noise_test --jobs 22
echo "robustness done $(date)"
