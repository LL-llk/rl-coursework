export CUDA_VISIBLE_DEVICES=
BASE=/root/autodl-tmp/rl-coursework/env/bin/python
run() { nice -n 19 $1 -u scripts/launch_grid.py configs/$2.yaml --out results/raw/paper_fig3 --jobs 6; }
run $BASE fig3_cem
run env-sb3/bin/python fig3_sb3
run $BASE fig3_vpg
echo "all done $(date)"
