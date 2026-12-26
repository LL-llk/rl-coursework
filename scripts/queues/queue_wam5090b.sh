WAM='jia_cl|cl_[a-z0-9_]*run\.sh|pl_closed_loop|pl_policy_server|pl_render_worker|venv-openwam|env-wam'
wait_quiet() {
  local quiet=0 gpu
  while [ $quiet -lt 10 ]; do
    sleep 60
    gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) || gpu=99999
    if [ $(date +%s) -ge $(date -d "2026-12-07 11:00" +%s) ] && ! pgrep -f "$WAM" >/dev/null && [ "$gpu" -lt 500 ]; then
      quiet=$((quiet+1))
    else
      quiet=0
    fi
  done
}
GAMES=($(grep -E '^  - .*-v5' configs/paper_atari.yaml | sed 's/  - //'))
atari() { local name=$1; shift; nice -n 19 env-atari/bin/python -u scripts/launch_grid.py configs/$name.yaml --out results/raw/$name --jobs 20 "$@"; }
tail --pid=789714 -f /dev/null
tail --pid=$FIG3_PID -f /dev/null
while [ ! -f results/closed_loop_done ]; do sleep 60; done
wait_quiet
echo "gate opened $(date)"
for c in paper_atari paper_atari_a2c; do
  atari $c --seeds 2
  atari $c --seeds 1 --envs "${GAMES[@]:25}"
done
echo "all done $(date)"
