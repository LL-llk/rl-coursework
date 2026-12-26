# Attribution

- `src/sac_delay.py` is our own implementation of SAC (T. Haarnoja et al., arXiv:1812.05905) and BPQL (J. Kim et al., NeurIPS 2023).
- The baselines "Direct" and "Aug" in `src/openai_style.py` follow ideas of W. Wang et al., "Addressing Signal Delay in Deep Reinforcement Learning", ICLR 2024, and of BPQL; own implementation, no code of the authors was used.
- Algorithm: J. Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
- Code: CleanRL, https://github.com/vwxyzjn/cleanrl, MIT licence (`third_party/CLEANRL_LICENSE`).
  Starting commit: `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`.
- `third_party/ppo_continuous_action.upstream.py` is the unmodified file from that commit.
  `src/ppo_continuous_action.py` is derived from it; changes are marked `[MODIFIED]`.
- `third_party/ppo_atari_envpool.upstream.py` is also unmodified from that commit; `src/ppo_atari.py` is derived from it.
- `src/ppo_objectives.py` is derived from `src/ppo_continuous_action.py`; the added objectives are marked `[OBJECTIVE]`.
- `src/vpg_adaptive.py` is derived from `src/ppo_continuous_action.py`; its stepsize rule follows
  https://github.com/berkeleydeeprlcourse/homework, `sp17_hw/hw4/main.py`, commit `0015ad1` (re-implemented).
- `src/cem.py` re-implements `cem()` of https://github.com/joschu/modular_rl, commit `6970cde`, MIT licence.
- `src/sb3_baselines.py` calls Stable-Baselines3 2.3.2 and sb3-contrib 2.3.0 (MIT licence) unchanged; TRPO settings from
  https://github.com/DLR-RM/rl-baselines3-zoo, commit `d802099`, MIT licence.
- Atari A2C hyperparameters from https://github.com/openai/baselines, commit `ea25b9e`, MIT licence.
- `src/openai_style.py` is a PyTorch port of https://github.com/openai/baselines, MIT licence (`third_party/OPENAI_BASELINES_LICENSE`):
  PPO from `baselines/ppo1` at `d9f194f`, TRPO from `baselines/trpo_mpi` at `da99706` (log-std fix: `ebb8aff`).
- `src/openai_a2c_cem.py`: A2C loss and optimiser follow `baselines/a2c` of the same repository; CEM re-implements `cem()` of
  https://github.com/joschu/modular_rl, MIT licence (`third_party/MODULAR_RL_LICENSE`).
  The optional trust region is our own implementation of the gradient correction in Z. Wang et al., "Sample Efficient Actor-Critic with
  Experience Replay", arXiv:1611.01224, 2016.
