# Robustness of the new method: sensor noise and a changed delay

Written on 2026-12-08 while the test on seeds 20–29 was running, before any of its scores were seen and before any run below.
Two limits named in `predict_design.md` are tested: the simulated tasks are almost noise-free, which favours prediction, and the delay is assumed to be known and constant.
Arms as in `predict_design.md`: Z no delay, P no history, H last k actions as inputs, M predictor and hindsight critic. The method and all settings stay as they are.

## 1. Sensor noise (`configs/noise_test.yaml`)

Gaussian noise is added once to every observation, with a standard deviation of 10% or 20% of that observation's standard deviation in PPO runs without delay (`configs/obs_std.json`).
Every arm gets only noisy observations. The predictor is trained on them and the hindsight critic sees them too; nobody sees a clean state.
Z, P, H and M at k = 4 (Z at 0), 7 tasks, seeds 30–39 (never used before), 1M steps, 560 runs. Nothing is tuned for noise.

- **N1.** At both noise levels M scores higher than P, with the interval of the difference above 0.
- **N2.** At both noise levels M scores higher than H, with the interval above 0.

The share of the loss that M recovers is reported without a prediction. Measures, scale (1 = PPO without delay and without noise) and intervals as before.

## 2. A delay that differs from training (`scripts/eval_changed_delay.py`)

The policies trained at k = 4 in the test (P, H, M, seeds 20–29) are run without retraining at true delays 2, 3, 4, 5 and 6; 20 episodes with the mean action each.
M is run in two ways: `M_fixed` still predicts 4 steps ahead, `M_informed` knows the new delay and applies the same one-step model once per step of it.
P and H have no comparable way to use that knowledge.

- **E1.** On average over the true delays 2, 3, 5 and 6, `M_informed` scores higher than `M_fixed`, with the interval above 0.
- **E2.** On the same average, `M_informed` scores higher than P and higher than H, with the intervals above 0.

Check of the code: at a true delay of 4, every arm must repeat its evaluation returns from the end of training.

All results are reported whatever the outcome.
