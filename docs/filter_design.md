# A filter for the state predictor, and published methods as baselines

Started on 2026-12-08, after the results of `predict_results.md` and `robustness_results.md` were known. This is a third study; the results of the earlier ones stay as they are.

## Why

1. Under sensor noise the method of `predict_design.md` (M) hardly beats actions as inputs (N2 held only through Walker2d). It starts its prediction from a single noisy observation.
2. The earlier comparison has no published method for delays.
3. M takes 2.9 times the computation of the baseline at k = 4, and it was not tested whether this alone explains the gain.

**Correction of the earlier documents.** Reading W. Wang et al., *Addressing Signal Delay in Deep Reinforcement Learning* (ICLR 2024) in full showed that their variant "Prediction†" already combines a predicted state for the actor with a critic
that sees the true state, in SAC, with one network that predicts k steps at once. The combination is therefore **not** our contribution. M differs in the base algorithm (PPO), in the one-step model that is applied k times, and so in its use at other delays.

## New method F

As M, with three changes:
- **Filter.** The estimate that starts the prediction is x_i = x_i^- + G (o_i - x_i^-), where x_i^- is one model step from x_{i-1}. This is the form of a steady-state Kalman filter; model and gain G are learned together from the received observations.
  With G = 1 it is M. The critic sees the filtered current estimate, which is known once the observations have arrived.
- **Moving average** of the model weights for acting.
- **Fewer gradient steps** of the model, if the score allows it.

## Published methods, implemented in the same PPO (own code, not the authors')

- **Aug:** actor with the delayed observation and the last k actions, critic with the true current observation. These are the inputs of "State Augmentation - MLP" with "Delay-Reconciled Training" (Wang et al. 2024) and of BPQL (Kim et al., NeurIPS 2023).
- **Direct:** "Prediction†" of Wang et al. 2024: one network predicts the current observation, trained separately from the policy; critic with the true observation.

Both were proposed for SAC, so their results here say nothing about the original algorithms. They show how their ideas do under our conditions.
- **BPQL itself** (`src/sac_delay.py`, `configs/sac_bpql.yaml`): SAC with the actor and critic inputs of Kim et al. and the settings of their Table 3, own implementation, at k = 4 without noise on the test seeds, together with SAC without delay.
  It is not tuned by us. SAC and PPO differ in much more than the handling of the delay, so BPQL is compared with SAC without delay (share of the score that is kept), as M and F are with PPO without delay. The returns and run times are also shown side by side.
- **H30:** actions as inputs with 30 instead of 10 epochs per batch, about the computation of M.

## Development (`configs/filter_dev.yaml`, seeds 100–102, k = 4, 1M steps, 7 tasks, without noise and with 10% noise)

Rule, fixed before the runs: every variant gets the mean of its two training scores (no noise, 10% noise). F is the filter variant with the highest mean; if a variant with fewer model steps is within 0.02 of it, the cheaper one is taken.
Aug is the better of its two settings by the same mean. Everything is reported. The predictions for the test on unused seeds are added below after development and before the test.

## Result of the development (2026-12-09, 504 runs, 0 failed)

Mean score of 7 tasks and seeds 100–102 at k = 4 (`scripts/select_filter.py`, written before the scores were seen; `results/processed/dev/filter_selection.csv`):

| Variant | Model steps | Training, no noise | Training, 10% noise | Mean | Evaluation, no noise | Evaluation, 10% noise | Seconds per run |
|---|---|---|---|---|---|---|---|
| **Ffull → F** | 100 | 1.01 | 0.72 | **0.861** | 1.03 | 0.79 | 1022 |
| Mema (M + moving average) | 200 | 0.95 | 0.73 | 0.841 | 0.90 | 0.72 | 831 |
| Fdiag | 100 | 0.95 | 0.71 | 0.827 | 1.01 | 0.71 | 1005 |
| Ffull50 | 50 | 0.93 | 0.72 | 0.823 | 0.91 | 0.69 | 744 |
| Ffullnow | 100 | 0.92 | 0.71 | 0.816 | 0.95 | 0.67 | 1019 |
| Mema50 | 50 | 0.90 | 0.70 | 0.800 | 0.90 | 0.69 | 538 |
| M | 200 | 0.89 | 0.67 | 0.780 | 0.86 | 0.64 | 829 |
| Direct | 200 | 0.88 | 0.65 | 0.767 | 0.86 | 0.65 | 782 |
| H | – | 0.77 | 0.66 | 0.713 | 0.83 | 0.70 | 293 |
| **Aug1 → Aug** | – | 0.72 | 0.62 | 0.674 | 0.79 | 0.63 | 301 |
| Aug | – | 0.60 | 0.52 | 0.561 | 0.61 | 0.53 | 302 |
| H30 | – | 0.64 | 0.44 | 0.544 | 0.64 | 0.44 | 697 |

By the rule F = Ffull, because Ffull50 is 0.038 and not at most 0.02 below it, and Aug = Aug1 (learning rate 1e-4, history weights from 0).

What this already suggests, with only three seeds:
- **The goal of the filter, a gain under noise, is not visible.** At 10% noise F (0.72) is not above Mema (0.73). Most of the gain over M seems to come from the moving average of the model weights. Mema is therefore part of the test, so that the filter is not credited with the effect of the moving average.
- F is not cheaper than M. Mema50 is: 0.65 times the time of M with a score that is not lower. It is tested as the cheap version. It was chosen for this purpose after the development, not by the rule above.
- Without noise InvertedDoublePendulum rises from 0.54 (M) to 0.96 (F) and 1.02 (Mema). With 10% noise no variant solves it at k = 4.
- More computation for actions as inputs (H30) makes the score worse.

## Test on the unused seeds 40–49 (`configs/filter_test.yaml`, 40 settings, 2800 runs; written on 2026-12-09 before any of them started)

- k = 4 without noise: Z, P, H, M, Mema, F, Direct, Aug, H30, Mema50.
- k = 4 with 10% and 20% noise: P, H, M, Mema, F, Direct, Aug, with Z and ZF (the filter without delay) as references. ZF separates the filtering of noise from the compensation of the delay.
- k = 1, 2, 8 without noise: P, H, M, F. Nothing was tuned for these delays.
- SAC without delay and BPQL at k = 4 (`configs/sac_bpql.yaml`, 140 runs).

Measures, scale and intervals are as before: main measure is the last 100 training episodes, 0 = untrained policy, 1 = `k0_plain` of seeds 0–9, 95% bootstrap over seeds within each task. Evaluation is always reported beside it.
The no-delay runs vary between seed groups, so the share of the loss recovered uses the no-delay runs of **all** groups (seeds 0–29 and 40–49). The share with seeds 40–49 alone is also reported.

### Predictions (training score; "above" means that the interval of the difference is above 0)

| | Prediction | Holds if |
|---|---|---|
| **G1 (main)** | F is better than the earlier method M at k = 4 without noise | F − M above 0 |
| G2 | F recovers at least 80% of the loss at k = 4 without noise | (F − P) / (Z − P) ≥ 0.8 with all no-delay runs |
| G3 | F is better than the published ideas in the same PPO at k = 4 without noise | F − Direct and F − Aug both above 0 |
| G4 | F is better than M and than H with noise at k = 4 | F − M and F − H above 0 at 10% and at 20% |
| G5 | F solves more of InvertedDoublePendulum than M and H at k = 4 without noise | both differences above 0 on this task |
| G6 | Computation alone does not explain the gain | F − H30 and H − H30 above 0 at k = 4 without noise |

No prediction is made for F − Mema (what the filter adds to the moving average), Mema50 − M, ZF − Z, the other delays and BPQL. They are reported in the same way. From the development, F − Mema with noise is expected to be near 0.

**Rules:** the methods are not changed after this point. All settings are reported whatever the result, also if F is not better than Mema. The intervals are not corrected for the number of comparisons; G1 is the main one.
