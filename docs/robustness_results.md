# Results: sensor noise and a changed delay

Design and predictions: `robustness_design.md` (written before any run below and before any score of the test on seeds 20–29 was seen). The method was not changed.
Numbers: `scripts/analyze_robustness.py` (written before the results) → `results/processed/robustness/*.csv`, `figures/noise.*`, `figures/changed_delay.*`. After the results were seen, only the axis title of the noise figure was shortened.
Score: 0 = untrained policy, 1 = PPO without delay and without noise (seeds 0–9), mean of 7 tasks. Brackets are 95% bootstrap intervals over seeds.

| | Prediction | Result | |
|---|---|---|---|
| N1 | M better than P at 10% and 20% noise | 0.21 [0.17, 0.24] and 0.21 [0.18, 0.24] | **Held** |
| N2 | M better than H at 10% and 20% noise | 0.041 [0.003, 0.080] and 0.042 [0.011, 0.073] | **Held by the rule, but weak**, see below |
| E1 | At true delays 2, 3, 5, 6: M told the delay better than M that assumes 4 | 0.53 [0.48, 0.57] | **Held** |
| E2 | The same: M told the delay better than P and than H | 0.49 [0.42, 0.56] and 0.50 [0.43, 0.57] | **Held** |

## Sensor noise (k = 4, seeds 30–39, 560 runs, 0 failed; training / evaluation)

| Noise | Z: no delay | P: no history | H: actions as inputs | M: predictor + hindsight critic |
|---|---|---|---|---|
| none (seeds 20–29) | 0.89 / 0.91 | 0.59 / 0.65 | 0.73 / 0.79 | 0.89 / 0.93 |
| 10% | 0.77 / 0.78 | 0.47 / 0.50 | 0.64 / 0.66 | 0.68 / 0.68 |
| 20% | 0.60 / 0.60 | 0.40 / 0.39 | 0.57 / 0.59 | 0.61 / 0.62 |

- Every method loses with noise, also without delay. **M loses most of its advantage over H:** 0.16 without noise, 0.04 with noise (different seeds).
- **N2 depends on one task.** Without Walker2d, M − H is -0.02 [-0.06, 0.02] at 10% and 0.01 [-0.03, 0.04] at 20% (`scripts/check_noise.py`, added after the results were seen).
  On Walker2d alone it is 0.39 and 0.26. In evaluation M − H is not clear at either level: 0.02 [-0.03, 0.07] and 0.03 [0.00, 0.06], where the second interval just includes 0.
- M recovers 0.70 [0.58, 0.83] of the loss from delay at 10% and 1.06 [0.89, 1.28] at 20%. The second number says little: at 20% noise the no-delay policy itself is only at 0.60.
- A likely reason is that the predictor starts from a single noisy observation and has no filter (a recurrent or Kalman-type estimate might help). This was not tested.

## Changed delay (policies trained at k = 4, seeds 20–29, 20 evaluation episodes per policy and delay, no retraining)

| True delay | P | H | M, assumes 4 | M, told the delay |
|---|---|---|---|---|
| 2 | 0.45 | 0.40 | 0.37 | **1.00** |
| 3 | 0.58 | 0.52 | 0.49 | **1.00** |
| 4 (training) | 0.65 | 0.79 | 0.93 | 0.93 |
| 5 | 0.40 | 0.44 | 0.42 | **0.90** |
| 6 | 0.36 | 0.38 | 0.34 | **0.84** |

- If the true delay is known, the same one-step model is applied more or fewer times and the score stays high without retraining.
- **If the change goes unnoticed, M is no better than the others,** and even an error of one step is expensive (0.93 → 0.49 and 0.42). The method therefore needs a measured delay.
- P and H have no comparable way to use the true delay, so E2 compares a method with that information against methods without it. It shows a property of the method, not a better use of the same information.
- At a true delay of 4 the script repeats the stored evaluation after training (checked for every policy).
- InvertedDoublePendulum is again the weak task: 0.91 at delay 2, 0.10 at delay 6.

## Limits

Gaussian noise that is independent between steps and dimensions, two levels, one delay; nothing was tuned for noise. The changed delays are constant within an episode; random delays were not tested.
