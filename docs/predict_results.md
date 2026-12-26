# Results: PPO with a state predictor and a hindsight critic, test on seeds 20–29

Design, selection and predictions D1–D4: `predict_design.md` (written before these runs). 1050 runs, 0 failed.
Numbers: `scripts/analyze_predict.py` (written before any test score was seen) → `results/processed/predict/*.csv`, `figures/predict_{delays,ablation,curves}.*`.
After the results were seen, only the axis title and legend position of the ablation figure were changed in that script.
Score: 0 = untrained policy, 1 = PPO without delay (seeds 0–9), mean of 7 tasks. Brackets are 95% bootstrap intervals over seeds. Training = last 100 training episodes (main measure).

## Predictions

All four hold, in training and in evaluation. Main measure:

| | Prediction | Result | |
|---|---|---|---|
| D1 (main) | k = 4: M recovers at least half of the loss, M − P above 0 | 0.98 [0.79, 1.20]; M − P = 0.29 [0.24, 0.35] | **Held** |
| D2 | k = 4: M better than actions as inputs | M − H = 0.16 [0.10, 0.21] | **Held** |
| D3 | k = 4: predictor alone better than hindsight critic alone | 0.09 [0.03, 0.15] | **Held** |
| D4 | M better than P at k = 1, 2 and 8 | 0.15 [0.08, 0.22], 0.15 [0.09, 0.21], 0.43 [0.38, 0.48] | **Held** |

**Do not quote 98% alone; see "Check of the reference" below. With all 30 no-delay seeds the share is 82% [67%, 98%].**

## Scores (training / evaluation)

| Delay | P: no history | H: actions as inputs | M: predictor + hindsight critic |
|---|---|---|---|
| 1 | 0.84 / 0.90 | 0.92 / 0.99 | 0.99 / 1.00 |
| 2 | 0.75 / 0.78 | 0.84 / 0.88 | 0.90 / 0.93 |
| 4 | 0.59 / 0.65 | 0.73 / 0.79 | **0.89 / 0.93** |
| 8 | 0.38 / 0.38 | 0.62 / 0.67 | 0.81 / 0.84 |

No delay (Z): 0.89 / 0.91. M − H in training: 0.06 [0.01, 0.12] at k = 1, 0.06 [-0.01, 0.12] at k = 2, 0.16 [0.10, 0.21] at k = 4, 0.19 [0.13, 0.25] at k = 8.
In evaluation M − H is clear only at k = 4 and 8.

## Ablation at k = 4 (training / evaluation)

| Policy sees | Critic sees the delayed inputs | Critic sees the true current observation |
|---|---|---|
| Delayed observation | 0.59 / 0.65 (P) | 0.72 / 0.75 (hindsight critic only) |
| Predicted observation | 0.81 / 0.89 (predictor only) | 0.89 / 0.93 (M) |

- The predictor gives the larger part. Adding the hindsight critic to it gives 0.08 [0.01, 0.15] in training, but 0.05 [-0.04, 0.14] in evaluation, so this extra gain is not certain.
- That gain comes from Swimmer (0.47) and Walker2d (0.25). On Hopper the critic makes it worse (-0.18 [-0.34, -0.03]).
- The squared error of the predicted observation is at most 4.4% of the squared error of the delayed observation, for every task and delay (worst: Walker2d; `prediction_error.csv`).

## Check of the reference (added after the results were seen)

The no-delay runs of these seeds score 0.89, against 1.00 for seeds 0–9 and 0.96 for seeds 10–19. A low Z makes the share of the loss recovered look larger.
`scripts/check_predict.py` → `check_reference.csv`, `check_leave_one_out.csv`. Share recovered by M, training:

| No-delay runs used | k = 2 | k = 4 | k = 8 |
|---|---|---|---|
| Seeds 20–29 (planned) | 1.03 [0.63, 1.59] | 0.98 [0.79, 1.20] | 0.83 [0.73, 0.95] |
| Seeds 0–9 (highest Z) | 0.60 [0.37, 0.88] | 0.72 [0.58, 0.89] | 0.69 [0.60, 0.79] |
| All 30 seeds | 0.74 [0.47, 1.05] | 0.82 [0.67, 0.98] | 0.75 [0.66, 0.84] |

- D1 holds with every reference. **But M does not fully remove the effect of the delay:** against all 30 no-delay seeds it stays 0.06 [0.01, 0.12] below at k = 4 and 0.14 [0.09, 0.20] at k = 8.
- The share at k = 1 is not used: P loses only 0.06 [-0.01, 0.12] there, so the ratio has no meaning.
- The difference is largest on Walker2d (2910, 2512, 2197 for the three groups of seeds) and Swimmer (82, 73, 59); permutation tests of seeds 0–9 against 20–29 give p = 0.016 and 0.017,
  the two smallest of seven tasks, without correction.
- It is not caused by a change of the code: the stored settings are identical, and three complete 1M-step runs of the first study (Walker2d, seeds 0–2) were repeated with the current code. All training and evaluation episodes are identical.
- M − P and M − H do not use Z. Both stay above 0 when any one task is left out (M − P at least 0.26, M − H at least 0.11 in training).

## Where the method does not help

- **InvertedDoublePendulum:** with 1 or 2 steps of delay, actions as inputs are clearly better than M (1.04 against 0.83, and 0.92 against 0.65). At k = 4 M reaches only 0.38 (H: 0.07), and at k = 8 nobody solves it (0.06).
  A possible reason is that this task is very sensitive to small errors of the prediction; this was not tested.
- **Reacher** hardly reacts to delay, so all methods score about 1.
- M's clear gains over H at k = 4 are on Walker2d (0.46), InvertedDoublePendulum (0.31) and InvertedPendulum (0.04). On HalfCheetah, Hopper and Swimmer the intervals include 0.
- **Swimmer** varies strongly between seeds (M at k = 4: 46 to 149), so single-task statements about it are weak.

## Plausibility

- The policy cannot see the true current observation: its input is computed from the delayed observation and the actions taken since (`pi_in` in `src/openai_style.py`), in training and in evaluation; `tests/test_predictor.py` checks the timing.
  The scores also fall with longer delays, most on the most sensitive task, which a leak would prevent.
- Scores above the no-delay runs on single tasks (Walker2d, Swimmer) are within the spread between groups of seeds. They are not evidence that delay helps.
- Development on 3 seeds predicted 0.89 in training at k = 4; the test gives 0.89.

## Limits

- Same number of environment steps, but more computation: 841 s per run at k = 4 against 295 s (2.9 times), 1206 s at k = 8 (4.2 times).
- M was selected from 8 variants on seeds 100–102; H came from its own earlier search. The delays 1, 2 and 8 were not tuned.
- Known and fixed delay, nearly noise-free simulation. Sensor noise and a changed delay are tested separately (`robustness_design.md`).
- Seven simulated tasks. Intervals cover seeds, not the choice of tasks, and are not corrected for multiple comparisons.
- This is a new study, begun after the earlier ones missed their goal. The failed main hypothesis of the delay study and the failed F2, F3 and C1 stay reported.
