# Results of the follow-up, second part: other training conditions, tested on new seeds

Design, selection rule and prediction C1: `delay_followup_design.md` (written before the runs). Tuning: 588 runs, seeds 100–102. Test: 490 runs, seeds 10–19, never used before. 0 failed.
Numbers: `scripts/analyze_confirm.py` (written before the test results were seen) → `results/processed/delay_confirm/*.csv`, `figures/delay_confirm.*`.
Score: 0 = untrained policy, 1 = PPO without delay at 1M steps (seeds 0–9), for both step budgets. Brackets are 95% bootstrap intervals over seeds.

## Tuning (training score, 3 seeds, 7 tasks)

| Condition | No delay | Delay 4, no history | 4 actions | 4 actions, zero init |
|---|---|---|---|---|
| 1M `base` | **1.02** | **0.61** | 0.66 | 0.75 |
| 1M `anneal` | 0.93 | 0.54 | 0.72 | 0.72 |
| 1M `lr1` (stepsize 1e-4) | 0.94 | 0.55 | 0.71 | **0.77** |
| 1M `wide` (256 units) | 0.35 | 0.12 | -0.92 | -0.33 |
| 1M `wideanneal` | 0.96 | 0.49 | 0.60 | 0.73 |
| 3M `base3` | 0.93 | 0.52 | 0.58 | 0.63 |
| 3M `anneal3` | **1.13** | **0.67** | 0.88 | **0.91** |

Bold: selected per step budget. History had twice as many candidates (two initialisations).

## Test on seeds 10–19

Z = no delay, P = delay 4 without history, H = delay 4 with 4 actions, each with its selected condition. pH = no history with H's condition (at 3M this is P).

| Steps | Measure | Z | P | H | pH | H − P | Share of loss recovered | C1 (at least 0.5, gain above 0) |
|---|---|---|---|---|---|---|---|---|
| 1M | Training | 0.96 | 0.59 | 0.72 | 0.54 | 0.13 [0.08, 0.18] | 0.35 [0.24, 0.46] | **Failed** |
| 1M | Evaluation | 0.97 | 0.63 | 0.75 | 0.61 | 0.12 [0.06, 0.18] | 0.34 [0.17, 0.51] | **Failed** |
| 3M | Training | 1.07 | 0.73 | 0.85 | = P | 0.12 [0.06, 0.18] | 0.34 [0.18, 0.51] | **Failed** |
| 3M | Evaluation | 1.13 | 0.82 | 0.86 | = P | 0.04 [-0.03, 0.12] | 0.14 [-0.11, 0.36] | **Failed** |

Setting 1 = Z of the same budget and seeds instead gives 0.35, 0.34, 0.38 and 0.16, so the outcome does not depend on the scale.

**C1 failed for both budgets and both measures.** As fixed in advance, there is no third round of conditions.

## What the test does show

- **The gain from history holds up on new seeds.** At 1M steps H beats P in training and in evaluation. In the first study the evaluation gain at k = 4 was 0.00 [-0.06, 0.06].
  The recovered share is 35%, against 18% with the untuned settings on seeds 0–9. These come from different seeds, and the untuned H was not rerun on seeds 10–19, so this increase was not tested directly.
- **The gain at 1M is not caused by the smaller stepsize alone:** with the same stepsize, history adds 0.18 [0.14, 0.21] in training and 0.14 [0.09, 0.19] in evaluation.
- **Three times more training does not close the gap.** H stays below no delay by 0.23 [0.16, 0.30], and the gain over P is not clear in evaluation.
- **By task (training, H − P):** clear gains on Hopper (0.27 at 1M, 0.33 at 3M), InvertedPendulum (0.38, 0.16) and Swimmer (0.20, 0.27). None on HalfCheetah (0.02, 0.00).
  Walker2d has none either (-0.04 [-0.20, 0.11] and -0.13 [-0.27, 0.00]). InvertedDoublePendulum stays mostly unsolved (H reaches 0.09 and 0.21). Reacher hardly reacts to delay.

## Limits

- The search was small: five conditions at 1M, two at 3M, three seeds each. Better settings may exist.
- One delay (k = 4), one history length, simulated tasks whose step lengths differ (8 to 50 ms).
- Intervals cover seeds, not the choice of tasks, and are not corrected for multiple comparisons.
