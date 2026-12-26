# Results of the delay study

Design and predictions: `delay_study_design.md` (written before the runs). 980 runs, 0 failed, 10 seeds per variant and task. All numbers come from
`scripts/analyze_delay.py` → `results/processed/delay/*.csv`, `figures/delay_main.*`, `figures/delay_ablation.*`.
Score: 0 = untrained policy, 1 = mean of PPO without delay. Brackets are 95% bootstrap intervals over seeds. Per-task intervals are not corrected for multiple comparisons.

## Average over the 7 tasks

| Delay k | No history | Last k actions | Gain (training) | Share of loss recovered | Gain (evaluation, mean action) |
|---|---|---|---|---|---|
| 0 | 1.00 | | | | |
| 1 | 0.84 | 0.90 | 0.06 [-0.01, 0.13] | 0.39 [-0.11, 0.82] | 0.02 [-0.07, 0.10] |
| 2 | 0.82 | 0.89 | 0.06 [0.02, 0.11] | 0.36 [0.09, 0.65] | 0.07 [0.01, 0.14] |
| 4 | 0.57 | 0.65 | 0.08 [0.03, 0.12] | 0.18 [0.07, 0.28] | 0.00 [-0.06, 0.06] |
| 8 | 0.39 | 0.52 | 0.12 [0.10, 0.15] | 0.20 [0.16, 0.24] | 0.14 [0.11, 0.16] |

Ablation at k = 4: no history 0.57; 1 action 0.63; 2 actions 0.61; 4 actions 0.65; 8 actions 0.55; 4 past observations 0.50. Without delay, adding 4 actions: 0.79.

## Predictions

| # | Prediction | Outcome |
|---|---|---|
| 1 | Score falls with k, and is below no delay on at least 5 of 7 tasks at k = 4 | **Held.** 1.00, 0.84, 0.82, 0.57, 0.39; below on 6 of 7 (not Reacher) |
| 2 (main) | At k = 4, four actions recover at least half of the loss, with the gain above 0 | **Failed.** 18% recovered [7%, 28%]. The gain is above 0 in training but 0.00 in the evaluation episodes |
| 3 | At k = 4, H = 2 recovers less than H = 4, and H = 8 is not better than H = 4 | **First half not supported, second half held.** H = 4 minus H = 2 is 0.03 [-0.02, 0.08]; H = 8 is worse than H = 4 by 0.09 [0.04, 0.14] |
| 4 | At k = 4, four past observations recover less than four actions | **Held.** They are worse than four actions by 0.15 [0.11, 0.19], and worse than no history by 0.07 [0.03, 0.12] |

## What the average hides

- **InvertedDoublePendulum:** one step of delay without history takes the score from 1.00 to 0.04. Actions restore it at k = 1 (0.85) and k = 2 (0.96), and nothing works at k = 4 or 8 (at most 0.02).
  The average gain at k = 1 and 2 comes from this task: over the other six it is about -0.07 and -0.08 (calculated after seeing the results).
- **InvertedPendulum:** history helps most at long delays, 0.50 → 0.88 at k = 4 and 0.04 → 0.83 at k = 8. **Swimmer** also gains there, 0.81 → 1.10 and 0.49 → 0.87 (training measure).
- **Walker2d:** history is harmful at every delay (-0.25, -0.25, -0.34, -0.36), and also **without any delay** (four actions: 1.00 → 0.35).
- **Hopper** loses with history at k = 2 and gains at k = 4 in training, but not in evaluation. **HalfCheetah** shows no clear effect. **Reacher** is insensitive to delay:
  the untrained policy is so much worse than a trained one that the score hardly moves.

## Reading

**Supported:** delay is costly, the remedy from theory (add the actions taken since the last observation) recovers little of it on average within 1M steps, and whether it helps depends on the task.

**Cost of history.** Four actions without delay lower the score by 0.21 [0.15, 0.27]. They add little or no information about the current state, so the likely cause is learning with the changed input.
This cost may be what hides the benefit under delay.

**Not tested:**
- Why history costs so much (tested afterwards, see `delay_followup_results.md`). Candidates: the larger input, exploration noise in the past actions, normalisation of those inputs, settings tuned without them.
- Whether longer training or tuning for the larger input changes the answer (tested afterwards, see `delay_confirm_results.md`). Nothing was tuned for any variant.
- Any mechanism for Walker2d.
