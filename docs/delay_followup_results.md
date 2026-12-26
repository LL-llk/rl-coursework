# Results of the follow-up, first part: where does the cost of action history come from?

Design and predictions: `delay_followup_design.md` (written before the runs). 490 runs, 0 failed, 7 tasks, seeds 0–9. **Exploratory:** the question came from the delay study, on the same seeds.
Numbers: `scripts/analyze_followup.py` → `results/processed/delay_followup/*.csv`, `figures/delay_followup.*`.
Score: 0 = untrained policy, 1 = mean of PPO without delay. Brackets are 95% bootstrap intervals over seeds, not corrected for multiple comparisons.
The second part (other training conditions, tested on seeds 10–19) is reported in `delay_confirm_results.md`.

| Variant | No delay, training | No delay, evaluation | Delay 4, training | Delay 4, evaluation |
|---|---|---|---|---|
| No history (delay study) | 1.00 | 1.00 | 0.57 | 0.64 |
| 4 actions (delay study) | 0.79 | 0.84 | 0.65 | 0.64 |
| 4 random inputs of the same size (`noise`) | 0.59 | 0.63 | not run | not run |
| 4 actions, history weights start at 0 (`zero`) | 0.88 | 0.89 | 0.66 | 0.68 |
| 4 actions, policy only (`pi`) | 0.85 | 0.88 | 0.55 | 0.57 |
| 4 actions, value function only (`vf`) | 0.94 | 0.99 | 0.65 | 0.70 |

## Predictions (training measure)

| # | Prediction | Outcome |
|---|---|---|
| F1 | Without delay, `noise` loses at least half of what real actions lose | **Held.** It loses 0.41 [0.36, 0.46], about twice the 0.21 of real actions |
| F2 | Without delay, `zero` removes at least half of the cost | **Failed, narrowly.** It removes 43% [22%, 67%]. The improvement is 0.09 [0.04, 0.14], but in evaluation 0.05 [-0.01, 0.10] |
| F3 | At k = 4, `zero` beats the standard initialisation | **Failed.** Difference 0.02 [-0.03, 0.07] |

## Which network (no prediction was made)

- **Without delay** the cost is small when only the value function sees the actions: 0.06 [0.00, 0.12] in training (the interval just includes 0) and 0.01 [-0.07, 0.09] in evaluation.
  With the policy only it is 0.15 [0.08, 0.21]. `vf` is better than `pi` by 0.09 [0.03, 0.15].
- **Walker2d**, the task with the largest cost, shows it most clearly: both networks 0.35, policy only 0.40, value function only 0.90. Swimmer is an exception: value function only costs 0.27 [0.06, 0.48] there.
- **At k = 4** value function only scores the same as both networks in training (difference 0.00 [-0.05, 0.05]) and 0.06 [0.01, 0.12] more in evaluation. Policy only is no better than no history (-0.02 [-0.07, 0.04]).
- `vf` recovers 18% [7%, 28%] of the loss at k = 4, the same as both networks, so this is **not** the half that the main hypothesis asked for.

## Reading

**Supported:** extra inputs without information are enough to lower the score a lot, and without delay most of the cost of real actions appears when the policy sees them.
Starting with zero weights helps without delay, so part of the cost is in the initialisation, but it does not solve the problem under delay.

**Not shown:**
- That input size alone explains the cost of real actions. The random inputs cost more than real actions, and they differ in more than content: their distribution is fixed at N(0,1),
  while the policy's actions change and become less random during training. Noise entering the policy also makes its behaviour noisier.
- Why the policy is the sensitive part, or why Walker2d is hit hardest.
- That value-function-only history is better in general. It was found on the seeds that raised the question, and it is not one of the arms in the second part, whose arms were fixed before these results.
  It is not added now.
