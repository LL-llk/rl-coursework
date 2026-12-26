# PPO with a state predictor and a hindsight critic

> **Correction, 2026-12-08, after the test.** W. Wang et al., *Addressing Signal Delay in Deep Reinforcement Learning* (ICLR 2024) already combine a predicted state for the actor with a critic on the true state, in SAC ("Prediction†"). The statement below that their combination is what we add is therefore too strong.
> The text is left as it was written before the test. Current statement: `literature_review.md`.

Written on 2026-12-08, after the development runs on seeds 100–102 and **before** any run on seeds 20–29.
The earlier document said there would be no third round of training conditions after the test on seeds 10–19. Rather than continuing to tune action concatenation, we designed a **new study of a
different method, started because the earlier one missed its goal**. The earlier failures (main hypothesis, F2, F3, C1) stay reported.

## Motivation from our own results

Giving the policy the last k actions as extra inputs recovers about a third of the loss at k = 4 at best. Without delay, most of the cost of those inputs appears when the **policy** sees them.
So: use the actions to estimate the current state, and give the policy only that estimate.

## Method

Setting: rewards and episode ends are immediate, observation o_t arrives k steps late, k is known and constant.

1. **Predictor.** One-step model s' = s + f(s, a), two layers of 128 units, applied to the last received observation once per action taken since. Trained on all the agent's own past transitions
   (errors of 1 to k steps ahead, 200 gradient steps of 256 samples per batch of 2048 steps). The policy's only input is the estimate, which has the size of one observation.
2. **Hindsight critic.** The value function is only needed for the update. By then the delayed observations have arrived, so it uses the true current observation.
   The policy never does, in training or in evaluation.

Simplification: the last k observations of a batch would arrive up to k steps after its end. The code uses them at once instead of waiting k steps.
A critic that sees only the current state ignores that the policy depends on older information, so it can be biased (Baisero and Amato, arXiv:2105.11674). The version that also sees the history (`prednowview`) scored 0.85 against 0.89.

Neither part is new: predicting the undelayed state and critics with undelayed information both exist in the literature. What we add is their combination in PPO, a controlled 2 × 2 ablation and the link to our diagnosis.

## Development runs (`configs/predict_dev.yaml`, seeds 100–102, k = 4, 1M steps, 168 runs, all listed)

| Variant | Training | Evaluation |
|---|---|---|
| **`base_prednow`: predictor, critic sees the current observation** | **0.89** | 0.86 |
| `lr1_prednow`: the same, stepsize 1e-4 | 0.87 | 0.94 |
| `base_prednowview`: critic sees current observation and history | 0.85 | 0.85 |
| `base_pred`: predictor, critic sees delayed observation and actions | 0.83 | 0.83 |
| `base_predobs`: predictor, critic sees the delayed observation | 0.82 | 0.89 |
| `anneal_prednow` | 0.81 | 0.95 |
| `base_plainnow`: no predictor, critic sees the current observation | 0.68 | 0.73 |
| `base_concnowview`: actions as policy inputs, critic sees current observation and history | 0.67 | 0.66 |
| For comparison (`delay_tune`): no delay / no history / best with actions as inputs | 1.02 / 0.61 / 0.77 | 1.05 / 0.66 / 0.83 |

Selection by the same rule as before, the best training score: `base_prednow`, with the PPO settings of the paper.

## Test (`configs/predict_test.yaml`, seeds 20–29, never used before, 7 tasks, 1M steps, 15 variants, 1050 runs)

- k = 4: **Z** no delay; **P** no history; **H** last k actions as inputs (the version selected earlier: stepsize 1e-4, zero initial weights); **M** the new method; **M_pred** predictor only; **M_critic** hindsight critic only.
- k = 1, 2 and 8: P, H and M. Nothing was tuned for these delays.

Measures, scale and intervals as before (main: last 100 training episodes; secondary: 20 evaluation episodes with the mean action; both reported).

- **D1 (main).** At k = 4, M recovers at least half of the loss, (M - P) / (Z - P) ≥ 0.5, and the interval of M - P is above 0.
- **D2.** At k = 4, M scores higher than H, with the interval of the difference above 0.
- **D3.** At k = 4, the predictor alone gains more than the hindsight critic alone: M_pred - M_critic above 0, with its interval. No prediction on whether the critic adds to the predictor.
- **D4.** M scores higher than P at each of k = 1, 2 and 8, with the interval above 0.

All variants are reported whatever the outcome, and the method is not changed after the test.

## Limits known in advance

- M has the same number of environment steps as the others but takes about three times as much computation.
- The predictor assumes a known, constant delay and that one observation nearly describes the state. These tasks are simulated and almost noise-free, which favours prediction.
