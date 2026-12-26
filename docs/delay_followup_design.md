# Follow-up: why does action history cost so much?

Written on 2026-12-07 **after** the results of the delay study (`delay_study_results.md`) and **before** any of the runs below. Exploratory: the question comes from those results.

## Question

Four past actions lower the score by 0.21 **without** delay. Where does that cost come from, and does removing it make history more useful under delay?

## Variants

Everything else as in `delay_study_design.md`: same PPO settings, 1M steps, 7 tasks, seeds 0–9, no tuning. 7 variants, 490 runs, `configs/delay_followup.yaml`.
The comparison runs (no history and 4 actions, at k = 0 and k = 4) already exist.

| Variant | Delay 0 | Delay 4 | What it changes |
|---|---|---|---|
| `noise` | yes | | The history holds random numbers, N(0,1) clipped to the actuator limits, shifted each step like real actions. Same input size, no content |
| `zero` | yes | yes | The first-layer weights of the history inputs start at 0 in both networks, so each network starts out ignoring the history and can learn to use it |
| `pi` | yes | yes | Only the policy sees the history |
| `vf` | yes | yes | Only the value function sees the history |

For `pi` and `vf`, the history weights of the other network are 0 and stay 0, which is the same as not having the input.

## Predictions

Measures and intervals as before (main: last 100 training episodes; secondary: evaluation episodes).

- **F1. Size, not content.** Without delay, `noise` loses at least half of what four real actions lose, and the interval of its loss is above 0.
- **F2. Initialisation.** Without delay, `zero` removes at least half of the cost of four actions, and the interval of the improvement is above 0.
- **F3. Remedy.** At k = 4, `zero` scores higher than four actions with the standard initialisation, with the interval of the difference above 0.
- `pi` and `vf`: no prediction. They show which network carries the cost and the benefit.

If F1 fails, the content matters, for example a policy that feeds back its own past noise. If F1 holds and F2 fails, the extra inputs hurt during learning and not only at the start.

## Limits fixed in advance

- `zero` also gives the observation weights slightly larger initial values, because each row is scaled to norm 1 over the observation inputs only, as in the network without history.
- The seeds are the ones that suggested the question. A positive F3 would need new seeds to count as more than exploratory.

# Second part: can history reach the goal under other training conditions?

Also written on 2026-12-07, before any of these runs. The main hypothesis of the delay study (half of the loss recovered at k = 4) **failed and stays reported as failed**.
Here we test whether alternative training conditions allow action history to reach that target. This is a new question with its own tuning runs and its own test on seeds never used before.

**Tuning** (`configs/delay_tune.yaml`, seeds 100–102, 7 tasks). Four arms: `z` no delay, no history; `p` delay 4, no history; `h` delay 4, 4 actions;
`h0` the same with zero initial history weights. Each arm is run under the same 7 conditions:

| Steps | Conditions |
|---|---|
| 1M | `base`; `anneal` (stepsize and clipping range to 0); `lr1` (stepsize 1e-4); `wide` (256 units per layer); `wideanneal` |
| 3M | `base3`; `anneal3` |

**Selection** (`scripts/select_delay.py`): per step budget, the condition with the best training score for no delay (Z), for delay without history (P), and for delay with
history (H, best of `h` and `h0`). Z and P are tuned as well, so that H is not compared with an untuned opponent. H has twice as many candidates because of the initialisation;
the test on new seeds removes the optimism of that choice, but not the larger search, and the paper must say so.

**Test** (`configs/delay_confirm.yaml`, written by the script; seeds 10–19). Z, P and H, plus `pH`: no history under H's condition (left out if that is P). Same measures as before.

- **C1.** At k = 4, H recovers at least half of the loss, (H - P) / (Z - P) ≥ 0.5, and the interval of H - P is above 0. Judged separately for 1M and 3M steps.
- Both budgets, both measures and every tuning run are reported, whatever the outcome. There is no third round of conditions after the test on seeds 10–19.

InvertedDoublePendulum may stay unsolved: four steps are 200 ms there. It stays in the average.
