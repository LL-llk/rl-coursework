# Design of the delay study

Written on 2026-12-07, before any of the runs below. Anything changed after seeing results must be marked as such here.

## Question

When observations reach the agent k steps late, how much return does PPO lose on the MuJoCo tasks of the PPO paper, and how many of its own recent actions
must be added to the input to recover it?

**Why it matters.** Biological and assistive control works with late feedback (nerve conduction, sensing, filtering, communication). The PPO paper assumes
that the current state is observed without delay.

**What exists.** A constant delay can be turned back into a Markov problem by adding the actions taken since the last available observation to the state.
Bouteiller et al. (ICLR 2021, arXiv:2010.02966) study this for SAC-type methods with random delays.
What we add: PPO with the paper's settings, a sweep over delays, and an ablation of how many actions are needed and whether a longer input alone helps.

## Setup

- `src/openai_style.py`, PPO with clipping 0.2, settings of `configs/openai_table1.yaml`, 1M steps. Nothing is tuned for any variant.
- `src/delay.py`: the policy and value function see o_{t-k} and, depending on the variant, the last H actions or N extra past observations. Rewards are not delayed.
- 7 tasks, 10 seeds (0–9) per variant. `configs/delay_main.yaml`, `configs/delay_ablation.yaml`, `configs/openai_diagnosis.yaml`.

| Group | Variants |
|---|---|
| Main | no delay; delay k = 1, 2, 4, 8, each without history and with the last H = k actions |
| Ablation at k = 4 | H = 1, 2, 8 actions; 4 extra past observations and no actions |
| Control | no delay, last 4 actions |

One step lasts 8 ms (Hopper, Walker2d), 20 ms (Reacher), 40 ms (InvertedPendulum, Swimmer) or 50 ms (HalfCheetah, InvertedDoublePendulum), so the same k is a different
time on each task. Results are given in steps and in milliseconds.

## Measures

- Main: mean return of the last 100 training episodes, scaled per task so that the untrained policy is 0 and the mean of PPO without delay is 1, then averaged over tasks.
- Secondary: 20 episodes with the mean action after training, on reset seeds not used in training.
- 95% bootstrap intervals, resampling seeds within each task. All runs are reported.

## Predictions

1. **Loss.** Without history the score falls as k grows, and at k = 4 it is below PPO without delay on at least 5 of 7 tasks.
2. **Recovery (main hypothesis).** At k = 4, adding the last 4 actions recovers at least half of the lost score, and the interval of the gain is above 0.
3. **Length.** At k = 4, H = 2 recovers less than H = 4, and H = 8 is not better than H = 4.
4. **Information, not input size.** At k = 4, four extra past observations recover less than four actions.

Each can fail. For example, the larger input may slow learning enough to cancel its benefit within 1M steps.

## Separate diagnosis: "no clipping" on HalfCheetah

The paper reports a very negative HalfCheetah score without clipping, and we do not. Last round of tests, HalfCheetah only, seeds 0–5, with and without clipping: no observation
normalisation, advantages standardised per minibatch, advantages not standardised. The paper mentions none of the three. All are reported and Table 1 does not change.

**Added after the first diagnosis results (2026-12-07, exploratory):** without observation normalisation, "no clipping" ended below the untrained policy on HalfCheetah in most
seeds. `configs/openai_noobsnorm.yaml` therefore repeats that change on all 7 tasks, with and without clipping.
