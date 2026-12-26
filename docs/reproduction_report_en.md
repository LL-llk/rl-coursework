# Reproduction of the PPO paper: MuJoCo experiments

English version of [reproduction_report.md](reproduction_report.md). Table 1 and Figure 3 of Schulman et al. (2017) at the paper's full
budget of 1M steps per run. Not reproduced: Atari and Figure 4 (Roboschool).

## Summary

| Claim in the paper | Outcome |
|---|---|
| Clipping with ε = 0.2 is the best of 11 objectives | **Reproduced** with 6 seeds. Its lead over ε = 0.1 and fixed KL with β = 1 or 3 is small, and those intervals include or touch 0 |
| Order of the 11 objectives | **Largely reproduced**: Spearman correlation with the paper 0.97 (6 seeds), 0.85 (the paper's 3 seeds) |
| No clipping or penalty is worst | **Reproduced**, far below all others |
| Its average score is negative (-0.39), because of HalfCheetah | **Not reproduced reliably**: -0.01, 95% interval -0.49 to 0.31. Our negative scores come mainly from Reacher |
| PPO learning curves | **Roughly reproduced**: final returns are close to the paper on each task |
| PPO beats the other methods on almost all tasks | **Partly reproduced**: against a corrected TRPO, PPO is fairly clearly ahead on 3 tasks, close on 3 and behind on Reacher. Against our tuned A2C, its mean is higher on 3 of 7 |
| A2C, A2C + Trust Region and CEM curves | **Partly reproduced**: both A2C versions learn InvertedDoublePendulum as in the paper, but do better than the paper on HalfCheetah and Reacher. CEM differs on several tasks, most on Swimmer |

## Protocol

- **Main setup**: `src/openai_style.py`, a PyTorch port of OpenAI's 2017 code. Settings stated in the paper follow the paper; the rest follow
  the code, without annealing, which the paper's Table 3 does not list. See [hyperparameters.md](hyperparameters.md).
- The settings were fixed before the full runs. PPO was not tuned and no seed was dropped. Seeds 0–2 match the paper's number of seeds; seeds 3–5
  were planned in advance to show how much three seeds vary.
- **First attempt**: the paper's hyperparameters inside CleanRL's environment wrappers, 3 seeds. Clipping and the KL penalties tied at 0.91 and
  "no clipping" scored -0.08. The two setups differ in several details that were changed together, so we cannot say which one matters.
- Runs: 462 for Table 1, 294 for Figure 3 (plus 42 replaced A2C runs), 1484 for tuning, 336 for sensitivity, 120 for the diagnosis without observation normalisation and similar changes, and 315 in the first
  attempt. None failed.

## Table 1: surrogate objectives

Score: mean return of the last 100 training episodes, scaled per task so that the untrained policy (unclipped N(0, 1) actions) is 0 and the best
of the 11 seed means is 1, then averaged over tasks and seeds. Intervals are 95% bootstrap intervals that resample seeds within each task and
keep the two reference points fixed. Each column is scaled with its own data.

| Objective | Paper | Seeds 0–2 | Seeds 3–5 | 6 seeds | 95% interval |
|---|---|---|---|---|---|
| No clipping or penalty | -0.39 | -0.33 | 0.28 | -0.01 | -0.49 – 0.31 |
| Clipping, ε = 0.1 | 0.76 | 0.88 | 0.90 | 0.91 | 0.87 – 0.96 |
| **Clipping, ε = 0.2** | **0.82** | 0.91 | **0.96** | **0.96** | 0.90 – 1.02 |
| Clipping, ε = 0.3 | 0.70 | 0.86 | 0.74 | 0.82 | 0.76 – 0.88 |
| Adaptive KL, target 0.003 | 0.68 | 0.76 | 0.76 | 0.78 | 0.72 – 0.84 |
| Adaptive KL, target 0.01 | 0.74 | 0.83 | 0.80 | 0.83 | 0.79 – 0.88 |
| Adaptive KL, target 0.03 | 0.71 | 0.79 | 0.81 | 0.82 | 0.78 – 0.87 |
| Fixed KL, β = 0.3 | 0.62 | 0.70 | 0.74 | 0.74 | 0.68 – 0.79 |
| Fixed KL, β = 1 | 0.71 | 0.87 | 0.84 | 0.88 | 0.81 – 0.94 |
| Fixed KL, β = 3 | 0.72 | **0.92** | 0.82 | 0.89 | 0.84 – 0.93 |
| Fixed KL, β = 10 | 0.69 | 0.80 | 0.77 | 0.80 | 0.77 – 0.83 |
| Spearman correlation with the paper | | 0.85 | 0.90 | 0.97 | |

The paper does not say whether its "best result" is a seed mean or a single run. With the best single run as 1, the scores of the clipping and KL
settings are 0.15 to 0.22 lower (clipping with ε = 0.2: 0.74). We therefore compare the order and not the absolute scores.

### Why "no clipping" differs from the paper

**Three seeds cannot measure this row.** The -0.33 of seeds 0–2 looks like a match, but comes mostly from one Reacher run (return -1063). Any 3 of
the 6 seeds give between -0.34 and 0.31. Without clipping, the KL divergence per update is about 0.1–0.2 on HalfCheetah (0.03 with clipping) and
6–15 on Reacher (0.04 with clipping).

**Differences from OpenAI's code do not explain it.** We ported the August 2017 version (`d9f194f`) without its annealing, while the version released
on the paper's date is `da99706` (July). We tested each algorithmic difference on all 7 tasks with 6 seeds. The rule in
`configs/openai_sensitivity.yaml`, written before the runs, was to report every variant and leave the main table unchanged. Scores use the main
table's reference points.

| Change | No clipping | 95% interval | No clipping, without Reacher | Clipping, ε = 0.2 | 95% interval |
|---|---|---|---|---|---|
| Main setup | -0.01 | -0.49 – 0.31 | 0.22 | 0.96 | 0.90 – 1.02 |
| Adam epsilon 1e-8 | 0.11 | -0.04 – 0.23 | 0.18 | 1.00 | 0.94 – 1.06 |
| Clipped value loss | -0.70 | -1.37 – -0.06 | 0.19 | 0.64 | 0.61 – 0.68 |
| Both (July code) | -0.11 | -0.65 – 0.20 | 0.18 | 0.63 | 0.60 – 0.67 |
| Linear annealing of stepsize and ε | 0.65 | 0.58 – 0.71 | 0.60 | 0.93 | 0.88 – 0.97 |
| Paper | -0.39 | | | 0.82 | |

- Without Reacher, the four variants that do not anneal score 0.18 to 0.22. Their different totals come mainly from a few collapsed Reacher runs.
- The paper's -0.39 lies inside the intervals of the main setup and of the July code, so seed variation could account for the difference in the
  number. This does not mean that the number is reproduced.
- The paper attributes the negative score to HalfCheetah. All 30 of our HalfCheetah runs without clipping, over the five variants, end above the
  untrained policy (-647; the worst run has -264). The next section tests three more details.
- "No clipping" is below clipping with ε = 0.2 in all five variants, so the paper's conclusion does not depend on these choices.
- Table 1 was not rerun in full with the July code, so the order of all 11 objectives under it is unknown.

**Details that the paper does not state (exploratory).** Three more changes on HalfCheetah, 6 seeds, mean return of the last 100 episodes (untrained: -647).

| Change | No clipping | Runs below the untrained policy | Clipping, ε = 0.2 |
|---|---|---|---|
| Main setup | 308 | 0 of 6 | 2040 |
| Advantages standardised per minibatch | 680 | 0 of 6 | 2906 |
| Advantages not standardised | about -700,000 | 4 of 6 | 1855 |
| No observation normalisation | -1116 | 4 of 6 | 1208 |

The last one gives a HalfCheetah result like the paper's, so we ran it on all 7 tasks (added after seeing the HalfCheetah result):

| | No clipping | 95% interval | HalfCheetah | Without Reacher | Clipping, ε = 0.2 |
|---|---|---|---|---|---|
| Main setup | -0.01 | -0.49 – 0.31 | 0.36 | 0.22 | 0.96 |
| No observation normalisation | -0.23 | -1.10 – 0.24 | -0.17 | 0.09 | 0.84 |
| Paper | -0.39 | | "very negative" | | 0.82 |

Both scores move towards the paper, and HalfCheetah becomes negative. This is **not an explanation of the paper's result**: the interval is wide, the negative average still comes mainly from one Reacher
run (-1889), the paper does not say whether it normalised observations, and both OpenAI versions do. The task and simulator versions (gym `-v1` against Gymnasium `-v4`) remain untested.

Figures: `figures/table1_vs_paper.pdf`, `figures/sensitivity_none.pdf`. Numbers of this section: `scripts/analyze_diagnosis.py`.

## Figure 3: comparison with other algorithms

Mean return of the last 100 training episodes, 6 seeds. In brackets: the paper, **read off its plot by eye, so approximate**.

| Task | PPO, ε = 0.2 | TRPO (corrected) | TRPO (std not trained) | Vanilla PG | A2C | A2C + Trust Region | CEM, tuned (50 candidates) | CEM, 200 candidates (extra) |
|---|---|---|---|---|---|---|---|---|
| HalfCheetah | 2040 (1830) | 1476 | -194 (0) | 774 (620) | 2068 (1000) | 1712 (930) | -909 (-350) | -625 |
| Hopper | 2007 (2200) | 1993 | 1724 (2050) | 1723 (2300) | 892 (630) | 1137 (950) | 800 (510) | 757 |
| InvertedDoublePendulum | 7491 (7900) | 6483 | 214 (200) | 1071 (200) | 8029 (6700) | 7836 (6200) | 132 (100) | 146 |
| InvertedPendulum | 952 (960) | 587 | 920 (910) | 986 (980) | 985 (1000) | 991 (985) | 971 (600) | 802 |
| Reacher | -7.2 (-7) | -4.6 | -118 (-115) | -19.6 (-11) | -7.1 (-25) | -10.1 (-27) | -98.5 (-77) | -48.3 |
| Swimmer | 91 (107) | 88 | 101 (120) | 62 (63) | 33 (28) | 38 (36) | 310 (3) | 48 |
| Walker2d | 2737 (2900) | 2627 | 1899 (1050) | 1308 (1200) | 1089 (750) | 1216 (670) | 160 (730) | 200 |

The paper has a single TRPO curve. Its values are shown in the "std not trained" column for the following reason.

**The paper's TRPO may be affected by a bug.** The TRPO code released on the paper's date (`da99706`) does not include the policy's log standard
deviation in the optimised variables; this was fixed on 2018-01-26 (`ebb8aff`). We ran both versions. With the bug, Reacher (-118, paper about -115),
InvertedDoublePendulum (214, paper about 200) and HalfCheetah stay at the paper's low level, and the corrected version learns all three. Walker2d
does not fit (about 1900 against 1050). This is circumstantial evidence and not proof, because the paper does not say which TRPO code it used.

**PPO against corrected TRPO.** PPO's mean is higher on 6 of 7 tasks. PPO wins 78% to 83% of the seed pairs on InvertedDoublePendulum,
InvertedPendulum and HalfCheetah. The gap is small on Hopper, Swimmer and Walker2d, and every TRPO seed beats PPO on Reacher. With seeds 0–2 only,
PPO's mean is higher on just 2 tasks, so three seeds would change this conclusion.

**PPO against A2C.** PPO's mean is higher than A2C's on only 3 of 7 tasks (Hopper, Swimmer, Walker2d), where it wins 92% to 100% of the seed pairs. On HalfCheetah, Reacher and the
two pendulum tasks A2C is level or slightly ahead. Against A2C + Trust Region, PPO's mean is higher on 5 of 7 tasks, but it wins only 33% of the seed pairs on HalfCheetah. The paper's
"PPO outperforms the previous methods on almost all tasks" is therefore weaker here than in the paper. One reason may be the tuning: A2C had 50 settings to choose from and anneals its stepsize,
and PPO uses the paper's settings without tuning or annealing. On InvertedDoublePendulum A2C needs most of the 1M steps and PPO only about 0.3M.

**Tuning of A2C, A2C + Trust Region and CEM.** The paper gives no settings for them. We searched on separate seeds (100 and 101) with one setting for all tasks, and chose only by our own
score, never by closeness to the paper. PPO, TRPO and vanilla PG were not tuned.
- *A2C*, 50 settings in three rounds. The first two rounds (26 settings, no annealing) chose a setting with 0.649 and InvertedDoublePendulum at 839. The third (24 settings) was added because this was far from the
  paper. It includes linear annealing of the stepsize, as in OpenAI's `a2c`, and advantage standardisation. Annealing raised the best score to 0.842 and InvertedDoublePendulum to 8029. The chosen setting has the longest rollout and
  largest learning rate of that round, so a better one may lie outside. The 42 replaced runs are kept in `results/raw/openai_fig3_superseded`. Our A2C now clearly exceeds the paper's on HalfCheetah and Reacher.
- *A2C + Trust Region*, 48 settings: the gradient correction of ACER (Wang et al., 2016) applied to the Gaussian policy of A2C, our own implementation. The chosen trust region (δ = 1) is the larger of the two tested.
- *CEM*, 8 settings. The chosen one uses 50 candidates per iteration and reaches 310 on Swimmer against about 3 in the paper. An extra run, added after seeing this, uses 200 candidates,
  the default of the original code: Swimmer falls to 48. The number of candidates thus explains much of the difference, but not all of it, and the paper's setting is unknown. Swimmer also dominates
  the tuning score: without it the chosen setting leads only by 0.31 to 0.30.

## Limitations

- Gymnasium `-v4` tasks with MuJoCo 2.3.3 instead of gym `-v1`: absolute returns are not directly comparable.
- Six seeds per task are still few. PPO on HalfCheetah ranges from 1281 to 3568.
- TRPO uses OpenAI's 2017 settings (32 hidden units, batches of 1024 steps, λ = 0.98), so the comparison is between complete setups and not only between algorithms.
- Shaded areas in our Figure 3 are the minimum and maximum over seeds; the paper does not define its shading.
