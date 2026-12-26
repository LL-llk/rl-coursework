# Third study: results of the final test (seeds 40–49)

Written 2026-12-10, right after the test finished. Design, the 40 settings and predictions G1–G6 are in [filter_design.md](filter_design.md); they were fixed before any run of this test started and were not changed afterwards.

- 2800 runs (40 settings × 7 tasks × seeds 40–49), 1M steps each, **0 failed**. SAC/BPQL (140 runs) is in section 7, the follow-up at k = 2 and 8 in section 8, the added ablation of the filter without averaging in section 9.
- Score: 0 = untrained policy, 1 = PPO without delay or noise (`k0_plain`, seeds 0–9), per task, then averaged over the 7 tasks. Intervals: 95% bootstrap over seeds within each task.
- Main measure: mean of the last 100 training episodes. Secondary: 20 evaluation episodes with the mean action.
- Commands: `python scripts/analyze_filter.py` → `results/processed/filter/*.csv`, `figures/filter_{methods,noise,delays}.{pdf,png}`.

## 1. Predictions

| | Prediction | Result (training score) | Held? |
|---|---|---|---|
| **G1 (main)** | F > M at k = 4, no noise | +0.11 [0.05, 0.18] | **Yes** (evaluation: +0.08 [−0.02, 0.17], not significant) |
| G2 | F recovers ≥ 80% of the loss | 99% [85, 114] with all no-delay runs; 95% [79, 114] with seeds 40–49 only | **Yes** |
| G3 | F > Direct and F > Aug | F − Direct −0.01 [−0.07, 0.05]; F − Aug +0.23 [0.17, 0.29] | **No** (F is not better than Direct) |
| G4 | F > M and F > H at 10% and 20% noise | 10%: F − M +0.02 [−0.03, 0.06], F − H +0.09 [0.05, 0.13]; 20%: F − M +0.05 [0.01, 0.09], F − H +0.10 [0.06, 0.13] | **No** (F − M not significant at 10%) |
| G5 | F > M and F > H on InvertedDoublePendulum, k = 4, no noise | F 1.01, M 0.37, H 0.05; both differences above 0 | **Yes** |
| G6 | Computation alone does not explain the gain | F − H30 +0.34 [0.28, 0.40]; H − H30 +0.12 [0.06, 0.17] | **Yes** |

Four of six held, two failed. The failures are reported as they are.

## 2. All settings at k = 4

| Setting | No noise | 10% noise | 20% noise | Seconds / run |
|---|---|---|---|---|
| Z: no delay | 0.97 [0.92, 1.02] | 0.75 | 0.60 | 280–291 |
| ZF: no delay + filter | — | 0.87 | 0.76 | 838–984 |
| P: no history | 0.60 [0.58, 0.63] | 0.46 | 0.40 | 289–313 |
| H: actions as inputs | 0.73 [0.70, 0.76] | 0.61 | 0.58 | 292–296 |
| H30: H with 30 epochs | 0.61 [0.57, 0.66] | — | — | 734 |
| Aug: H + critic on the current observation | 0.72 [0.69, 0.76] | 0.64 | 0.60 | 308–340 |
| M: one-step predictor + hindsight critic | 0.84 [0.80, 0.89] | 0.69 | 0.62 | 828–838 |
| Direct: Wang et al.'s Prediction† in PPO | 0.96 [0.92, 1.01] | 0.66 | 0.58 | 785–831 |
| Mema50: M + averaged weights, 50 model steps | 0.96 [0.91, 1.01] | — | — | 538 |
| **Mema: M + averaged weights** | **1.00 [0.95, 1.04]** | 0.69 | 0.61 | 832–882 |
| **F: learned filter + averaged weights** | 0.95 [0.91, 1.00] | **0.70** | **0.68** | 1027–1044 |

Evaluation scores tell the same story (`results/processed/filter/summary.csv`).

## 3. What the test shows

**3.1 Without noise, the prediction methods close the gap.** At k = 4 Mema (1.00), Direct (0.96), Mema50 (0.96) and F (0.95) are all within the interval of no delay (0.97). Differences among these four are not significant (F − Mema −0.04 [−0.11, 0.02]; F − Direct −0.01 [−0.07, 0.05]). The earlier M (0.84) is clearly below them.

**3.2 The gain over M comes from averaging the model weights, not from the filter.** Mema − M = +0.16 [0.09, 0.22]. Adding the filter on top of the averaged model gives nothing without noise and nothing at 10% noise (+0.01 [−0.03, 0.05]). The development run already pointed this way; the test confirms it. The likely reason: rolling a learned model forward k times compounds its errors, and a model that changes after every update gives the policy a moving input. Averaging the weights makes the predicted state stable (a slowly moving target, as in target networks). This explanation is plausible but was not tested directly.

**3.3 The filter helps with strong noise, and it helps even without delay.**
- At 20% noise F beats Mema by +0.07 [0.03, 0.10], M by +0.05 and every other delayed method.
- The filter used **without any delay** (ZF) beats plain PPO by +0.12 [0.05, 0.18] at 10% and +0.15 [0.10, 0.21] at 20% noise. So the filter works as a denoiser, a benefit separate from handling delay.
- Consequence for the paper: with noise, plain PPO without delay is no longer the right "upper reference". Delayed F at 20% noise (0.68) scores above undelayed plain PPO (0.60), so "recovered" is above 100% against Z but 78% [67, 90] against ZF. Report both, and use ZF as the fair reference.

**3.4 Longer delays: the gap between methods grows.** Training score, no noise:

| k | P | H | M | F |
|---|---|---|---|---|
| 1 | 0.80 | 0.92 | 0.99 | 0.94 |
| 2 | 0.79 | 0.82 | 0.91 | 0.98 |
| 4 | 0.60 | 0.73 | 0.84 | 0.95 |
| 8 | 0.40 | 0.60 | 0.75 | 0.91 |

At k = 8, F − M = +0.16 [0.11, 0.21] and F − H = +0.31. At k = 1, F and M do not differ (−0.05 [−0.12, 0.02]). Mema and Direct were not run at k ≠ 4, so at k = 8 the gain of F over M **cannot** be split into "filter" and "averaging"; given 3.2, averaging probably explains most of it. Do not claim otherwise. **Update:** the follow-up in section 8 ran Mema and Direct at k = 2 and 8; at k = 8 averaging explains all of the gain.

**3.5 InvertedDoublePendulum.** It is the task that separates methods. Without noise at k = 4: P 0.01, H 0.05, Aug 0.07, M 0.37, Direct 0.67, F 1.01, Mema 1.00, Mema50 1.03. With 10% or 20% noise **every delayed method fails** (≤ 0.03), while ZF without delay reaches 0.87 and 0.31. So none of our methods solves this task under delay plus noise.

**3.6 Computation.** Seconds per run (CPU, 1M steps): PPO 280, H 292, Mema50 538, M 828, Mema 832, Direct 785, F 1035. More epochs for H (H30, 2.5× the time) **lowers** its score from 0.73 to 0.61, so extra updates do not explain the gain. The cheapest version that closes the gap is Mema50: 1.9× the time of PPO, 0.65× the time of M, score 0.96.

**3.7 Per task.** Reacher and InvertedPendulum hardly separate the methods (all near 1 except P on InvertedPendulum). Swimmer is mostly limited by noise, not by delay. HalfCheetah has wide intervals (some seeds of plain PPO reach 3000+, others 1400), so differences there are not reliable. Walker2d and Hopper show the clearest gains of prediction over actions as inputs.

## 4. Checks of plausibility

- No-delay PPO scores 0.97 on seeds 40–49 against 1.00 on seeds 0–9 (the reference) and 0.96 over all 40 no-delay seeds: consistent.
- P and H at k = 4 (0.60, 0.73) match the predict test on seeds 20–29 (0.59, 0.73). M is 0.84 here and 0.89 there; intervals overlap.
- Development (seeds 100–102) gave F 1.01, Mema 0.95, M 0.89; the test gives 0.95, 1.00, 0.84. The order of F and Mema flipped, which is what one expects from three seeds; the selection was not repeated.
- Prediction errors of the learned model are 1–3 orders of magnitude below the error of using the stale observation (`prediction_error.csv`), so the predictor does what it is meant to do.
- One no-delay InvertedDoublePendulum run (seed 49) has evaluation 995 against training 7365: a single fall in evaluation, kept as is.

## 5. What can be claimed

- Predicting the current state from the last observation and the actions taken, in PPO, recovers essentially all of the loss from a 4-step delay without noise (Mema 1.00, F 0.95 against 0.97 without delay), while feeding the actions to the network recovers about a third.
- A simple change, averaging the model weights, explains the step from M (0.84) to ≈ 1.0. This is the main new empirical point; it is small and should be stated modestly.
- A learned filter adds robustness to strong sensor noise (20%), and also helps without delay.
- Wang et al.'s Prediction† carried over to PPO (Direct) does as well as our best variants without noise but worse under noise (0.58 against F 0.68 at 20%).

What cannot be claimed: that the filter is why F beats M without noise; that F beats published methods without noise; that anything solves InvertedDoublePendulum under delay plus noise; that the methods are cheap (they cost 1.9–3.7× PPO in time).

## 6. Qualitative traces (added after the test, descriptive)

`figures/traces_idp.pdf`, `results/processed/traces/seen_error_summary.csv`. The saved policies were replayed on evaluation episode 0; all 150 replays give exactly the logged return.

| Error of what the policy sees (RMS in observation std, mean over seeds 40–49) | P | H | M | Mema | F |
|---|---|---|---|---|---|
| InvertedDoublePendulum | 1.06 | 0.96 | 0.115 | **0.036** | 0.072 |
| Hopper | 0.80 | 0.70 | 0.022 | 0.022 | **0.018** |
| Walker2d | 0.55 | 0.58 | 0.115 | 0.105 | **0.086** |

- With P and H the policy sees a value 4 steps old; on InvertedDoublePendulum the pendulum is already falling when the policy sees it start, and the episode ends after about 14 steps (P) or a median of 53 (H).
- The predictors see the current value with an error 5–30 times smaller. On InvertedDoublePendulum the averaged model is about 3 times more accurate than M (0.036 against 0.115), consistent with the explanation in 3.2 that averaging gives a better predicted state. On Hopper and Walker2d the difference between M and Mema is small, as is their difference in score.
- In the example (seed 40) M tracks the angle closely but the motion is jerkier and the pendulum falls at step 75; Mema and F hold it for the full 1000 steps.
- Caveat: each policy visits its own states, so these errors are not a controlled comparison of the predictors, and one episode per seed is a small sample.

## 7. SAC without delay and BPQL at k = 4 (140 runs, 0 failed, seeds 40–49)

`python scripts/analyze_bpql.py` (written before the results were seen) → `results/processed/bpql/{kept,returns,time}.csv`. No prediction was made for BPQL (see `filter_design.md`). Own implementation of BPQL with the settings of Kim et al.'s Table 3, not tuned by us.

**Share of the no-delay score that is kept** (per task with 0 = untrained policy; each method against its own base algorithm without delay; training score; 95% bootstrap over seeds):

| Method (k = 4, no noise) | Kept | HalfCheetah | Hopper | InvDoublePend. | InvPend. | Reacher | Swimmer | Walker2d |
|---|---|---|---|---|---|---|---|---|
| BPQL (against SAC) | 0.95 [0.92, 1.00] | **0.65** | 0.94 | 0.96 | 0.94 | 1.00 | 1.07 | 1.10 |
| P (against PPO) | 0.63 [0.59, 0.68] | 0.74 | 0.43 | 0.01 | 0.64 | 1.01 | 0.94 | 0.63 |
| H | 0.75 [0.71, 0.81] | 0.95 | 0.82 | 0.05 | 0.98 | 1.02 | 0.91 | 0.55 |
| M | 0.87 [0.81, 0.95] | 0.83 | 1.00 | 0.36 | 1.00 | 1.00 | 1.02 | 0.89 |
| Mema | 1.03 [0.96, 1.11] | 1.17 | 1.02 | 0.98 | 1.01 | 1.00 | 1.04 | 0.95 |
| F | 0.98 [0.92, 1.06] | 0.92 | 0.99 | 0.99 | 1.01 | 1.01 | 1.04 | 0.93 |

Evaluation gives the same picture (BPQL 0.96 [0.91, 1.02], F 0.98, Mema 1.02).

**Returns (last 100 training episodes, mean over seeds):**

| | HalfCheetah | Hopper | InvDoublePend. | InvPend. | Reacher | Swimmer | Walker2d | Seconds / run |
|---|---|---|---|---|---|---|---|---|
| SAC, no delay | 10043 | 2918 | 9329 | 981 | −5 | 72 | 4210 | 12176 |
| BPQL, k = 4 | 6284 | 2745 | 8925 | 926 | −5 | 77 | 4637 | 11841 |
| PPO, no delay | 1991 | 1989 | 7887 | 952 | −7 | 74 | 2595 | 280 |
| Mema, k = 4 | 2438 | 2033 | 7738 | 964 | −8 | 78 | 2474 | 832 |
| F, k = 4 | 1778 | 1968 | 7771 | 958 | −7 | 77 | 2421 | 1035 |

What this shows:
- **Relative to its own base algorithm, our best PPO variants keep as much as BPQL keeps of SAC** (Mema 1.03, F 0.98, BPQL 0.95; the intervals overlap). This is the fair comparison of how well the delay is handled.
- **In absolute return SAC/BPQL is much stronger** on HalfCheetah, Hopper and Walker2d: BPQL with a 4-step delay beats PPO without any delay on these tasks. Our methods do not close the gap between PPO and SAC, and the paper must say so. This difference comes from the base algorithm (off-policy, replay buffer, 1 update per step), not from the handling of the delay.
- BPQL's one clear loss is HalfCheetah (keeps 0.65); our averaged predictor keeps all of it there.
- Cost: one SAC or BPQL run took about 3.3 hours on 1 CPU core, 42 times a PPO run and 11–14 times Mema or F. Sample efficiency is equal (1M steps each); wall-clock time is not.
- Limits: one delay (4), no noise, no tuning of BPQL by us; the "kept" share depends on the 0 point (untrained PPO policy, used for both algorithms).

## 8. Follow-up: Mema and Direct at k = 2 and 8 (added after the test; 280 runs, 0 failed, seeds 40–49)

Design and predictions K1–K3 written before the runs: [followup_k_design.md](followup_k_design.md). `python scripts/analyze_followup_k.py` (unchanged) → `results/processed/followup_k/*.csv`. P, H, M and F at the same delays are the runs of the test (same seeds).

**Training score, no noise:**

| k | P | H | M | Direct | Mema | F |
|---|---|---|---|---|---|---|
| 2 | 0.79 | 0.82 | 0.91 [0.86, 0.96] | 0.92 [0.87, 0.97] | 0.89 [0.84, 0.94] | 0.98 [0.94, 1.03] |
| 4 | 0.60 | 0.73 | 0.84 | 0.96 | 1.00 | 0.95 |
| 8 | 0.40 | 0.60 | 0.75 [0.72, 0.78] | 0.77 [0.73, 0.80] | 0.95 [0.90, 1.00] | 0.91 [0.87, 0.94] |

**Predictions:**

| | Prediction | Result | Held? |
|---|---|---|---|
| K1 | Mema − M above 0 at k = 8 | +0.20 [0.14, 0.26] (evaluation +0.23 [0.15, 0.31]) | **Yes** |
| K2 | \|F − Mema\| ≤ 0.05 at k = 8 | −0.04 [−0.10, 0.02] (evaluation −0.07 [−0.13, −0.00]) | **Yes** |
| K3 | Mema − M at k = 2 not entirely below 0 | −0.02 [−0.09, 0.05] | **Yes** |

**What it adds:**
- **The gain of F over M at k = 8 (+0.16) is explained by averaging, as at k = 4.** Mema alone gives +0.20; the filter on top adds nothing (−0.04, slightly negative in evaluation). Section 3.4's open question is answered.
- **Averaging scales with the delay; the direct network does not.** At k = 8 Mema beats Direct by +0.18 [0.12, 0.24]; Direct is no better than M (+0.02 [−0.03, 0.07]) and fails on InvertedDoublePendulum (0.02, against Mema 0.93). At k = 4 the two were level (Mema − Direct +0.04). Rolling an averaged one-step model forward 8 times works better here than one network mapping 8 actions at once. This was not predicted (no prediction was made for Direct).
- **At k = 2 averaging gives nothing and F is best.** Mema 0.89 is not above M (0.91) and is below its own score at k = 4 (1.00) and k = 8 (0.95), which is unexpected. F − Mema at k = 2 is +0.09 [0.03, 0.16]. The low Mema score comes from HalfCheetah (0.75), InvertedDoublePendulum (0.77) and Swimmer (0.79); HalfCheetah has wide intervals throughout. We have no tested explanation; a possible one is that with a short rollout the moving average makes the model lag while the policy's state distribution is still changing, which costs more than the compounding error it removes. Report it as an unexplained result, not as a finding about the filter.
- Overall order without noise: at short delay the methods are close (all prediction methods 0.89–0.98); the advantage of averaged prediction grows with the delay (k = 8: Mema 0.95 against H 0.60 and Direct 0.77).
- Cost at k = 8 (seconds per run, shared CPU, so only roughly comparable): Mema 1259, M 1438, F 1582, Direct 792, H 306.

## 9. Added ablation: the filter without averaged weights (added after all results; 140 runs, 0 failed, seeds 40–49)

Design and predictions L1–L2 written before the runs: [ablation_filter_design.md](ablation_filter_design.md). `python scripts/analyze_ablation_filter.py` (unchanged) → `results/processed/ablation_filter/*.csv`. M, Mema and F are the runs of the test (same seeds). This is a check added after all results were seen, not part of the planned test.

**Training score, k = 4 (2 × 2: averaging × filter):**

| | No noise | 20% noise |
|---|---|---|
| M (no averaging, no filter) | 0.84 [0.79, 0.89] | 0.62 [0.60, 0.65] |
| Mema (averaging) | 1.00 [0.95, 1.04] | 0.61 [0.59, 0.64] |
| **Fnoema (filter, no averaging)** | **0.86 [0.81, 0.91]** | **0.66 [0.62, 0.69]** |
| F (filter and averaging) | 0.95 [0.91, 1.00] | 0.68 [0.65, 0.71] |

**Predictions:**

| | Prediction | Result | Held? |
|---|---|---|---|
| L1 | Fnoema − Mema below 0 at 0% noise | −0.14 [−0.20, −0.07] (evaluation −0.10 [−0.19, −0.02]) | **Yes** |
| L2 | Fnoema − M above 0 at 20% noise | +0.03 [−0.01, 0.08] (evaluation +0.04 [−0.00, 0.08]) | **No** |

**Other comparisons (not predicted), training score:**

| | 0% noise | 20% noise |
|---|---|---|
| F − Fnoema (what averaging adds to the filter; the clean axis) | +0.09 [0.03, 0.16] (eval +0.07 [−0.02, 0.15]) | +0.02 [−0.02, 0.06] |
| Fnoema − M (what the filter adds without averaging; approximate) | +0.02 [−0.05, 0.09] | +0.03 [−0.01, 0.08] |
| Fnoema − Mema | −0.14 [−0.20, −0.07] | +0.04 [0.00, 0.09] |
| Mema − M | +0.16 [0.09, 0.22] | −0.01 [−0.05, 0.03] |
| F − M | +0.11 [0.05, 0.18] | +0.05 [0.01, 0.09] |

**What it shows:**
- **Without noise the filter does not replace averaging.** Without averaged weights the filtered predictor scores like M (0.86 against 0.84), far below Mema (1.00). On InvertedDoublePendulum it fails as M does (0.36 against M 0.37, Mema 1.00, F 1.01). Along the clean axis, averaging adds +0.09 [0.03, 0.16] to the filter. So the gain over M comes from averaging the model weights specifically, not from any mechanism that smooths the predicted state. This strengthens the main claim.
- **Under 20% noise, the filter alone is not clearly better than M (L2 failed).** Neither part on its own gives a clear gain (filter alone +0.03 [−0.01, 0.08], averaging alone −0.01); only the two together are clearly above M (F − M +0.05 [0.01, 0.09]) and above Mema (+0.07 [0.03, 0.10], section 3). The claim "the filter handles noise" must therefore be stated for F (filter together with averaging), not for the filter alone. Without delay the filter alone does help under noise (ZF − Z, section 3); with a 4-step delay that is not shown.
- Per task (descriptive only): under 20% noise the filter alone gives most of F's gain on Walker2d (Fnoema 0.65, M 0.41, F 0.69), but none on Hopper (Fnoema 0.65, M 0.67, F 0.85), where only the combination helps. Without noise Fnoema is high on HalfCheetah (0.99 against M 0.83), a task with wide intervals throughout.
- Limits: the filter axis is not clean (Fnoema and F use 100 instead of 200 model steps and give the critic the filtered estimate), one delay (4), 10 seeds. Cost: 1020 s per run, as F (1035 s).
