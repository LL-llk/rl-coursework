# Lab notebook

Server time is UK time + 8 h; dates below are UK.

**2026-12-06.** First full attempt: the paper's hyperparameters inside CleanRL's environment wrappers (`paper_mujoco.yaml`,
`fig3_*.yaml`), 315 runs, seeds 0–2, no failures. Clipping did not beat the KL penalties (all 0.91) and "no clipping" scored -0.08
against -0.39 in the paper. TRPO (sb3-contrib) was above PPO on 4 of 7 tasks.

**2026-12-06/07, night.** Compared CleanRL with OpenAI's 2017 code; found the differences listed in `hyperparameters.md`. Ported
that code (`src/openai_style.py`). Settings fixed before the full runs; seeds 0–2 are the paper's protocol and seeds 3–5 were planned
in advance. Also found that the TRPO released on the paper's date never trained the log standard deviation, so TRPO was run both ways.
- *Mistake:* from a 60k-step smoke test I concluded that "no clipping" fails on HalfCheetah as the paper says. At 1M steps it does not.
- *Mistake:* after seeds 0–2 the "no clipping" score (-0.33) looked like a match. Seeds 3–5 gave 0.28. One Reacher run caused it.
- A2C and CEM (first attempt: library defaults and a linear policy) were redone in the same setup, with a small search on separate
  seeds 100 and 101. 672 reported runs and 336 tuning runs, no failures.
- Atari runs were prepared and then withdrawn from the queue.

**2026-12-07.** Looking for the cause of the "no clipping" difference. Without clipping the KL divergence per update is far larger than
with it (for example 0.1–0.2 against 0.03 on HalfCheetah, 6–15 against 0.04 on Reacher). The July and August versions of OpenAI's code
differ in Adam epsilon, value loss and annealing; `configs/openai_sensitivity.yaml` tests each one. The rule written before running:
report all of them and keep the main table unchanged. The A2C search had picked the largest learning rate of its grid, so the grid was
extended.

**2026-12-07, evening.** Sensitivity runs (336) and second A2C round (140) finished without failures.
- None of the code differences explains the paper's "no clipping" row. Scores: main -0.01, Adam epsilon 1e-8 0.11, clipped value loss
  -0.70, both -0.11, annealing 0.65. Without Reacher the four variants that do not anneal are at 0.18 to 0.22, so the spread is mostly a few
  collapsed Reacher runs. No HalfCheetah run in any variant is below the untrained policy, unlike the paper's explanation.
- Clipped value loss gets closer to or below the paper's number only through Reacher. Not adopted, as decided in advance.
- Clipped value loss also lowers clip 0.2 from 0.96 to 0.64. Table 1 was not rerun with the July code, so its ordering there is unknown.
- A2C: the wider grid picks the same setting (0.649; next 0.645 and 0.637), so the Figure 3 runs stand.

**2026-12-07, late evening.** Started the delay study (`delay_study_design.md`, written before its runs): 980 runs, 10 seeds. Queued after it:
- A2C, third round (linear annealing as in OpenAI's a2c, advantage standardisation), and a first search for A2C + Trust Region, which was missing. 24 and 48 settings.
- CEM: the tuned setting uses 50 candidates per batch. With 200, the default of the original code, the tuning runs on Swimmer reach only 5 to 38 (std 0.03 to 0.3),
  close to the paper's 3. An extra, clearly labelled CEM run with 200 candidates is added to Figure 3's table; the tuned baseline stays.
- "No clipping" on HalfCheetah: without observation normalisation it ends below the untrained policy in most seeds, as the paper says. Follow-up on all tasks queued.

**2026-12-07, night. Delay study finished** (980 runs, 0 failed), results in `delay_study_results.md`. The main hypothesis failed: at k = 4 the last 4 actions recover 18% of the loss
[7%, 28%], not half, and nothing in the evaluation episodes. Predictions 1 and 4 held; of prediction 3 only the part about H = 8. History also costs 0.21 without delay, mostly on
Walker2d. Added afterwards: per-task differences with intervals (`comparisons_per_task.csv`). No prediction or measure was changed.

**2026-12-07, night.** Follow-up to the failed main hypothesis, design in `delay_followup_design.md`, written before its runs. (1) Why action history costs score: random inputs, zero
initial weights, history for one network only; 490 runs. (2) Other training conditions, tuned on seeds 100-102 for the arms with and without history (588 runs), then one test on
the unused seeds 10-19. New options in `openai_style.py`; two stored Hopper runs (no delay; delay 4 with 4 actions) are repeated exactly over their first 40,000 steps. The original result stays as it is.

**2026-12-07, around midnight.** A2C, A2C + Trust Region, CEM with 200 candidates and the runs without observation normalisation are finished, 0 failed. Stepsize annealing was the missing piece for A2C:
InvertedDoublePendulum 839 -> 8029 (paper about 6700). The old A2C runs are kept as superseded. A less welcome consequence: PPO's mean now beats A2C on 3 of 7 tasks instead of 7 of 7. CEM with 200 candidates gets
48 on Swimmer instead of 310. Without observation normalisation, "no clipping" scores -0.23 [-1.10, 0.24] and HalfCheetah is negative, but the average still depends on one Reacher run.

**2026-12-08, 01:20.** First part of the follow-up finished (490 runs, 0 failed), results in `delay_followup_results.md`. F1 held: random inputs cost 0.41 without delay, twice as much as real actions.
F2 failed narrowly (zero initial weights remove 43% of the cost, not half) and F3 failed (no clear gain at k = 4). Without delay most of the cost appears when the policy sees the actions; value function only costs
0.06 [0.00, 0.12]. Value function only was not added to the second part: its arms were fixed before this result. The second part is running.

**2026-12-08, morning.** Second part of the follow-up finished (588 tuning and 490 test runs, 0 failed), results in `delay_confirm_results.md`. C1 failed for both budgets and both measures: on seeds 10-19 history
recovers 35% (1M) and 34% (3M) of the loss in training, 34% and 14% in evaluation, not half. The gain itself is above 0 on the new seeds except in evaluation at 3M. No further conditions will be tried, as fixed in advance.

**2026-12-08, midday.** Designed a new method: a learned one-step model estimates the current observation for the policy, and the value function uses the true observation once it has arrived
(`src/predictor.py`, options `--pi-input pred --vf-input now`). Tests pass, and two stored Hopper runs are still repeated exactly over 40,000 steps. Development on seeds 100-102 (168 runs, 0 failed):
0.89 at k = 4, against 0.61 without history, 0.77 for the best version with actions as inputs and 1.02 without delay. This goes beyond the "no third round" rule, so it is reported as a new study of a different method,
and the earlier failures stay. Design and predictions D1-D4 in `predict_design.md`, then started the test on the unused seeds 20-29 (1050 runs). The analysis script was written before any test result was seen.
*Mistake:* two launch attempts of the development grid did nothing, because the check for running queues matched its own command line. No runs were affected.

**2026-12-08, afternoon.** Checked the experiments against the brief. Two limits of the method could be tested, so two
experiments were added (`robustness_design.md`, written before any score of the running test was seen): sensor noise on seeds 30-39 (560 runs) and policies trained at k = 4 run at other delays. They start by themselves after the
test. The changed-delay script was tried on three development policies (Hopper, seed 100); the design was already written. At a true delay of 4 it repeats their stored evaluation returns. Analysis scripts written before the results.

**2026-12-08, evening.** Test on seeds 20-29 finished (1050 runs, 0 failed), results in `predict_results.md`. D1 to D4 all held in training and evaluation: at k = 4 the new method scores 0.89, against 0.59 without history and 0.73 with
actions as inputs. The planned share of the loss recovered is 98% [79%, 120%], but the no-delay runs of these seeds are low (0.89; 1.00 and 0.96 for the earlier seeds), so `check_predict.py` was added after seeing the results:
with all 30 no-delay seeds it is 82% [67%, 98%]. To rule out a change of the code, three complete Walker2d runs (seeds 0-2) were repeated: every episode is identical. The extra gain of the hindsight critic over the predictor alone is not clear in evaluation,
and actions as inputs are better on InvertedDoublePendulum at k = 1 and 2.

**2026-12-08, night.** Sensor noise (560 runs, 0 failed) and changed delay finished, results in `robustness_results.md`. N1, N2, E1 and E2 all held by their rules. N2 is weak: the advantage over actions as inputs shrinks to 0.04 with noise and
comes from Walker2d alone (`check_noise.py`, added after seeing the results). With a known new delay the predictor keeps its score without retraining (0.84 to 1.00 at true delays 2 to 6); if the change goes unnoticed it is no better than the others.
No further experiments are planned. Next: README, hand-over file for the paper.

**2026-12-08, night.** README updated with the question, the contribution, the new commands, seeds and run times. All four tests pass on the server and the two single-run commands were tried with 6,000 steps. Hand-over file for the paper written.
Titles, authors and years of 11 references were checked on their arXiv abstract pages; the full papers were not read.

**2026-12-08, late evening. Correction and third study.** Reading the delay literature in full showed that Wang et al. (ICLR 2024) already combine a predicted state for the actor with a critic on the true state, in SAC. The statement of the contribution was too strong; README and hand-over file are
corrected and the design documents carry a dated note. Literature review with a comparison table in `literature_review.md`. Designed a stronger version: the predictor gets a learned filter against noise, and published ideas are added as baselines (`filter_design.md`). With the new options off, the first 40,000 steps
of three stored Hopper runs are repeated exactly. Development on seeds 100-102 started at 22:24 (504 runs). SAC and BPQL were only tried for 20,000 steps on InvertedPendulum.

**2026-12-09, 03:00.** Development of the third study finished (504 runs, 0 failed). By the rule, F is the filter with a full gain matrix (mean of both conditions 0.861; M 0.780). The filter's purpose, a gain under noise, is not visible: at 10% noise F scores 0.72 and M with averaged model weights 0.73.
That arm is therefore part of the test. Predictions G1-G6 and the 40 settings were written into `filter_design.md`, then the test on seeds 40-49 (2800 runs) was started, followed by SAC and BPQL (140 runs).
All 40 settings had been tried for 6,144 steps on Hopper with seed 999. `analyze_filter.py` and `analyze_bpql.py` were written while the test was running, before any of its scores were seen, and tried with earlier runs as stand-ins.

**2026-12-10, 01:40.** Final test finished (2800 runs, 0 failed), analysed with the unchanged `analyze_filter.py`; results in `filter_results.md`. G1, G2, G5 and G6 held; G3 failed (F does not beat Direct, −0.01 [−0.07, 0.05]) and G4 failed at 10% noise (F − M +0.02 [−0.03, 0.06]).
Without noise at k = 4, Mema (1.00), Direct (0.96), Mema50 (0.96) and F (0.95) all reach no-delay level (0.97); averaging the model weights explains the gain over M, the filter adds nothing there. The filter helps at 20% noise (F − Mema +0.07) and also without delay (ZF − Z +0.12 / +0.15), so ZF is the fair reference under noise.
At k = 8 F − M = +0.16, but Mema was not run there, so that gain cannot be split. SAC and BPQL started automatically after the test.

**2026-12-10, midday.** Two additions, both decided after seeing the test and labelled so:
(1) `followup_k`: Mema and Direct at delays 2 and 8 on seeds 40-49 (280 runs), predictions K1-K3 in `followup_k_design.md`; queued to start after SAC/BPQL. Smoke test with 6,144 steps passed; server code identical to local.
(2) Qualitative traces: saved policies replayed on one evaluation episode; all 150 replays give exactly the logged return. On InvertedDoublePendulum what the policy sees has error 0.036 with averaged weights against 0.115 for M; P and H see the fall too late.

## 2026-12-11, 01:00 (UK) — SAC/BPQL finished

140/140 runs, 0 failed (finished 00:49 UK). `analyze_bpql.py` run unchanged; results in `filter_results.md`, section 7. BPQL keeps 0.95 [0.92, 1.00] of SAC's score at k = 4; Mema keeps 1.03, F 0.98 of PPO's. In absolute return SAC/BPQL is far ahead of every PPO run on HalfCheetah, Hopper and Walker2d. BPQL's weak task is HalfCheetah (0.65). A BPQL run costs ~42× a PPO run in wall-clock time.
The follow-up (`followup_k`, 280 runs) started automatically after it. The local analysis venv had been damaged by temp-folder cleanup and was recreated (pandas 2.3.3); no analysis code changed.

## 2026-12-11, 04:10 (UK) — follow-up finished

280/280 runs, 0 failed (finished 04:04 UK). `analyze_followup_k.py` run unchanged. K1, K2, K3 all held. At k = 8 averaging explains the gain of F over M (Mema − M +0.20, F − Mema −0.04), and the direct network falls behind (Mema − Direct +0.18; Direct 0.02 on InvertedDoublePendulum). Unexpected: Mema at k = 2 is 0.89, below k = 4 and 8, and F beats it there by +0.09 [0.03, 0.16]; no tested explanation, reported as is. Details: `filter_results.md`, section 8.

## 2026-12-11, morning (UK) — materials for the paper

All experiments are finished. Two plotting scripts were added (no new numbers): `scripts/plot_delays_all.py` → `figures/delays_all.pdf` (all methods at all delays) and `scripts/plot_noise_all.py` → `figures/noise_all.pdf` (all methods under noise, with Z and ZF), because the figures of `analyze_filter.py` lack Mema, Direct and ZF.
README updated (third study, commands, seeds 40–49, run times, limits).

## 2026-12-12, evening (UK) — added ablation: filter without averaging

Added after all results were seen. Design and predictions L1–L2 written first (`docs/ablation_filter_design.md`), with `configs/ablation_filter.yaml` and `scripts/analyze_ablation_filter.py` (dry run with F runs as stand-ins, then deleted). Code on the server has the same md5 as locally; smoke test (Hopper, 20% noise, 6,144 steps) finished. 140 runs started at 19:5x server time (CST) with 22 jobs.

## 2026-12-12, late evening (UK) — added ablation finished

140/140 runs, 0 failed (finished 21:46 CST). `analyze_ablation_filter.py` run unchanged. L1 held: without noise the filter without averaging scores like M (0.86; Fnoema − Mema −0.14 [−0.20, −0.07]; InvertedDoublePendulum 0.36), so the gain comes from averaging specifically. L2 failed: under 20% noise the filter alone is not clearly above M (+0.03 [−0.01, 0.08]); only F (both parts) is. Results in `filter_results.md`, section 9; README and `PAPER_HANDOVER.md` updated.

## 2026-12-12, night (UK) — preparation for writing and submission packaging

No new runs; no raw data changed.
- New figure `figures/ablation_ema_filter.pdf` (`scripts/plot_ablation_ema_filter.py`): the 2 × 2 of averaging × filter at 0% and 20% noise. `figures/traces_idp.pdf`: legend of panel (b) moved and enlarged (plot only; its CSVs are byte-identical after the rerun).
- `scripts/make_paper_tables.py` writes every number for the paper to `results/processed/paper_tables.md`.
- `scripts/package_submission.py` builds the repository folder, the raw-log archive and the supplementary zip in three tiers, and refuses private files and model weights.
- README: opening section rewritten without internal prediction labels; new commands, layout and packaging section.
- Implementation details checked against the code for the paper's algorithm box (statistics, EMA counter, filter training, critic at the end of a batch, Direct).
- All cited references verified against official proceedings, arXiv, Crossref, and journal records.
