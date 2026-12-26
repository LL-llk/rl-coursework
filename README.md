# PPO under observation delay: reproduction, action inputs, state prediction and filtering

Coursework for BIOE70077 Reinforcement Learning for Bioengineers, Imperial College London, 2026–27.
Author: Linkai Liu, CID: 06082238. Repository: https://github.com/LL-llk/rl-coursework. Release matching the submission: [v1.0](https://github.com/LL-llk/rl-coursework/releases/tag/v1.0).

## Coursework task

**Question.** Observations reach a PPO agent k steps late. How should the agent use the actions it has taken since the last observation, and what makes a learned state predictor work?

The work has three parts. Where settings were tuned, this was done on separate development seeds (100–102); each part was then evaluated on seeds not used before, against expectations written down before that evaluation:
1. **Actions as extra inputs.** Feeding the last k actions to the networks recovers 18% [7, 28] of the loss at k = 4, well short of the expected half. Controls with random inputs and with each network alone show where this cost comes from.
2. **A learned one-step state predictor with a hindsight critic** (the critic sees the true observation once it has arrived). It recovers most of the loss without noise, but has little advantage over action inputs under sensor noise.
3. **Weight averaging and a learned filter.** An exponential moving average (EMA) of the predictor's weights, a learned Kalman-type filter, direct prediction (Wang et al. 2024) and actions plus hindsight critic, all in the same PPO, plus BPQL (Kim et al. 2023) in its native SAC form; delays 1–8, sensor noise of 10% and 20%, and a 2 x 2 ablation of averaging and filtering.

**Contributions.**
1. A controlled study of PPO with observation delays of 1, 2, 4 and 8 steps (7 MuJoCo tasks, 10 seeds per setting), in which action inputs recover only about a fifth to a third of the loss.
2. Experiments that locate the cost of these inputs, including a control with random inputs and tests of each network alone.
3. A PPO variant in which a one-step model estimates the current observation for the policy and the value function uses the true observation after it has arrived, with a 2 x 2 ablation, sensor noise and a changed delay.
4. The finding that averaging the predictor's weights, an established technique (Polyak averaging, target networks), is what makes the predictor work under delay, and that a learned filter does not replace it; the filter helps under strong sensor noise in combination with averaging.

The individual components (predicted state, a critic with later information, filtering under delay, weight averaging) appear in prior work; this repository contributes their controlled comparison and combination in PPO. See `docs/literature_review.md`.

**Result (final evaluation, seeds 40–49, no noise; 1 = PPO without delay, which scores 0.97 on these seeds).**

| k | No history | Actions as inputs | Direct prediction | One-step predictor | + averaged weights | + filter |
|---|---|---|---|---|---|---|
| 4 | 0.60 | 0.73 | 0.96 | 0.84 | **1.00** | 0.95 |
| 8 | 0.40 | 0.60 | 0.77 | 0.75 | **0.95** | 0.91 |

Without averaged weights the filtered predictor scores 0.86 at k = 4, the same as the plain predictor. With 20% sensor noise the filter with averaging is best among delayed methods (0.68 against 0.61 with averaging only), and the filter also helps without delay. BPQL keeps 0.95 of SAC's no-delay score (ours: 0.98–1.03 of PPO's), but SAC is much stronger in absolute return.
All results, including those that did not meet expectations, are in `docs/*_results.md`, mainly [docs/filter_results.md](docs/filter_results.md); every number used in the paper is collected in `results/processed/paper_tables.md`.

## Source paper and code

- Paper: J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
- Code we built from: OpenAI baselines (`d9f194f` for PPO, `da99706` for TRPO) and CleanRL (`fe8d8a0`), both MIT.
  What was taken from where, with licences: [ATTRIBUTION.md](ATTRIBUTION.md).

| Inherited or ported | Written for this project |
|---|---|
| PPO, TRPO, A2C and CEM algorithms and their settings: `src/openai_style.py`, `src/openai_a2c_cem.py` (PyTorch ports) | Experiment grids in `configs/`, launcher and queues in `scripts/` |
| CleanRL-based first attempt: `src/ppo_objectives.py`, `src/vpg_adaptive.py`, `src/ppo_continuous_action.py` | Run logging `src/run_io.py`; all analysis scripts, tables and figures |
| SAC for BPQL: `src/sac_delay.py` (own implementation of Kim et al.'s inputs and settings) | Delay, action history and sensor noise `src/delay.py`; state predictor, weight averaging, learned filter and direct predictor `src/predictor.py`; the options `--delay`, `--act-history`, `--pi-input`, `--vf-input`, `--obs-noise` and related ones in `src/openai_style.py`; tests in `tests/` |

## What is reproduced

Table 1 (11 surrogate objectives) and Figure 3 (PPO against TRPO, vanilla PG, A2C, A2C + Trust Region and CEM) on the paper's seven MuJoCo tasks at its full
budget of 1M steps, with 6 seeds instead of 3. Results, differences from the paper and their explanation:
[docs/reproduction_report_en.md](docs/reproduction_report_en.md) ([Chinese version](docs/reproduction_report.md)). Settings side by side: [docs/hyperparameters.md](docs/hyperparameters.md).
Diary, including mistakes: [docs/lab_notebook.md](docs/lab_notebook.md).

## Installation

Linux, Python 3.10. Everything reported runs on the CPU; no GPU is needed.

```bash
conda create -n ppo python=3.10 -y
conda activate ppo
pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.lock.txt` has the exact versions (gymnasium 0.29.1, mujoco 2.3.3, torch 2.4.1). The simulator comes with the `mujoco`
package and there is no dataset to download. `requirements-sb3.lock.txt` is only needed for the A2C and TRPO of the first attempt, and
`requirements-atari.lock.txt` for Atari code that is not used in any reported result.

Tested on 2026-12-07 in a new environment (Linux, packages from mirrors because the server could not reach the official sites; same versions, PyTorch wheel
verified against the official checksum). The quick check and the analysis commands below ran, and four reported Table 1 runs repeated from scratch (Hopper and Reacher,
"no clipping" and clipping 0.2, seed 0) gave exactly the same episode returns. That was on the same machine; other CPUs may differ. Log: `results/logs/readme_test.log`.

## Quick check

About half a minute; writes `results/raw/debug/`:

```bash
python src/openai_style.py --env-id Hopper-v4 --seed 0 --total-timesteps 40000 --run-dir results/raw/debug
```

## Running the experiments

Run from this folder. `--jobs` is the number of parallel runs (one thread each). Finished runs are skipped, so a command can be repeated
after an interruption, and to rerun from scratch pass another `--out`. All hyperparameters are in the config files, and each run folder
keeps its full command, seed, software versions, hardware and run time (`meta.json`, `config.yaml`) next to its log (`train.csv`).

```bash
python scripts/random_policy_raw.py results/raw/random_policy_raw.csv
python scripts/launch_grid.py configs/openai_table1.yaml --out results/raw/openai_table1 --jobs 23 --seeds 0 1 2 3 4 5
python scripts/launch_grid.py configs/openai_fig3.yaml --out results/raw/openai_fig3 --jobs 23 --seeds 0 1 2 3 4 5
python scripts/launch_grid.py configs/openai_tune_a2c.yaml --out results/raw/openai_tune --jobs 23
python scripts/launch_grid.py configs/openai_tune_a2ctr.yaml --out results/raw/openai_tune --jobs 23
python scripts/launch_grid.py configs/openai_tune_cem.yaml --out results/raw/openai_tune --jobs 23
python scripts/select_baseline.py
python scripts/launch_grid.py configs/openai_a2c_cem.yaml --out results/raw/openai_fig3 --jobs 23 --seeds 0 1 2 3 4 5
python scripts/launch_grid.py configs/openai_sensitivity.yaml --out results/raw/openai_sensitivity --jobs 23
python scripts/launch_grid.py configs/openai_diagnosis.yaml --out results/raw/openai_diagnosis --jobs 23
python scripts/launch_grid.py configs/openai_noobsnorm.yaml --out results/raw/openai_noobsnorm --jobs 23
python scripts/launch_grid.py configs/delay_main.yaml --out results/raw/delay_main --jobs 23
python scripts/launch_grid.py configs/delay_ablation.yaml --out results/raw/delay_ablation --jobs 23
python scripts/launch_grid.py configs/delay_followup.yaml --out results/raw/delay_followup --jobs 22
python scripts/launch_grid.py configs/delay_tune.yaml --out results/raw/delay_tune --jobs 22
python scripts/select_delay.py
python scripts/launch_grid.py configs/delay_confirm.yaml --out results/raw/delay_confirm --jobs 22
python scripts/launch_grid.py configs/predict_dev.yaml --out results/raw/predict_dev --jobs 22
python scripts/launch_grid.py configs/predict_test.yaml --out results/raw/predict_test --jobs 22
python scripts/eval_changed_delay.py 22
python scripts/launch_grid.py configs/noise_test.yaml --out results/raw/noise_test --jobs 22
python scripts/launch_grid.py configs/filter_dev.yaml --out results/raw/filter_dev --jobs 22
python scripts/select_filter.py
python scripts/launch_grid.py configs/filter_test.yaml --out results/raw/filter_test --jobs 22
python scripts/launch_grid.py configs/sac_bpql.yaml --out results/raw/sac_bpql --jobs 22
python scripts/launch_grid.py configs/followup_k.yaml --out results/raw/followup_k --jobs 22
python scripts/launch_grid.py configs/ablation_filter.yaml --out results/raw/ablation_filter --jobs 22
python scripts/trace_rollouts.py 3
```

One run of the baseline and one of the new method (about 5 and 14 minutes when 22 runs share the CPU):

```bash
python src/openai_style.py --env-id Walker2d-v4 --seed 20 --delay 4 --run-dir results/raw/debug_baseline
python src/openai_style.py --env-id Walker2d-v4 --seed 20 --delay 4 --pi-input pred --vf-input now --run-dir results/raw/debug_method
```

`configs/obs_std.json` (the size of the sensor noise) is included; `scripts/make_obs_std.py` writes it again from the model files of `delay_main`. Model files (`model.pt`) are written by every run and are not part of the supplementary folder; the 360 reported checkpoints needed by `eval_changed_delay.py` and `trace_rollouts.py` are provided in `checkpoints_reported.tar.gz` on the [v1.0 release](https://github.com/LL-llk/rl-coursework/releases/tag/v1.0) (unpack in the repository root).
Tests: `for f in tests/test_*.py; do python $f; done`.

Seeds 0–5 are reported (0–2 is the paper's number of seeds); seeds 100 and 101 were used only to tune A2C, A2C + Trust Region and CEM. The delay study and the first part of its follow-up use seeds 0–9. The second part was tuned on seeds 100–102 and tested on seeds 10–19. The new method was developed on seeds 100–102 and tested on seeds 20–29; sensor noise uses seeds 30–39. The third study was developed on seeds 100–102 and tested on seeds 40–49, as were SAC/BPQL and the follow-up at k = 2 and 8.

Hardware and run time: one server CPU (Intel Xeon Platinum 8470Q), one thread per run; 22 or 23 runs in parallel for all but the first attempt. No GPU was used.

| Experiment | Runs | Mean minutes per run | Total run-hours |
|---|---|---|---|
| Table 1 | 462 | 5.1 | 39.5 |
| Figure 3 | 294 | 1.8 | 8.7 |
| Figure 3, A2C runs replaced after tuning | 42 | 1.3 | 0.9 |
| Tuning of A2C, A2C + Trust Region and CEM | 1484 | 1.4 | 35.6 |
| Sensitivity of "no clipping" | 336 | 4.7 | 26.6 |
| Diagnosis of "no clipping" (two grids) | 120 | 4.7 | 9.4 |
| Delay study, main and ablation | 980 | 4.8 | 78.2 |
| Delay follow-up, cost of history | 490 | 5.0 | 40.8 |
| Delay follow-up, tuning of other conditions | 588 | 8.3 | 81.7 |
| Delay follow-up, test on new seeds | 490 | 8.9 | 72.5 |
| New method, development | 168 | 11.8 | 33.0 |
| New method, test | 1050 | 7.8 | 136.0 |
| New method, sensor noise | 560 | 7.1 | 66.5 |
| Third study, development | 504 | 11.6 | 97.6 |
| Third study, test | 2800 | 10.4 | 487.2 |
| SAC without delay and BPQL | 140 | 200.1 | 467.0 |
| Third study, follow-up at k = 2 and 8 | 280 | 14.5 | 67.8 |
| Third study, added ablation (filter without averaging) | 140 | 17.0 | 39.7 |
| First attempt (CleanRL wrappers) | 315 | 13.8 | 72.3 |

## Regenerating every table and figure

From the raw logs in `results/raw/`, a few minutes on a laptop. The raw logs (about 4 GB, 56,000 files) are not in git: download `results_raw.tar.gz` from the [v1.0 release](https://github.com/LL-llk/rl-coursework/releases/tag/v1.0) and unpack it in the repository root (`tar xzf results_raw.tar.gz` creates `results/raw/`). The processed results in `results/processed/` and all figures are in the repository, so the tables and figures can be checked without the raw logs.

```bash
python scripts/analyze_mujoco.py openai 012345
python scripts/analyze_mujoco.py openai 012
python scripts/analyze_mujoco.py openai 345
python scripts/analyze_mujoco.py cleanrl 012
python scripts/check_conclusions.py
python scripts/analyze_sensitivity.py
python scripts/analyze_diagnosis.py
python scripts/analyze_delay.py
python scripts/analyze_followup.py
python scripts/analyze_confirm.py
python scripts/dev_table.py delay_tune predict_dev
python scripts/analyze_predict.py
python scripts/check_predict.py
python scripts/analyze_robustness.py
python scripts/check_noise.py
python scripts/analyze_filter.py
python scripts/analyze_bpql.py
python scripts/analyze_followup_k.py
python scripts/analyze_ablation_filter.py
python scripts/analyze_traces.py
python scripts/plot_overview_fig1.py
python scripts/plot_delays_all.py
python scripts/plot_curves_main.py
python scripts/plot_noise_all.py
python scripts/plot_ablation_ema_filter.py
python scripts/make_paper_tables.py
```

| Output | Content |
|---|---|
| `results/processed/openai_012345/table1.csv`, `figures/table1_vs_paper.pdf` | Table 1 |
| `results/processed/openai_012345/fig3_final.csv`, `figures/fig3_openai_012345.pdf` | Figure 3 |
| `results/processed/sensitivity/summary.csv`, `figures/sensitivity_none.pdf` | Sensitivity of the "no clipping" row |
| `results/processed/diagnosis/*.csv` | Observation normalisation and advantage standardisation |
| `results/processed/delay/*.csv`, `figures/delay_main.pdf`, `figures/delay_ablation.pdf` | Observation delay study (`docs/delay_study_results.md`) |
| `results/processed/delay_followup/*.csv`, `figures/delay_followup.pdf` | Where the cost of action history comes from (`docs/delay_followup_results.md`) |
| `results/processed/delay_confirm/*.csv`, `figures/delay_confirm.pdf` | Other training conditions, tested on new seeds (`docs/delay_confirm_results.md`) |
| `results/processed/predict/*.csv`, `figures/predict_delays.pdf`, `figures/predict_ablation.pdf`, `figures/predict_curves.pdf` | Test of the new method (`docs/predict_results.md`); `check_*.csv` were added after the results were seen |
| `results/processed/robustness/*.csv`, `figures/noise.pdf`, `figures/changed_delay.pdf` | Sensor noise and changed delay (`docs/robustness_results.md`) |
| `results/processed/filter/*.csv`, `figures/filter_{methods,noise,delays}.pdf` | Third study, test at seeds 40–49 (`docs/filter_results.md`, sections 1–5) |
| `results/processed/bpql/*.csv` | SAC and BPQL (section 7) |
| `figures/overview_fig1.pdf` | Figure 1: delayed PPO architecture schematic and headline summary across three regimes (`results/processed/`) |
| `results/processed/followup_k/*.csv`, `figures/delays_all.pdf` | Follow-up at k = 2 and 8; the figure shows all methods at all delays (section 8) |
| `figures/curves_main.pdf` | Learning curves of Z, P, H, M, Mema and F at k = 4 without noise on four tasks (seeds 40–49; mean and 95% bootstrap band over seeds) |
| `results/processed/ablation_filter/*.csv` | Added ablation, the filter without averaged weights (section 9) |
| `figures/ablation_ema_filter.pdf` | 2 x 2 ablation of averaged weights and the learned filter at k = 4, without noise and with 20% noise (section 9) |
| `results/processed/paper_tables.md` | All numbers used in the paper, generated from `results/processed/` |
| `figures/noise_all.pdf` | All methods under sensor noise at k = 4, with the no-delay references |
| `results/processed/traces/*.csv`, `figures/traces_idp.pdf` | Qualitative evidence from replayed episodes (section 6) |
| `results/processed/{openai_012,openai_345,cleanrl_012}/` | Seeds 0–2, seeds 3–5, first attempt |

## Repository layout and packaging

| Path | Content |
|---|---|
| `src/` | Training code (PPO port, delay wrapper, predictor and filter, SAC/BPQL) |
| `configs/` | One YAML file per experiment grid: tasks, seeds, settings of every variant |
| `scripts/` | Launchers, analysis and plotting scripts, packaging |
| `tests/` | Unit tests of the delay wrapper and the predictor |
| `docs/` | Design of each study (written before its evaluation), results, literature notes, lab notebook |
| `results/processed/` | Tables written by the analysis scripts (in git) |
| `results/raw/` | Per-run logs: `config.yaml`, `meta.json`, `train.csv`, `eval.csv`, `stdout.log` (release archive, not in git) |
| `figures/` | All figures, PDF and PNG |

`python scripts/package_submission.py sizes | repo | raw [--tier 1|2] | supp --tier 1|2|3` builds the packages into `../submission_build/` without changing this folder. Model weights (`*.pt`) are never packed.

| Tier | Content | Files | Uncompressed | Compressed |
|---|---|---|---|---|
| 1 | Everything, all raw logs | 56,732 | 4.1 GB | zip 1.66 GB; raw logs alone (`results_raw.tar.gz`) 1.65 GB |
| 2 | Raw logs of the reported experiments only (no first CleanRL attempt, no tuning/development grids, no superseded runs) | 41,122 | 2.9 GB | zip 1.17 GB; raw logs alone 1.17 GB |
| 3 | No raw logs: code, configs, scripts, tests, docs, processed results, figures | 258 | 8 MB | zip 5 MB |

With tier 2 every analysis script runs except `analyze_mujoco.py cleanrl 012` (first attempt), `check_conclusions.py` and `select_baseline.py` (A2C/CEM tuning), `dev_table.py`, `select_delay.py`, `select_filter.py` and `analyze_confirm.py` (they read the tuning and development grids); these need tier 1. Checked on 2026-12-12: starting from the tier-2 archive and the repository folder, the other analysis scripts regenerated all 71 processed tables, byte-identical to the ones in `results/processed/`. `make_paper_tables.py` only reads `results/processed/`, so it runs on the repository alone.

## Known limitations

- Gymnasium `-v4` tasks with MuJoCo 2.3.3 instead of gym `-v1`; absolute returns are not directly comparable with the paper.
- The paper does not give settings for its comparison algorithms. A2C, A2C + Trust Region and CEM were tuned on our own grids and differ from
  the paper on some tasks. PPO was not tuned.
- The prediction methods need a known, constant delay and take 1.9–3.7 times the wall-clock time of PPO at k = 4 (one CPU thread per run). With sensor noise no delayed method solves InvertedDoublePendulum.
- BPQL was run only at k = 4 without noise and was not tuned by us. SAC-based BPQL is much stronger than any PPO variant in absolute return.
- Mema at k = 2 scores below its own k = 4 and k = 8 scores; this is not explained.
- The delays are constant and the tasks simulated. Random delays and real robots were not tested.
- Figure 4 (Roboschool) and the Atari experiments are not reproduced.
- Values of the paper's Figure 3 were read off the plot by eye.

## Use of generative AI and collaboration

The research question, hypotheses, experimental design, analysis, and conclusions are my own. I used Claude Code 2.1.311 with Claude Opus 5.5 (Anthropic, https://claude.com/claude-code) for coding assistance, experiment execution, figure plotting, bibliography checks, and manuscript review. I used Google Antigravity 2.40.0 (Google, https://antigravity.google) for manuscript drafting, Figure 1 plotting, LaTeX typesetting, and editing. Every run is logged with its configuration and seed in the raw results. No other students collaborated on this project. I confirm that the submitted work is my own and that every reported result comes from my own logged runs.

## Licence

Third-party licences are in `third_party/`; see [ATTRIBUTION.md](ATTRIBUTION.md).
