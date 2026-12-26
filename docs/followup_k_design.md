# Follow-up to the third study: averaging and direct prediction at delays 2 and 8

Written 2026-12-10, **after** the results of the final test (`filter_results.md`) were seen and before any run below was started. This is an added check, not part of the planned test, and must be reported as such.

## Why

The test showed that at k = 4 the gain of F over M comes from averaging the model weights (Mema), not from the filter. At k = 2 and k = 8 only P, H, M and F were run, so the large gain of F over M at k = 8 (+0.16) cannot be attributed. The published idea Direct was also only run at k = 4.

## Runs

| Variant | Same options as in the test | Delay |
|---|---|---|
| `k2_n0_Mema`, `k8_n0_Mema` | `k4_n0_Mema` | 2, 8 |
| `k2_n0_Direct`, `k8_n0_Direct` | `k4_n0_Direct` | 2, 8 |

7 tasks × seeds 40–49 (the seeds of the test, so the comparison with P, H, M and F at the same delay is paired), 1M steps, nothing tuned. 280 runs. Config: `configs/followup_k.yaml`; started automatically after SAC/BPQL by `scripts/queues/followup_k.sh`.

## Predictions (training score, 95% bootstrap over seeds within tasks)

| | Prediction | Held if |
|---|---|---|
| K1 | Averaging helps at k = 8 as at k = 4 | Mema − M above 0 at k = 8 |
| K2 | The filter adds little beyond averaging without noise at k = 8 | F − Mema between −0.05 and +0.05 (point estimate) at k = 8 |
| K3 | At k = 2 averaging does not hurt | the interval of Mema − M at k = 2 is not entirely below 0 |

No prediction for Direct at k = 2 and 8: one network maps 8 actions at once, which could be better or worse than rolling a model forward 8 times.

## Rules

Methods, seeds and the analysis (`scripts/analyze_followup_k.py`, written before the runs started) are fixed now. All four variants are reported whatever the result.

## Qualitative traces (added the same day, no new training)

The brief asks for qualitative evidence where relevant. `scripts/trace_rollouts.py` replays the saved policies of the test (k = 4, no noise, P, H, M, Mema, F; InvertedDoublePendulum, Hopper, Walker2d; seeds 40–49) on evaluation episode 0 and records, per step, what the policy sees and the true current observation.
All 150 replays reproduce the logged evaluation return exactly (`results/raw/traces/check.csv`). Figure and table: `scripts/analyze_traces.py`. Results in `filter_results.md`, section 6.
No prediction was written for this; it is descriptive.

## Result (2026-12-11)

280/280 runs, 0 failed. K1 held (Mema − M at k = 8: +0.20 [0.14, 0.26]), K2 held (F − Mema at k = 8: −0.04), K3 held (Mema − M at k = 2: −0.02 [−0.09, 0.05]). Unpredicted: Direct falls behind at k = 8 (Mema − Direct +0.18 [0.12, 0.24]); Mema is weak at k = 2 (0.89) and F is best there. Full results: `filter_results.md`, section 8.
