# Added ablation: the filter without averaged weights (k = 4, no noise and 20% noise)

Written 2026-12-12, **after** all results of the final test, SAC/BPQL and the follow-up at k = 2 and 8 had been seen, and before any run below was started. This is an added check, not part of the planned test, and must be reported as such.

## Why

In the test, F always had both the learned filter and the moving average of the model weights. So the results show that the filter adds nothing **on top of** averaging without noise (F − Mema −0.04), but not whether the filter could do the job **instead of** averaging. The filter also smooths the estimate, so this is a real alternative explanation of the main finding.
With this run the four predictor variants form a 2 × 2 design (averaging no/yes × filter no/yes):

| | No averaging | Averaging |
|---|---|---|
| No filter | M | Mema |
| Filter | **Fnoema (new)** | F |

Caveat: the filter row differs from the no-filter row in more than the filter (100 instead of 200 model steps, critic on the filtered estimate instead of the true observation; these are the settings selected for F in development). So the clean comparison is along the averaging axis (F − Fnoema); comparisons along the filter axis are approximate.

## Runs

`k4_n0_Fnoema` and `k4_n20_Fnoema`: exactly the options of `k4_n0_F` / `k4_n20_F` without `model_ema`. 7 tasks × seeds 40–49 (the seeds of the test), 1M steps, nothing tuned. 140 runs. Config `configs/ablation_filter.yaml`; analysis `scripts/analyze_ablation_filter.py`, written before the runs.

## Predictions (training score, 95% bootstrap over seeds within tasks)

| | Prediction | Held if | Reason |
|---|---|---|---|
| L1 | Without noise the filter does not replace averaging | Fnoema − Mema at 0% noise: interval entirely below 0 | Without noise the learned gain should be near 1, so Fnoema should behave like M |
| L2 | Under 20% noise the filter helps without averaging | Fnoema − M at 20% noise: interval entirely above 0 | The filter combines several noisy observations |

No prediction for F − Fnoema (what averaging adds to the filter) and for Fnoema − M without noise. They are reported in the same way.

## What the result can show

- **L1 holds:** averaging is needed specifically; another smoothing mechanism (the filter) does not give the gain. This supports the main claim that the gain over M comes from averaging the weights.
- **L1 fails (Fnoema close to Mema):** any way of stabilising the prediction gives the gain; the claim must be weakened to "stabilising the predicted state", not "averaging".
- **L2 holds:** the two parts do different jobs: averaging handles the delay, the filter handles noise.

## Rules

Methods, seeds and the analysis are fixed now. Both settings are reported whatever the result.

## Result (2026-12-12)

140/140 runs, 0 failed. `analyze_ablation_filter.py` run unchanged. Details: [filter_results.md](filter_results.md), section 9.

- **L1 held:** Fnoema − Mema at 0% noise −0.14 [−0.20, −0.07]. Without averaging the filter scores like M (0.86 against 0.84; InvertedDoublePendulum 0.36). Averaging, not smoothing in general, gives the gain.
- **L2 failed:** Fnoema − M at 20% noise +0.03 [−0.01, 0.08]. Under noise only the combination (F) is clearly above M (+0.05 [0.01, 0.09]).
- Not predicted: F − Fnoema +0.09 [0.03, 0.16] at 0% noise, +0.02 [−0.02, 0.06] at 20% noise.
