# Settings: paper, OpenAI's 2017 code and ours

Main PPO setup: `configs/openai_table1.yaml` with `src/openai_style.py`. "Not stated" means the paper does not mention it.
OpenAI baselines versions: July = `da99706` (2017-07-20, release on the paper's date), August = `d9f194f` (2017-08-28).

| Setting | Paper | July code | August code | Ours (main) | CleanRL version (first attempt) |
|---|---|---|---|---|---|
| Horizon T | 2048 | 2048 | 2048 | 2048 | 2048 |
| Adam stepsize | 3e-4 | 3e-4 | 3e-4 | 3e-4 | 3e-4 |
| Stepsize annealing | none listed (Table 3) | none | linear | none | none |
| Clipping range annealing | none listed | none | linear | none | none |
| Epochs / minibatch size | 10 / 64 | 10 / 64 | 10 / 64 | 10 / 64 | 10 / 64 |
| γ / GAE λ | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 | 0.99 / 0.95 |
| Network | 2 × 64 tanh, separate policy and value | same | same | same | same |
| Policy standard deviation | learned, not state dependent | same, initial 1 | same | same | same |
| Entropy bonus | none | 0 | 0 | none | 0 |
| Adam epsilon | not stated | 1e-8 | 1e-5 | 1e-5 | 1e-5 |
| Value loss | squared error | half squared error, clipped update | squared error | squared error | half squared error |
| Advantage standardisation | not stated | whole batch | whole batch | whole batch | per minibatch |
| Observation normalisation | not stated | per batch update, clipped at 5 | same | same | per step update, clipped at 10 |
| Reward normalisation | not stated | none | none | none | running scale, clipped at 10 |
| Gradient clipping | not stated | none | none | none | 0.5 |
| Initialisation | not stated | column-normalised | same | same | orthogonal |
| Actions sent to the simulator | not stated | raw Gaussian sample | same | same | clipped to the action bounds |
| Environments | gym `-v1` | | | Gymnasium `-v4` | Gymnasium `-v4` |

Rows where the July code, the August code and ours differ (Adam epsilon, value loss, annealing) are tested one at a time in
`configs/openai_sensitivity.yaml`; results are in `reproduction_report_en.md`. TRPO, vanilla PG, A2C and CEM settings: `configs/openai_fig3.yaml`, `configs/openai_a2c_cem.yaml`.
