# Related work on delayed observations

Written on 2026-12-08 and verified on 2026-12-12 against official proceedings, arXiv, Crossref, and journal records. How far each source was read is stated in the last column.
"Full text" means that the text of the PDF was available and the parts on method, experiments and limits were read, not every proof.

## What is known, by theme

**1. Delay as a decision problem.** With a constant, known delay of k steps, the last received state together with the k actions taken since then is again Markov (Katsikopoulos and Engelbrecht 2003). This is the reason for our arm H. The price is that the input grows with k.
Derman et al. (2021) and Wu et al. (2024) describe the exponential growth of this space as its main weakness. Our own finding adds an empirical part: in PPO the extra inputs cost score even without delay, and random inputs cost more than real actions.

**2. Predict the present state, then act on it.** Walsh et al. (2009) do this for finite and continuous environments with deterministic or otherwise constrained dynamics. Derman et al. (2021), who study execution (action) delay, apply a learned forward model m times and act with DQN; because the model predicts one step, the agent can be used at other delays, and they test this.
Liotet (2023) learns a representation of the belief, or the expected current state, and feeds it to TRPO. Wang et al. (2024) compare several uses of the history in SAC, among them a network that predicts the current state.
Wu et al. (2025) argue that step-by-step prediction accumulates errors and predict the states directly with a transformer. Karamzade et al. (2024) use world models, also for images.

**3. Let the critic see what arrives later.** The critic is only used in training, when the delayed observations have arrived. Kim et al. (2023, BPQL) and Wang et al. (2024) use this for delays in SAC; asymmetric critics in general are older (Pinto et al. 2018).
Baisero and Amato (2022) show that a critic that sees only the state is in general biased for a policy that depends on history, and that a critic with history and state is not. Lambrechts et al. (2025) show for linear function approximation that the asymmetric critic removes an error term caused by aliasing.
Wu et al. (2024) describe BPQL as the special case of their method with auxiliary delay 0 and show on a small stochastic problem that this case can be worse than a longer auxiliary delay.

**4. Both together.** "Prediction†" of Wang et al. (2024) already combines a predicted state for the actor with a critic on the true state. At delays of 4 steps and more it reaches on average 83.6% of the performance of SAC without delay (fixed delays), against 75.9% for state augmentation and 50.8% for the critic alone.
**The combination in our method M is therefore not new.**

**5. Noise and filtering.** With noisy actions, Prediction† of Wang et al. falls from 72.8% without delay to 9.9% at a delay of 1 step, and the authors report that state augmentation holds up better: prediction is fragile when the future is uncertain. Combining a predictor with a Kalman filter is the standard answer in control and in models of human movement.
Friedrich et al. (2021) learn such a filter together with a policy gradient controller for delayed and noisy feedback. Mednikov and Gal (2026) put a learned recurrent model with a Kalman update in front of multi-agent policies that were already trained, without changing the training. Ji et al. (2022) train a state estimator at the same time as a PPO policy for legged robots.
**So a filter for delayed feedback is not new either.** We found no controlled comparison in which such a filter is trained together with PPO under observation delay and sensor noise, and compared with the methods of themes 1 to 4 on the same tasks. "We found none" is the result of a limited search, not a proof.

## Comparison table

| Work | Method | Environment | Contribution | Baselines | Metrics | Strengths | Limits | Relevance here | Read |
|---|---|---|---|---|---|---|---|---|---|
| Schulman et al. 2017, PPO | Clipped objective, on-policy | 7 MuJoCo tasks, Atari, Roboschool | Simple and stable policy update | TRPO, A2C, CEM and others | Normalised last 100 episodes, 3 seeds | Simple, widely used | No delay | Source paper, our base algorithm | Full text |
| Katsikopoulos and Engelbrecht 2003 | Augmented state | Theory | MDPs with delays can be written as MDPs | – | – | Exact | State grows with k | Reason for arm H | Citation data only |
| Walsh et al. 2009 | Model-based simulation | Finite and continuous environments | Plan from the most likely present state | Augmentation and others | Return | Avoids the large state | Needs deterministic or otherwise constrained dynamics | Origin of the idea behind M | Abstract (journal), full ECML 2007 version |
| Derman et al., ICLR 2021 | Execution (action) delay; one-step model applied m times, DQN | Maze, CartPole, Acrobot, Atari, with noisy versions | Delayed-Q; theory on non-stationary Markov policies | Oblivious and augmented Q-learning, recurrent network | Return | Works at other delays without retraining; model-error study | Discrete actions; more sensitive to randomness at long delays | Closest to our predictor; our changed-delay test repeats its idea in PPO | Full text |
| Bouteiller et al., ICLR 2021 (DCAC) | Resample past actions in hindsight, SAC | MuJoCo with random delays | Multi-step value estimates under random delay | SAC, RTAC | Return, 6 seeds | Handles random delays | Actor still sees the augmented state | Random delays are outside our scope | Abstract and parts |
| Liotet 2023, thesis (D-TRPO; L2-TRPO as baseline) | Belief or expected state as input of TRPO | Pendulum (delays 3–20), 4 MuJoCo tasks (delay 5, 5M steps) | Belief-based on-policy method; proof that a belief-based policy can be worse than an augmented one | TRPO and SAC, each with augmented state and without memory; SARSA variants | Return | On-policy like ours; used at smaller delays | Changing representation disturbs the policy, so its training is stopped early | Closest on-policy work; reason to test the moving average of the model | Chapter 4 |
| Kim et al., NeurIPS 2023 (BPQL) | Actor on augmented state, critic on true state, SAC | MuJoCo, delays 3, 6, 9, 1M steps, 5 seeds | Critic does not grow with the delay | SAC, delayed SAC, DCAC | Return, relative to no delay | Simple, sample efficient | Information is lost in stochastic tasks (Wu et al. 2024) | Baseline that we run natively; its inputs are our arm Aug | Full text |
| Wang et al., ICLR 2024 | Critic on true state; augmentation, prediction, encoding; SAC | 4 MuJoCo tasks, delays 0–12, 2M steps, 8 runs | Systematic comparison of these choices | SAC, DDPG, TD3, others | Percent of SAC without delay | Broad; includes random transitions and large observations | No PPO; prediction fails with noisy actions | Already combines our two parts; baseline Direct and Aug | Full text |
| Wu et al., ICML 2024 (AD-RL) | Value function of a shorter delay helps the longer one, SAC and DQN | MuJoCo and stochastic MDPs | Trade-off between learning speed and approximation error | BPQL, DCAC, augmented SAC and others | Return | Handles randomness better | Best auxiliary delay depends on the task | Explains when a critic on the true state may hurt | Abstract, introduction |
| Karamzade et al., RLJ 2024 | World model in latent space | Continuous control, also from images | Delay in partially observable tasks | Naive model-based approach | Return | Works with images | Higher computation and complexity (our judgement) | Alternative for partial observability | In part |
| Wu et al., ICML 2025 (DFBT) | Transformer that predicts all states directly | D4RL data, MuJoCo | Less accumulation of errors, with bound | Recursive prediction, SAC-based methods | Error, return | Better at long delays | Larger model, trained first on offline data (check before citing) | Argument against our recursive model | In part |
| Pinto et al., RSS 2018 | Critic sees the state, actor sees images | Robot manipulation | Asymmetric actor-critic | Symmetric versions | Success rate | Easy to apply in simulation | No analysis of bias | Origin of the hindsight critic's idea | Full text available, read in part |
| Baisero and Amato, AAMAS 2022 | Critic with history and state | Partially observable grid tasks | Proof of bias of state-only critics, and a remedy | Symmetric and state-only critics | Return | Clear theory | Small discrete tasks | Known risk of our critic | Sections 4 and 5 |
| Lambrechts et al., ICML 2025 | Finite-time analysis | Theory | Asymmetric critic removes an aliasing term | – | Error bound | Explains the benefit | Linear function approximation | Why a hindsight critic can help | Abstract, main result |
| Friedrich et al., NeurIPS 2021 | Adaptive Kalman filter and policy gradient in a shallow recurrent network with local learning rules | Linear double integrator, reaching in a force field, 2-D flight task (not LQ) | Learns filter and control with delayed (fixed), noisy feedback | LQG | Cost | Link to human motor control (qualitative comparison with human reaching) | Linear controller; not a deep-RL method | Same principle as our filter; link to bioengineering | Abstract and method (checked 2026-12-12) |
| Ji et al., RA-L 2022 | State estimator trained at the same time as PPO | Legged robot, simulation and real | Estimated states as policy input | See paper | Velocity error and others | Works on a real robot | Estimates missing quantities, not a delay | Concurrent training of estimator and PPO | Abstract only |
| Mednikov and Gal, arXiv 2026 | Recurrent model with Kalman update in front of trained policies | Multi-agent tasks, two of them MuJoCo, 8 seeds | No retraining of the policy | Delay-unaware policy; RDC (only in MPE) | Return | Method handles packet loss (not clearly tested) and changing delays | Filter needs data without delay; fixed noise settings; preprint | Closest to our filter F | Method and part of the experiments |

## Where our work stands

| | Predicts with a one-step model | Critic with later information | Filter for noise | Trained together with the policy | Base algorithm |
|---|---|---|---|---|---|
| Delayed-Q | yes | yes (the Q-function acts on undelayed states) | no | yes | DQN |
| D-TRPO / L2-TRPO | no, belief network | no | no | until stopped early | TRPO |
| BPQL | no | yes | no | – | SAC |
| Prediction† (Wang et al.) | no, all k steps at once | yes | no | yes | SAC |
| Mednikov and Gal | yes, recurrent | not changed | yes, Kalman with set noise | no, added later | MAPPO and others |
| M (ours) | yes | yes | no | yes | PPO |
| F (ours) | yes | yes, filtered estimate | yes, learned gain | yes | PPO |

**What can be claimed**
1. A controlled study of observation delay in PPO, with the reason why action inputs cost score, measured with a random-input control and with each network alone.
2. One implementation and one set of tasks on which the known ideas (action inputs, hindsight critic, one-step prediction, direct prediction) are compared, with separate tuning and test seeds and predictions written before the tests.
3. A learned filter in this predictor for sensor noise, trained together with PPO. Whether it helps is decided by the test on unused seeds (`filter_design.md`).

**What cannot be claimed:** the first use of a predicted state, of a critic with undelayed information, of their combination, of reuse at other delays, or of a Kalman filter under delay.

## References

All entries were checked against official sources on 2026-12-12 (venue, authors, pages, DOI); the corrections are applied in this file. The complete list is in the reference section of the paper.

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal Policy Optimization Algorithms. 2017. arXiv:1707.06347. ArXiv numbers below were checked on the abstract pages or in the PDFs unless marked.
- K. V. Katsikopoulos, S. E. Engelbrecht. Markov decision processes with delays and asynchronous cost collection. IEEE Transactions on Automatic Control 48(4):568–574, 2003. *(checked on Crossref 2026-12-12)*
- T. J. Walsh, A. Nouri, L. Li, M. L. Littman. Learning and planning in environments with delayed feedback. Autonomous Agents and Multi-Agent Systems 18(1):83–105, 2009. *(checked on Crossref 2026-12-12)*
- E. Derman, G. Dalal, S. Mannor. Acting in Delayed Environments with Non-Stationary Markov Policies. ICLR 2021.
- Y. Bouteiller, S. Ramstedt, G. Beltrame, C. Pal, J. Binas. Reinforcement Learning with Random Delays. ICLR 2021 (author order of the ICLR version; arXiv:2010.02966 lists Ramstedt first).
- P. Liotet. Delays in Reinforcement Learning. Doctoral dissertation, Politecnico di Milano, 2023. arXiv:2309.11096.
- J. Kim, H. Kim, J. Kang, J. Baek, S. Han. Belief Projection-Based Reinforcement Learning for Environments with Delayed Feedback. NeurIPS 2023.
- W. Wang, D. Han, X. Luo, D. Li. Addressing Signal Delay in Deep Reinforcement Learning. ICLR 2024.
- Q. Wu et al. Boosting Reinforcement Learning with Strongly Delayed Feedback Through Auxiliary Short Delays. ICML 2024. arXiv:2402.03141.
- A. Karamzade, K. Kim, M. Kalsi, R. Fox. Reinforcement Learning from Delayed Observations via World Models. Reinforcement Learning Journal 5:2123–2139, 2024 (RLC 2024). arXiv:2403.12309.
- Q. Wu et al. Directly Forecasting Belief for Reinforcement Learning with Delays. ICML 2025. arXiv:2505.00546.
- L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, P. Abbeel. Asymmetric Actor Critic for Image-Based Robot Learning. Robotics: Science and Systems (RSS) 2018. arXiv:1710.06542.
- A. Baisero, C. Amato. Unbiased Asymmetric Reinforcement Learning under Partial Observability. AAMAS 2022. arXiv:2105.11674.
- G. Lambrechts, D. Ernst, A. Mahajan. A Theoretical Justification for Asymmetric Actor-Critic Algorithms. ICML 2025. arXiv:2501.19116.
- J. Friedrich, S. Golkar, S. Farashahi, A. Genkin, A. M. Sengupta, D. B. Chklovskii. Neural optimal feedback control with local learning rules. NeurIPS 2021. arXiv:2111.06920.
- G. Ji, J. Mun, H. Kim, J. Hwangbo. Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion. IEEE Robotics and Automation Letters 7(2), 2022. arXiv:2202.05481.
- M. Mednikov, O. Gal. Decoupled Delay Compensation: Enhancing Pre-trained MARL Policies via Learned Dynamics Filtering. 2026. arXiv:2605.26286 (preprint).
