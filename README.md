# Monte-Carlo Prediction (Algorithms 4.1, 4.2, 4.3)

This project implements MC prediction algorithms and reproduces Figure 4.4, 4.6, and 4.7 style plots for a simple forest tree MDP.

## MDP definition (forest tree)

- Non-terminal states: `x in {1, 2, 3}`
- Terminal states: `T_left = 0`, `T_right = 4`
- Episode starts at `x = 1`
- Policy `pi`: move left/right with probability `0.5/0.5`
- Transition: left -> `x-1`, right -> `x+1`
- Rewards:
  - entering `T_left`: `0`
  - entering `T_right`: `2`
  - all other steps: `0`
- Discount: `gamma = 1.0`

Reward scale uses right-terminal reward = 2.0 so that `v_pi(x=1)` is around ~1.0 to ~1.2, matching the target visual behavior.

## Implemented algorithms

- **Algo 4.1** (`mc_prediction_batch_mean`): MC prediction by averaging all collected returns.
- **Algo 4.2** (`mc_prediction_incremental_mean`): Incremental sample mean update
  - `mu_J = mu_{J-1} + (1/J) * (g_J - mu_{J-1})`
- **Algo 4.3** (`mc_prediction_constant_alpha`): Constant step-size / forgetting factor update
  - `mu_J = mu_{J-1} + alpha * (g_J - mu_{J-1})`

Both first-visit and every-visit modes are supported.

For every-visit mode in Algo 4.2/4.3, if a state appears multiple times in one episode, each visit return updates the estimate immediately (multiple updates within the same episode).

## Project structure

- `src/mdp_forest.py`: MDP and rollout
- `src/mc_prediction.py`: Algorithms 4.1, 4.2, 4.3
- `src/plotting.py`: Plotting Figure 4.4, 4.6, 4.7
- `run_mc_figures.py`: CLI entry point
- `requirements.txt`

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

Default run (`episodes=200`, `runs=50`):

```bash
python run_mc_figures.py --episodes 200 --runs 50
```

Optional arguments:

- `--seed 0`
- `--outdir artifacts`
- `--alphas 0.05 0.1 0.2`
- `--alpha 0.1`
- `--mode first` or `--mode every`

Constraint: `--runs` must be in `[10, 100]`.

## Output artifacts

- `artifacts/fig_4_4.png`
- `artifacts/fig_4_6.png`
- `artifacts/fig_4_7.png`

## Notes

- Figure 4.4: mean (red) + std band (cyan)
- Figure 4.6: batch mean (Algo 4.1) vs incremental mean (Algo 4.2), expected to nearly overlap
- Figure 4.7: effect of different alpha values on convergence speed/noise

TODO if needed: switch plotting metric to RMSE or other metrics if your slide variant uses different y-axis definitions.
