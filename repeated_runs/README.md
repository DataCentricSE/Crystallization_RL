# Repeated runs and hyperparameter tuning

Training of the DQN, DDPG and GA with 20 random seeds (0-19) each, and the Optuna searches that gave the DQN and DDPG settings.
The environments, the reward, the CSD targets and the training loops are those of the `dqn/`, `ddpg/` and `ga/` folders. The process simulation is replaced by a faster version of the same model.

## Contents

| Path | Content |
|---|---|
| `fast_model.py` | Fast process model: the finite-volume model of `common/modell_fcns.py` compiled with Numba |
| `repeat_runs.py` | Training with several random seeds; checks against the original model |
| `tune.py` | Optuna search (50 trials x 3 tuning seeds x 5000 episodes) |
| `ddpg_agent.py` | DDPG agent with configurable network sizes |
| `summarize.py` | Summary tables and figures |
| `settings/dqn.json`, `settings/ddpg.json` | Tuned settings; `ddpg_start.json`: starting points of the DDPG search |
| `requirements.txt` | Exact package versions |
| `results/summary.csv` | Main table |
| `results/dqn_optuna.csv`, `ddpg_optuna.csv`, `ga_paper.csv` | One row per seed and policy, with the temperature profile |
| `results/*_curves.npz` | Reward of every training episode (GA: best fitness of every generation) |
| `results/*_trials.csv` | All trials of the Optuna searches |
| `results/*_saved_models.csv`, `results/models/` | Agents saved during training (PyTorch `state_dict` of the DQN and of the DDPG actor): the best one of every 1000 episodes and the final one |
| `results/verify_original_model.csv` | The 420 reported temperature profiles simulated with the original model |
| `results/learning_curve_*.png`, `.pdf` | Learning curves: mean of the seeds with its 95% bootstrap confidence interval |

## Usage

Run the commands from the root folder of the repository, in a separate virtual environment (Python 3.12): the scripts `dqn.main`, `ddpg.main` and `ga.main` need the older NumPy version of the `requirements.txt` in the root folder. The output goes to `runs/` unless `--out` is given.

```powershell
pip install -r repeated_runs/requirements.txt

python repeated_runs/repeat_runs.py check                       # fast model vs. original model
python repeated_runs/repeat_runs.py dqn  --seeds 20 --jobs 6    # about 2 min per seed
python repeated_runs/repeat_runs.py ddpg --seeds 20 --jobs 6    # about 5 min per seed
python repeated_runs/repeat_runs.py ga   --seeds 20 --jobs 6    # about 10 s per seed
python repeated_runs/repeat_runs.py verify --jobs 6             # all profiles in runs/ with the original model
python repeated_runs/summarize.py runs                          # summary.csv and figures

python repeated_runs/tune.py dqn  --trials 50 --jobs 6          # about 1 h
python repeated_runs/tune.py ddpg --trials 50 --jobs 6          # about 4 h
```

Set `--jobs` to the number of CPU cores minus two; a GPU is not needed. `repeat_runs.py` uses the files in `settings/`. To use the result of a new search, copy `runs/<algorithm>_optuna_best.json` to `settings/<algorithm>.json`.
The times were measured on an Intel Xeon W-2245 (8 cores, 32 GB RAM, Windows 10) with 6 parallel processes.

## Settings

| | DQN | DDPG |
|---|---|---|
| Learning rate | 1.23e-4 | actor 8.43e-4, critic 8.99e-4 |
| Discount factor | 0.107 | 0.088 |
| Target update rate | 0.0024 | 0.0039 |
| Batch size | 32 | 128 |
| Replay memory (transitions) | 1024 | 75 000 |
| Hidden layers | 160-256-224 | actor 96-256-128, critic 160-256-64 |
| Exploration | epsilon 1 to 0.028 in 3200 episodes | Gaussian noise, sigma 0.239 to 0.068 in 3000 episodes |
| Weight decay (critic) | - | 2.29e-5 |
| Warm-up (transitions) | - | 900 |
| Training episodes | 5000 | 5000 |

The total reward of the episode is stored in every transition, as in `dqn/main.py` and `ddpg/main.py`. With this storage a large discount factor favours longer episodes, therefore the search covered discount factors from 0.

GA (`CONFIG` in `common/constants.py`): 50 individuals, 10 generations, tournament selection of 3, one-point crossover (rate 0.8), random replacement of genes (rate 0.2), no elitism.

## Results

The agents are evaluated without exploration. *Best saved agent*: the one with the highest 100-episode moving average of the reward during training. All 20 seeds are included.

| Algorithm | Agent | Reward, mean ± SD | All three targets met (95% Wilson interval) |
|---|---|---|---|
| DQN | best saved | 28.0 ± 0.0 | 20/20 (84-100%) |
| DQN | final | 28.0 ± 0.0 | 20/20 (84-100%) |
| DDPG | best saved | 98.5 ± 15.8 | 19/20 (76-99%) |
| DDPG | final | 89.9 ± 23.3 | 17/20 (64-95%) |
| GA | best individual | 28.0 ± 0.0 | 20/20 (84-100%) |

- The reward of the DDPG has a different scale. The largest possible reward of the DQN and the GA is 28.
- 15 of the 20 best saved DDPG agents (11 of the final ones) meet the targets and also shorten the controlled phase of 150 min. The 19 successful best saved agents need 114 ± 22 min on average.
- The searches used the seeds 1000-1002, which are not among the 20 seeds. Many DQN trials reached the same best score; the first of them is used.
