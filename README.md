# Smart Crystallization: Leveraging Reinforcement Learning for Optimal Batch Process Control

Controlling Crystal Size Distribution (CSD) in batch crystallization processes is crucial for product quality but faces challenges due to complex, non-linear dynamics and limited real-time measurements. This work investigates the application of model-free Reinforcement Learning (RL) for optimizing the temperature profiles of a simulated batch crystallizer. Two distinct RL agents, a Deep Q-Network (DQN) for discrete control actions within a fixed process duration and a Deep Deterministic Policy Gradient (DDPG) agent for continuous control actions, including process time optimization, were developed and evaluated. For benchmarking purposes, a Genetic Algorithm (GA) was also developed to find optimal static temperature profiles. Agents were trained using only end-of-batch CSD metrics ($D_{v,10}$, $D_{v,50}$, $D_{v,90}$) and readily measurable process parameters. The DQN agent successfully learned stable and effective cooling strategies, achieving the target CSDs. The DDPG agent, while demonstrating higher variability during training, identified control policies that significantly reduced process duration while meeting CSD objectives, showcasing its potential for multi-objective optimization. These findings highlight the promise of RL as a data-driven approach for autonomous and optimized control of complex batch crystallization processes, relying on industrially practical data.

## Authors and Affiliations

- Milán László ([laszmilan](https://github.com/laszmilan)), laszmilan00@gmail.com
- Wenshuai Bai
- Botond Szilágyi ([botiszilagyi](https://github.com/botiszilagyi)), szilagyi.botond@vbk.bme.hu
- Alex Kummer ([KummerAdventures](https://github.com/KummerAdventures)), kummer.alex@mk.uni-pannon.hu

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Folder Structure

- `common/`: Shared utilities, constants, plotting, and helper functions used across algorithms.
- `ddpg/`: Deep Deterministic Policy Gradient (DDPG) implementation for crystallization.
- `dqn/`: Deep Q-Network (DQN) implementation for crystallization.
- `ga/`: Genetic Algorithm (GA) implementation for crystallization.
- `repeated_runs/`: Runs with 20 random seeds, Optuna hyperparameter tuning, a fast (Numba) process model, the tuned settings, results and saved agents.

## Getting Started

1. Clone the repository.
2. Install dependencies from `requirements.txt`.
3. Explore the algorithm folders for usage examples.

## Running the Code

To run any algorithm, use:

```powershell
python -m <algorithm>.main
```

Replace `<algorithm>` with `dqn`, `ddpg`, or `ga` depending on which method you want to execute. For example, to run the DQN algorithm:

```powershell
python -m dqn.main
```

**Note:** Random seeds are not locked in these scripts, so results may vary between runs.

These scripts use the settings in `common/constants.py`. The tuned DQN and DDPG settings are in `repeated_runs/settings/`, and they are used by the scripts below.

## Repeated Runs and Hyperparameter Tuning

```powershell
pip install -r repeated_runs/requirements.txt
python repeated_runs/repeat_runs.py dqn --seeds 20 --jobs 6
python repeated_runs/repeat_runs.py ddpg --seeds 20 --jobs 6
python repeated_runs/repeat_runs.py ga --seeds 20 --jobs 6
python repeated_runs/summarize.py runs
```

These runs use fixed seeds and newer package versions than `requirements.txt` in the root folder, so install them in a separate virtual environment. The Optuna search, the settings, the results and all options are described in [repeated_runs/README.md](repeated_runs/README.md).

## Contact

For questions or collaboration, please contact the repository owner.

## Project Support

This project was supported by the János Bolyai Research Scholarship of the Hungarian Academy of Sciences (B0/00439/25/6). This research was supported by project no. 157335, funded by the National Research, Development and Innovation Fund of Hungary under the National Research Excellence Programme (STARTING_26).
