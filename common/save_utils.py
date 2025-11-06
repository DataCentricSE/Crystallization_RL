import os
import json
import pickle
import numpy as np
from scipy import stats
from datetime import datetime
import matplotlib.pyplot as plt

from common.constants import SIM_START, BASE_PATH, TEMP_MAX, TEMP_MIN, TIME_MAX, TIME_MIN


def get_algo_save_folder(algo: str, sim_start=None) -> str:
    """
    Return <BASE_PATH>/<MMDD_HHMM>_<algo> and create it if needed.
    """
    if sim_start is None:
        sim_start = SIM_START
    run_folder = sim_start.strftime("%m%d_%H%M")
    folder = os.path.join(BASE_PATH, f"{run_folder}_{algo.lower()}")
    os.makedirs(folder, exist_ok=True)
    return folder


def save_figure(
    fig,
    filename_prefix: str,
    save_folder: str,
    add_timestamp: bool = True,
    ext: str = "png",
    dpi: int = 300,
    close: bool = True,
) -> str:
    """
    Save a matplotlib figure into save_folder as <prefix>[_timestamp].ext and close it.

    Returns the full path to the saved file.
    """
    if save_folder is None:
        raise ValueError("save_folder must be provided to save_figure.")

    os.makedirs(save_folder, exist_ok=True)

    ts = f"_{datetime.now().strftime('%m%d_%H%M')}" if add_timestamp else ""
    filename = os.path.join(save_folder, f"{filename_prefix}{ts}.{ext}")

    fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    if close:
        plt.close(fig)

    return filename


def save_figure_pickle(fig, filename_prefix: str, save_folder: str = None):
    """
    Save a matplotlib figure as a pickle file for later recreation.
    Returns the full path to the saved pickle file.
    """

    pickle_name = filename_prefix + ".fig.pickle"
    if save_folder is not None:
        os.makedirs(save_folder, exist_ok=True)
        pickle_path = os.path.join(save_folder, pickle_name)
    else:
        pickle_path = pickle_name
    with open(pickle_path, "wb") as f:
        pickle.dump(fig, f)
    return pickle_path


def load_figure_pickle(pickle_path):
    """
    Load a matplotlib figure from a pickle file and display it.
    Returns the loaded figure object.
    """

    with open(pickle_path, "rb") as f:
        fig = pickle.load(f)
    fig.show()
    return fig


def write_transitions_file(transitions, save_folder: str = None, stopped_early: bool = False):
    """
    Write transitions to <save_folder>/transitions.txt.
    If save_folder is None, uses get_algo_save_folder("GA").
    RAW actions are scaled into TEMP/TIME ranges for readability.
    """
    save_folder = save_folder or get_algo_save_folder("GA")

    def _scale_action(raw_action):
        scaled_temp = (raw_action[0] + 1) * (TEMP_MAX - TEMP_MIN) / 2 + TEMP_MIN
        scaled_time = (raw_action[1] + 1) * (TIME_MAX - TIME_MIN) / 2 + TIME_MIN
        return np.array([scaled_temp, scaled_time, raw_action[2]])

    def _format_full_state(state):
        vals = []
        for val in np.array(state).flatten():
            scaled_val = (val + 1) * (TEMP_MAX - TEMP_MIN) / 2 + TEMP_MIN
            vals.append(f"{round(scaled_val, 1)}c")
        return "[" + ", ".join(vals) + "]"

    os.makedirs(save_folder, exist_ok=True)
    transitions_txt = os.path.join(save_folder, "transitions.txt")
    with open(transitions_txt, "w") as f:
        for idx, (st, act, nxt_st, rew, done) in enumerate(transitions):
            scaled_act = _scale_action(act)
            if scaled_act[2] >= 0:
                temp_str = f"{round(scaled_act[0])}c"
                time_str = f"{round(scaled_act[1] / 60)}m"
                formatted_action = f"[{temp_str}, {time_str}]"
            else:
                formatted_action = "[stop]"

            formatted_state = _format_full_state(st)
            formatted_next_state = _format_full_state(nxt_st)

            f.write(f"Transition {idx+1}:")
            f.write(f"\n  State:          {formatted_state}")
            f.write(f"\n  Action:         {formatted_action}")
            f.write(f"\n  Next State:     {formatted_next_state}")
            f.write(f"\n  Reward:         {rew:.2f}")
            f.write(f"\n  Done:           {done}")
            f.write(f"\n  Stopped Early:  {stopped_early}\n\n")


def write_simulation_summary(
    save_folder: str = None,
    best_reward: float = 0.0,
    avg_reward: float = 0.0,
    worst_reward: float = 0.0,
    avg_decisions_taken: float = 0.0,
    avg_sim_time_str: str = "",
    overall_runtime_str: str = "",
    percent_stopped_early: float = 0.0,
    third_actions=None,
):
    """
    Write <save_folder>/simulation_summary.txt.
    If save_folder is None, uses get_algo_save_folder("GA").
    """
    save_folder = save_folder or get_algo_save_folder("GA")
    os.makedirs(save_folder, exist_ok=True)

    third_actions = third_actions or []
    median_third_action = float(np.median(third_actions)) if len(third_actions) else float("nan")
    avg_third_action = float(np.mean(third_actions)) if len(third_actions) else float("nan")

    mode_val = None
    if len(third_actions):
        try:
            mode_val = stats.mode(third_actions, keepdims=True)[0][0]
        except Exception:
            values, counts = np.unique(np.array(third_actions), return_counts=True)
            mode_val = float(values[np.argmax(counts)])

    summary_path = os.path.join(save_folder, "simulation_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Best Reward: {best_reward:.1f}\n")
        f.write(f"Average Reward: {avg_reward:.1f}\n")
        f.write(f"Worst Reward: {worst_reward:.1f}\n\n")
        f.write(f"Average Decisions per Episode: {avg_decisions_taken:.1f}\n")
        f.write(f"Average Simulation per Episode: {avg_sim_time_str}\n\n")
        f.write(f"Percentage of Episodes Stopped Early: {percent_stopped_early:.1f}%\n\n")
        f.write(f"Overall Simulation Runtime: {overall_runtime_str}\n")
        if mode_val is None or np.isnan(avg_third_action) or np.isnan(median_third_action):
            f.write("Third Action Median | Average | Mode: n/a | n/a | n/a\n")
        else:
            f.write(
                f"Third Action Median | Average | Mode: {median_third_action:.2f} | "
                f"{avg_third_action:.2f} | {float(mode_val):.2f}\n"
            )


def save_config(config_data, save_folder: str | None = None, filename: str = "config.json") -> str:
    """
    Save GA configuration to <save_folder>/<filename>.
    """
    save_folder = save_folder or get_algo_save_folder("GA")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, filename)
    with open(save_path, "w") as f:
        json.dump(config_data, f, indent=4)
    return save_path


def save_best_individual(
    individual, fitness, save_folder: str | None = None, filename: str = "best_individual.txt"
) -> str:
    """
    Save the best GA individual to <save_folder>/<filename>.
    """
    save_folder = save_folder or get_algo_save_folder("GA")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, filename)
    with open(save_path, "w") as f:
        f.write(f"Best Fitness: {fitness}\n")
        f.write(f"Chromosome (Action Sequence): {individual}\n")
    return save_path
