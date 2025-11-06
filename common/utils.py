import os
from datetime import datetime
import numpy as np
import torch
from scipy.interpolate import interp1d

from common.constants import (
    SIM_START,
    TEMP_MAX,
    TEMP_MIN,
    TIME_MAX,
    TIME_MIN,
)

from common.save_utils import get_algo_save_folder, write_transitions_file, write_simulation_summary


def moving_average(data, window_size):
    return np.convolve(data, np.ones(window_size) / window_size, mode="valid")


def format_seconds(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours:02d}:{minutes:02d}"


def get_avg_data(data, window_size, label="data"):
    if len(data) < window_size:
        print(f"Not enough data to compute moving average for {label}. Plotting raw data only.")
        return data, np.arange(1, len(data) + 1)
    else:
        return moving_average(data, window_size), np.arange(window_size, len(data) + 1)


def interpolate_trajectory(tVec, Tvec, num_points=30):
    total_time = tVec[-1]
    interpolated_time_points = np.linspace(0, total_time, num_points)
    interpolator = interp1d(tVec, Tvec, kind="linear")
    interpolated_temperature_points = interpolator(interpolated_time_points)
    return interpolated_temperature_points, interpolated_time_points


def compute_average_q_value(agent, transitions, device):
    q_values = []
    for state, action, _, _, _ in transitions:
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        action_tensor = torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            q_val = agent.critic_local(state_tensor, action_tensor)
            q_values.append(q_val.item())
    return np.mean(q_values) if q_values else 0.0


def calculate_summary_stats(
    sim_start,
    rewards,
    stop_early_flags,
    decisions_taken,
    sim_times,
    all_episode_transitions,
    num_episodes,
):
    avg_reward = np.mean(rewards)
    best_reward = np.max(rewards)
    worst_reward = np.min(rewards)
    avg_decisions_taken = np.mean(decisions_taken)
    avg_sim_time = np.mean(sim_times)
    avg_sim_time_str = format_seconds(avg_sim_time)
    overall_runtime_delta = datetime.now() - sim_start
    total_seconds = overall_runtime_delta.total_seconds()
    overall_runtime_str = format_seconds(total_seconds)
    percent_stopped_early = 100.0 * np.sum(stop_early_flags) / num_episodes

    third_actions = [
        action[2] for episode_transitions in all_episode_transitions for _, action, _, _, _ in episode_transitions
    ]

    return {
        "avg_reward": avg_reward,
        "best_reward": best_reward,
        "worst_reward": worst_reward,
        "avg_decisions_taken": avg_decisions_taken,
        "avg_sim_time_str": avg_sim_time_str,
        "overall_runtime_str": overall_runtime_str,
        "percent_stopped_early": percent_stopped_early,
        "third_actions": third_actions,
    }


def format_full_state(state):
    """Scales every element in the state from [-1,1] into [TEMP_MIN, TEMP_MAX] and formats with a 'c' suffix."""
    formatted_elements = []
    for val in np.array(state).flatten():
        scaled_val = (val + 1) * (TEMP_MAX - TEMP_MIN) / 2 + TEMP_MIN
        formatted_elements.append(f"{round(scaled_val, 1)}c")
    return "[" + ", ".join(formatted_elements) + "]"


def scale_action(raw_action):
    """Scales raw actions (in [-1,1]) to the given temperature and time ranges.
    The stop action (index 2) remains unchanged."""
    scaled_temp = (raw_action[0] + 1) * (TEMP_MAX - TEMP_MIN) / 2 + TEMP_MIN
    scaled_time = (raw_action[1] + 1) * (TIME_MAX - TIME_MIN) / 2 + TIME_MIN
    return np.array([scaled_temp, scaled_time, raw_action[2]])


def unscale_action(scaled_action):
    """Unscales actions from the given temperature and time ranges back to [-1, 1].
    The stop action (index 2) remains unchanged."""
    raw_temp = 2 * (scaled_action[0] - TEMP_MIN) / (TEMP_MAX - TEMP_MIN) - 1
    raw_time = 2 * (scaled_action[1] - TIME_MIN) / (TIME_MAX - TIME_MIN) - 1
    return np.array([raw_temp, raw_time, scaled_action[2]])


def finalize_simulation(
    rewards,
    stop_early_flags,
    decisions_taken,
    sim_times_per_episode,
    all_episode_transitions,
    q_values_list,
    q_losses_list,
    temp_decisions,
    time_decisions,
    stop_decisions,
    num_episodes,  # ← pass in the algorithm-specific episode count
):
    save_folder = get_algo_save_folder("DDPG")
    summary_stats = calculate_summary_stats(
        SIM_START,
        rewards,
        stop_early_flags,
        decisions_taken,
        sim_times_per_episode,
        all_episode_transitions,
        num_episodes,
    )

    write_simulation_summary(
        save_folder,
        summary_stats["best_reward"],
        summary_stats["avg_reward"],
        summary_stats["worst_reward"],
        summary_stats["avg_decisions_taken"],
        summary_stats["avg_sim_time_str"],
        summary_stats["overall_runtime_str"],
        summary_stats["percent_stopped_early"],
        summary_stats["third_actions"],
    )

    episodes_array = np.arange(1, num_episodes + 1)
    plots.plot_training_rewards_ddpg(rewards, stop_early_flags=stop_early_flags, save_folder=save_folder)
    plots.plot_decisions_over_episodes(
        episodes_array, temp_decisions, time_decisions, stop_decisions, save_folder=save_folder
    )
    plots.plot_moving_avg_decisions_simtime(
        episodes_array, decisions_taken, sim_times_per_episode, save_folder=save_folder
    )
    plots.plot_q_values(q_values_list, q_losses_list, save_folder=save_folder)


def log_episode(episode, episode_reward, transitions, stopped_early, env, num_episodes):
    save_folder = get_algo_save_folder("DDPG")
    ep_folder_name = f"{episode_reward:.2f}reward{episode+1}_episode"
    ep_folder = os.path.join(save_folder, ep_folder_name)
    os.makedirs(ep_folder, exist_ok=True)

    plots.plot_crystallization_results_ddpg(
        tspan=env.tspan,
        CS=env.CS,
        c=env.c,
        DV10=env.DV10,
        DV50=env.DV50,
        DV90=env.DV90,
        Temp=env.Temp,
        reward=episode_reward,
        decisions=len(transitions),
        time=env.final_time,
        save_folder=ep_folder,
        file_name=ep_folder_name,
    )

    write_transitions_file(transitions, ep_folder, stopped_early)
    print(f"Episode {episode+1}/{num_episodes} completed with reward: {episode_reward}\n")


import common.plot_utils as plots
