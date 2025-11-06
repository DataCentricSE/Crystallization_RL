import numpy as np
import matplotlib.pyplot as plt


def moving_average(data, window_size):
    import numpy as np

    return np.convolve(data, np.ones(window_size) / window_size, mode="valid")


def format_seconds(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours:02d}:{minutes:02d}"


def get_avg_data(data, window_size, label="data"):
    import numpy as np

    if len(data) < window_size:
        print(f"Not enough data to compute moving average for {label}. Plotting raw data only.")
        return data, np.arange(1, len(data) + 1)
    else:
        return moving_average(data, window_size), np.arange(window_size, len(data) + 1)


from ga.crystallization_env import CrystallizationEnv
from common.save_utils import save_figure, get_algo_save_folder, save_figure_pickle
from common.constants import PLOT_WINDOW_SIZE_DQN, PLOT_WINDOW_SIZE_DDPG


def plot_crystallization_panels(tspan, CS, c, DV10, DV50, DV90, Temp, header=None):
    """
    Draw the standard 3-panel crystallization figure.
    Returns the matplotlib Figure object; caller is responsible for saving.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    # 1) Concentration
    axes[0].plot(tspan / 3600, CS, "r--", label="Solubility", linewidth=2)
    axes[0].plot(tspan / 3600, c, "g", label="Concentration", linewidth=2)
    axes[0].set_title("Concentration", fontsize=24)
    axes[0].set_xlabel("Time (h)", fontsize=20)
    axes[0].set_ylabel("Concentration (weight. frac)", fontsize=20)
    axes[0].legend(fontsize=14, loc="upper left")
    axes[0].grid(True)

    # 2) Particle Size Distribution
    axes[1].plot(tspan / 3600, DV10, "r--", label="Dv_10", linewidth=2)
    axes[1].plot(tspan / 3600, DV50, "g-.", label="Dv_50", linewidth=2)
    axes[1].plot(tspan / 3600, DV90, "b-", label="Dv_90", linewidth=2)
    axes[1].axhline(y=65, color="r", linestyle=":", label="DV10 = 65 µm")
    axes[1].axhline(y=85, color="g", linestyle=":", label="DV50 = 85 µm")
    axes[1].axhline(y=115, color="b", linestyle=":", label="DV90 = 115 µm")
    axes[1].set_title("Particle Size Distribution", fontsize=24)
    axes[1].set_xlabel("Time (h)", fontsize=20)
    axes[1].set_ylabel("Particle size (µm)", fontsize=20)
    axes[1].legend(fontsize=14, loc="upper left")
    axes[1].grid(True)

    # 3) Temperature profile
    axes[2].plot(tspan / 3600, Temp, "b-", label="Temperature", linewidth=2)
    axes[2].set_title("Temperature Profile", fontsize=24)
    axes[2].set_xlabel("Time (h)", fontsize=20)
    axes[2].set_ylabel("Temperature (°C)", fontsize=20)
    axes[2].legend(fontsize=14, loc="upper left")
    axes[2].grid(True)

    if header:
        fig.suptitle(header, fontsize=24)

    plt.tight_layout()
    return fig


def plot_crystallization_results_ddpg(
    tspan,
    CS,
    c,
    DV10,
    DV50,
    DV90,
    Temp,
    reward,
    decisions,
    time,
    save_folder,
    file_name,
    simulation_time_s=None,
):
    """
    DDPG wrapper around the shared 3-panel figure.
    """
    ctl_str = format_seconds(time) if time is not None else None
    sim_str = format_seconds(simulation_time_s) if simulation_time_s is not None else None

    header_parts = [f"Final Reward: {reward:.2f}", f"Decisions Taken: {decisions}"]
    if ctl_str is not None:
        header_parts.append(f"Control Time: {ctl_str}")
    if sim_str is not None:
        header_parts.append(f"Simulation Time: {sim_str}")

    header = ", ".join(header_parts)
    fig = plot_crystallization_panels(tspan, CS, c, DV10, DV50, DV90, Temp, header=header)
    save_figure(fig, file_name, save_folder, add_timestamp=False)


def plot_crystallization_results_dqn(
    tspan, CS, c, DV10, DV50, DV90, Temp, reward, decisions, save_folder=None, filename_prefix=None
):
    """
    DQN wrapper around the shared 3-panel figure.
    """
    header = f"Final Reward: {reward:.2f}, Decisions Taken: {decisions}"
    fig = plot_crystallization_panels(tspan, CS, c, DV10, DV50, DV90, Temp, header=header)

    if save_folder is None:
        save_folder = get_algo_save_folder("DQN")
    if filename_prefix is None:
        filename_prefix = str(int(reward))

    save_figure(fig, filename_prefix, save_folder, add_timestamp=True)


def plot_training_rewards(
    rewards,
    stop_early_flags=None,
    eps_values=None,
    window_size=PLOT_WINDOW_SIZE_DDPG,
    save_folder=None,
    file_name="rewards",
    eps_plot_ma=True,
    early_plot_ma=True,
):
    """
    Unified training curve:
      - Plots moving-average reward (if enough points)
      - Optionally plots early-stop percentage on a twin y-axis
      - Optionally plots epsilon on a second twin y-axis
    `eps_plot_ma=False` reproduces the DQN behavior of plotting raw epsilon.
    """
    reward_label = f"Reward MA (window={window_size})"
    eps_label = f"Epsilon MA (window={window_size})"

    moving_avg_rewards, avg_episodes_rewards = get_avg_data(rewards, window_size, label="rewards")

    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.set_xlabel("Episode", fontsize=24)
    ax1.set_ylabel("Reward", color="tab:orange", fontsize=24)

    if len(rewards) >= window_size:
        ax1.plot(
            avg_episodes_rewards,
            moving_avg_rewards,
            color="tab:orange",
            label=reward_label,
            linewidth=2,
        )

    ax1.tick_params(axis="y", labelcolor="tab:orange", labelsize=18)
    ax1.tick_params(axis="x", labelsize=18)
    title = "Training Rewards"

    ax2 = None
    if stop_early_flags is not None:
        early_flags_percent = np.array(stop_early_flags, dtype=float) * 100.0
        if early_plot_ma:
            moving_avg_early, avg_episodes_early = get_avg_data(
                early_flags_percent, window_size, label="early stop percentage"
            )
            # For DDPG, the label for the red line will now be "Early Stop % (MA)"
            series_x, series_y, series_label = (
                avg_episodes_early,
                moving_avg_early,
                f"Early Stop % (MA) w={window_size}",
            )
        else:
            series_x = np.arange(1, len(early_flags_percent) + 1)
            series_y = early_flags_percent
            series_label = "Early Stop %"

        ax2 = ax1.twinx()
        ax2.set_ylabel("Early Stop %", color="tab:red", fontsize=24)
        if len(series_y) > 0:
            ax2.plot(series_x, series_y, color="tab:red", linestyle="--", label=series_label, linewidth=2)
        ax2.tick_params(axis="y", labelcolor="tab:red", labelsize=18)
        title += " & Early Stop %"

    ax3 = None
    if eps_values is not None:
        if eps_plot_ma:
            moving_avg_eps, avg_episodes_eps = get_avg_data(eps_values, window_size, label="epsilon")
            ex, ey = avg_episodes_eps, moving_avg_eps
        else:
            ex = np.arange(1, len(eps_values) + 1)
            ey = eps_values
            eps_label = "Epsilon"

        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("outward", 60))
        ax3.set_ylabel("Epsilon", color="tab:green", fontsize=24)
        if len(ey) > 0:
            ax3.plot(ex, ey, color="tab:green", linestyle=":", label=eps_label, linewidth=2)
        ax3.tick_params(axis="y", labelcolor="tab:green", labelsize=18)
        title += " & Epsilon"

    # Collect handles and labels from ALL axes for ONE united legend
    handles, labels = ax1.get_legend_handles_labels()
    if ax2:
        h2, l2 = ax2.get_legend_handles_labels()
        handles.extend(h2)
        labels.extend(l2)
    if ax3: 
        h3, l3 = ax3.get_legend_handles_labels()
        handles.extend(h3)
        labels.extend(l3)

    # Create the single, united legend for the whole figure
    if handles:
        ax1.legend(handles, labels, loc="upper left", fontsize=14)

    plt.title(title + " Over Episodes", fontsize=27)
    save_figure(fig, file_name, save_folder)
    save_figure_pickle(fig, file_name, save_folder)


def plot_training_rewards_ddpg(
    rewards, stop_early_flags=None, eps_values=None, window_size=PLOT_WINDOW_SIZE_DDPG, save_folder=None
):
    """
    Backward-compatible wrapper that calls the unified plotter with
    moving-average epsilon and early-stop series.
    """
    plot_training_rewards(
        rewards=rewards,
        stop_early_flags=stop_early_flags,
        eps_values=eps_values,
        window_size=window_size,
        save_folder=save_folder,
        file_name="rewards",
        eps_plot_ma=True,
        early_plot_ma=True,
    )


def plot_training_rewards_dqn(
    rewards, eps_values, save_folder=None, window_size=PLOT_WINDOW_SIZE_DQN, filename_prefix="rewards_eps"
):
    """
    Backward-compatible wrapper that calls the unified plotter and
    plots epsilon as a raw curve (like the original DQN function).
    """
    plot_training_rewards(
        rewards=rewards,
        stop_early_flags=None,
        eps_values=eps_values,
        window_size=window_size,
        save_folder=save_folder or get_algo_save_folder("DQN"),
        file_name=filename_prefix,
        eps_plot_ma=False,
        early_plot_ma=True,
    )


def plot_decisions_over_episodes(episodes, avg_temp_decisions, avg_time_decisions, avg_stop_decisions, save_folder):
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    axes[0].plot(episodes, avg_temp_decisions, color="blue", linewidth=2, label="Avg Temperature Decision")
    axes[0].set_ylabel("Temperature Decision", fontsize=20)
    axes[0].legend(fontsize=14, loc="upper left")
    axes[0].grid(True)

    axes[1].plot(episodes, avg_time_decisions, color="green", linewidth=2, label="Avg Time Decision")
    axes[1].set_ylabel("Time Decision", fontsize=20)
    axes[1].legend(fontsize=14, loc="upper left")
    axes[1].grid(True)

    axes[2].plot(episodes, avg_stop_decisions, color="red", linewidth=2, label="Avg Stop Decision")
    axes[2].set_xlabel("Episode", fontsize=20)
    axes[2].set_ylabel("Stop Decision", fontsize=20)
    axes[2].legend(fontsize=14, loc="upper left")
    axes[2].grid(True)

    fig.suptitle("Average Decisions Over Episodes", fontsize=24)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "decisions_over_episodes", save_folder)


def plot_moving_avg_decisions_simtime(episodes, decisions, sim_times, save_folder, window_size=PLOT_WINDOW_SIZE_DDPG):
    moving_avg_decisions, avg_episodes = get_avg_data(decisions, window_size, "decisions")
    moving_avg_sim_time, _ = get_avg_data(sim_times, window_size, "simulation times")
    moving_avg_sim_time = np.array(moving_avg_sim_time) / 60.0  # seconds -> minutes

    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(avg_episodes, moving_avg_decisions, color="blue", linewidth=2, label="Avg Decisions Taken")
    axes[0].set_ylabel("Decisions Taken", fontsize=20)
    axes[0].legend(fontsize=14, loc="upper left")
    axes[0].grid(True)

    axes[1].plot(avg_episodes, moving_avg_sim_time, color="green", linewidth=2, label="Avg Simulation Time (min)")
    axes[1].set_xlabel("Episode", fontsize=20)
    axes[1].set_ylabel("Simulation Time (minutes)", fontsize=20)
    axes[1].legend(fontsize=14, loc="upper left")
    axes[1].grid(True)

    fig.suptitle(f"{window_size}-Episode Moving Average: Decisions & Simulation Time", fontsize=24)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, "moving_avg_decisions_simtime", save_folder)


def plot_q_values(q_values, q_losses, save_folder=None, window_size=PLOT_WINDOW_SIZE_DDPG):
    moving_avg_q_values, avg_episodes = get_avg_data(q_values, window_size, "Q values")
    moving_avg_q_losses, _ = get_avg_data(q_losses, window_size, "Q losses")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel("Episode", fontsize=20)
    ax1.set_ylabel("Average Q-value", color="tab:blue", fontsize=20)
    ax1.plot(avg_episodes, moving_avg_q_values, label="Average Q-value (MA)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Q Loss", color="tab:red", fontsize=20)
    ax2.plot(avg_episodes, moving_avg_q_losses, label="Q Loss (MA)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.legend(fontsize=14, loc="upper left")
    ax2.legend(fontsize=14, loc="upper left")

    plt.title("Q-value and Q Loss Trend Over Episodes", fontsize=27)
    fig.tight_layout()
    save_figure(fig, "q_values_and_q_loss_over_episodes", save_folder)


def plot_ga_convergence(
    generations,
    best_fitness_history,
    avg_fitness_history,
    save_folder=None,
    filename_prefix="ga_convergence",
    add_timestamp=True,
    ext="png",
):
    """
    Plot GA fitness convergence and save via save_figure.
    Defaults to the GA algorithm folder.
    """
    fig = plt.figure(figsize=(12, 7))
    plt.plot(generations, best_fitness_history, marker="o", linestyle="-", label="Best Fitness")
    plt.plot(generations, avg_fitness_history, marker="x", linestyle="--", label="Average Fitness")
    plt.title("Genetic Algorithm: Fitness Convergence Over Generations", fontsize=27)
    plt.xlabel("Generation", fontsize=20)
    plt.ylabel("Fitness (Reward)", fontsize=20)
    plt.legend(fontsize=14, loc="upper left")
    plt.grid(True)
    plt.tight_layout()

    target_folder = save_folder or get_algo_save_folder("GA")
    save_figure(fig, filename_prefix, target_folder, add_timestamp=add_timestamp, ext=ext)

    # Also save the matplotlib figure as a pickle for later recreation
    from common.save_utils import save_figure_pickle

    save_figure_pickle(fig, filename_prefix, target_folder)


def visualize_best_solution(
    best_individual,
    save_folder=None,
    filename_prefix="ga_best_solution",
    add_timestamp=True,
    ext="png",
):
    """
    Run the env with the best individual, render the standard 3-panel plot,
    and save via save_figure to the GA folder by default.
    """
    env = CrystallizationEnv()
    env.reset()

    for action in best_individual:
        _, _, done = env.step(action, is_ga_evaluation=True)
        if done:
            break

    final_reward = env.calculate_results(chromosome_length=len(best_individual), is_ga_evaluation=False)
    tspan = env.tspan

    header = f"GA Best Solution\nFinal Reward: {final_reward:.2f}, Actions: {env.steps_taken}"
    fig = plot_crystallization_panels(tspan, env.CS, env.c, env.DV10, env.DV50, env.DV90, env.Temp, header=header)

    target_folder = save_folder or get_algo_save_folder("GA")
    save_figure(fig, filename_prefix, target_folder, add_timestamp=add_timestamp, ext=ext)


def visualize_ga_best_solution(
    best_individual,
    save_folder=None,
    filename_prefix="ga_best_solution",
    add_timestamp=True,
    ext="png",
):
    """
    Runs the environment with the best GA individual and visualizes the results.
    This function uses the GA-specific simulation runner to ensure the visualization
    matches the fitness evaluation.
    """

    from ga.crystallization_env import CrystallizationEnv
    from ga.agent import run_simulation_with_chromosome
    from common.save_utils import get_algo_save_folder, save_figure

    env = CrystallizationEnv()

    effective_actions = run_simulation_with_chromosome(env, best_individual)
    final_reward = env.calculate_results(chromosome_length=effective_actions, is_ga_evaluation=False)
    tspan = env.tspan

    # The plot header will now show the correct reward and number of actions
    header = f"GA Best Solution\nFinal Reward: {final_reward:.2f}, Actions: {effective_actions}"
    fig = plot_crystallization_panels(tspan, env.CS, env.c, env.DV10, env.DV50, env.DV90, env.Temp, header=header)

    target_folder = save_folder or get_algo_save_folder("GA")
    save_figure(fig, filename_prefix, target_folder, add_timestamp=add_timestamp, ext=ext)
