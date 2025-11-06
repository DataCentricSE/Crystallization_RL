import torch
import numpy as np
from ddpg.crystallization_env import CrystallizationEnv
from common.constants import NUM_EPISODES_DDPG, SIMULATION_TIME_LIMIT, ASSIGN_FINAL_REWARD_TO_ALL_STEPS, NOISE_TYPE
from common.utils import compute_average_q_value, log_episode, finalize_simulation, scale_action, unscale_action


def main():
    rewards, stop_early_flags, eps_values = [], [], []
    all_episode_transitions, decisions_taken, sim_times_per_episode = [], [], []
    q_values_list, q_losses_list, temp_decisions, time_decisions, stop_decisions = [], [], [], [], []

    env = CrystallizationEnv()
    agent = env.agent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for episode in range(NUM_EPISODES_DDPG):
        transitions, state = [], env.reset()
        agent.reset()
        episode_reward, done, steps_in_episode = 0, False, 0

        episode_temp_actions, episode_time_actions, episode_stop_flags, episode_q_loss = [], [], [], []

        while not done:
            raw_action = agent.act(state)
            if steps_in_episode == 0:
                raw_action[2] = 1.0

            episode_temp_actions.append(raw_action[0])
            episode_time_actions.append(raw_action[1])
            episode_stop_flags.append(raw_action[2])

            scaled_action = scale_action(raw_action)
            next_state, reward, done, adjusted_action = env.step(scaled_action)
            raw_adjusted_action = unscale_action(adjusted_action)
            transitions.append((state, raw_adjusted_action, next_state, reward, done))
            episode_reward += reward
            steps_in_episode += 1
            state = next_state

        if ASSIGN_FINAL_REWARD_TO_ALL_STEPS:
            transitions = [(s, a, ns, episode_reward, d) for (s, a, ns, r, d) in transitions]

        avg_temp = np.mean(episode_temp_actions)
        avg_time = np.mean(episode_time_actions)
        avg_stop = np.mean(episode_stop_flags)

        temp_decisions.append(avg_temp)
        time_decisions.append(avg_time)
        stop_decisions.append(avg_stop)
        decisions_taken.append(steps_in_episode)
        sim_times_per_episode.append(env.final_time)
        stopped_early = env.final_time < SIMULATION_TIME_LIMIT
        stop_early_flags.append(stopped_early)

        for i in range(steps_in_episode):
            s, a, ns, r, d = transitions[i]
            q_loss = agent.step(s, a, r, ns, d, stopped_early)
            if q_loss is not None:
                episode_q_loss.append(q_loss)

        rewards.append(episode_reward)
        all_episode_transitions.append(transitions)
        eps_values.append(agent.epsilon if hasattr(agent, "epsilon") else 0)
        q_values_list.append(compute_average_q_value(agent, transitions, device))
        q_losses_list.append(np.mean([loss for loss in episode_q_loss if loss is not None]) if episode_q_loss else 0.0)

        log_episode(episode, episode_reward, transitions, stopped_early, env, NUM_EPISODES_DDPG)

        if NOISE_TYPE == "gaussian":
            agent.noise.update(episode)

    finalize_simulation(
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
        NUM_EPISODES_DDPG,
    )


if __name__ == "__main__":
    main()
