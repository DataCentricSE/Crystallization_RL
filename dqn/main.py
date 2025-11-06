import torch
import random
import numpy as np
from common.constants import NUM_EPISODES_DQN
from dqn.crystallization_env import CrystallizationEnv
from common.plot_utils import plot_training_rewards_dqn


def main():
    rewards = []
    eps_values = []
    env = CrystallizationEnv()
    agent = env.agent

    for episode in range(NUM_EPISODES_DQN):
        state = torch.tensor(np.array(env.reset()), dtype=torch.float32, device=agent.device).unsqueeze(0)
        episode_reward = 0
        done = False
        steps_in_episode = 0
        agent.episode_done = episode

        transitions = []

        while not done:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action.item())
            next_state = torch.tensor(np.array(next_state), dtype=torch.float32, device=agent.device).unsqueeze(0)
            reward = torch.tensor([reward], device=agent.device)
            episode_reward += reward.item()

            # Store transition with placeholder reward
            if done:
                transitions.append((state, action, None, reward))
            else:
                transitions.append((state, action, next_state, reward))

            steps_in_episode += 1
            state = next_state

        # Update rewards for all transitions
        final_episode_reward = torch.tensor([episode_reward], device=agent.device)
        for state, action, next_state, _ in transitions:
            agent.remember(state, action, next_state, final_episode_reward)

        for _ in range(steps_in_episode):
            agent.optimize_model()
            agent.update_target_network()

        rewards.append(episode_reward)
        eps_values.append(agent.get_epsilon())
        print(f"Episode {episode + 1}/{NUM_EPISODES_DQN} completed with reward: {episode_reward}")

    plot_training_rewards_dqn(rewards, eps_values)


if __name__ == "__main__":
    main()
