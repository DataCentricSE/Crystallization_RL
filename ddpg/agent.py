import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
from collections import namedtuple, deque


from common.constants import (
    BUFFER_SIZE,
    BATCH_SIZE,
    GAMMA,
    TAU,
    LR_ACTOR,
    LR_CRITIC,
    WEIGHT_DECAY,
    SQUASH_METHOD,
    NOISE_TYPE,
    GAUSSIAN_NOISE_INITIAL_SIGMA,
    GAUSSIAN_NOISE_FINAL_SIGMA,
    GAUSSIAN_NOISE_DECAY_EPISODES,
    WARMUP_TRANSITIONS,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, state_size, action_size):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.ln1 = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64, 128)
        self.ln2 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 256)
        self.ln3 = nn.LayerNorm(256)
        self.fc4 = nn.Linear(256, action_size)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, state):
        x = self.relu(self.ln1(self.fc1(state)))
        x = self.relu(self.ln2(self.fc2(x)))
        x = self.relu(self.ln3(self.fc3(x)))
        return self.tanh(self.fc4(x))


class Critic(nn.Module):
    def __init__(self, state_size, action_size):
        super(Critic, self).__init__()
        self.fcs1 = nn.Linear(state_size, 64)
        self.ln1 = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64 + action_size, 128)
        self.ln2 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 128)
        self.ln3 = nn.LayerNorm(128)
        self.fc4 = nn.Linear(128, 1)
        self.relu = nn.ReLU()

    def forward(self, state, action):
        xs = self.relu(self.ln1(self.fcs1(state)))
        x = torch.cat((xs, action), dim=1)
        x = self.relu(self.ln2(self.fc2(x)))
        x = self.relu(self.ln3(self.fc3(x)))
        return self.fc4(x)


class OUNoise:
    """Ornstein-Uhlenbeck process for adding noise to actions."""

    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.2):
        self.size = size
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset_noise(self):
        """Reset the internal state (noise) to mean (mu)."""
        self.state = np.copy(self.mu)

    def sample(self):
        """Update internal state and return it as a noise sample."""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.standard_normal(self.size)
        self.state += dx
        return self.state


class GaussianNoise:
    # Start (σ = 1.0) → 95% of noise values in: [-2.0, 2.0]
    # End (σ = 0.1) → 95% of noise values in: [-0.2, 0.2]

    """Gaussian noise with sigma decay for actions."""

    def __init__(
        self,
        size,
        initial_sigma=GAUSSIAN_NOISE_INITIAL_SIGMA,
        final_sigma=GAUSSIAN_NOISE_FINAL_SIGMA,
        decay_episodes=GAUSSIAN_NOISE_DECAY_EPISODES,
    ):
        self.size = size
        self.initial_sigma = initial_sigma
        self.final_sigma = final_sigma
        self.decay_episodes = decay_episodes
        self.sigma = initial_sigma

    def reset_noise(self):
        # No internal state to reset for Gaussian noise.
        pass

    def sample(self):
        # Generate noise for all dimensions using the decayed sigma.
        noise = np.random.standard_normal(self.size) * self.sigma
        return noise

    def update(self, episode):
        # Linearly decay sigma over the specified number of episodes.
        progress = min(episode / self.decay_episodes, 1.0)
        self.sigma = self.initial_sigma - progress * (self.initial_sigma - self.final_sigma)


class ReplayBuffer:
    """Fixed-size buffer to store experience tuples."""

    def __init__(self, action_size, buffer_size, batch_size):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.stopped_early_flags = deque(maxlen=buffer_size)  # Separate list for tracking early stops

    def add(self, state, action, reward, next_state, done, stopped_early):
        """Save a transition in the replay buffer, but store stopped_early separately."""
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)
        self.stopped_early_flags.append(stopped_early)  # Store flag separately

    def sample(self):
        desired_fraction = 0.5  # Aim for 50% from each category
        desired_completed_sim = int(self.batch_size * desired_fraction)

        # Partition indices instead of experiences
        early_stopped_indices = [i for i, flag in enumerate(self.stopped_early_flags) if flag]
        full_duration_indices = [i for i, flag in enumerate(self.stopped_early_flags) if not flag]

        # Sample from indices instead of experiences
        sample_early_stopped = random.sample(
            early_stopped_indices, min(len(early_stopped_indices), desired_completed_sim)
        )
        sample_full_duration = random.sample(
            full_duration_indices, min(len(full_duration_indices), self.batch_size - len(sample_early_stopped))
        )

        # Gather corresponding experiences
        experiences = [self.memory[i] for i in sample_early_stopped + sample_full_duration]
        random.shuffle(experiences)

        # Convert to tensors
        states = torch.from_numpy(np.vstack([e.state for e in experiences])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences])).float().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences]).astype(np.uint8)).float().to(device)

        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)


class DDPGAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.warmup_size = WARMUP_TRANSITIONS

        self.actor_local = Actor(state_size, action_size).to(device)
        self.actor_target = Actor(state_size, action_size).to(device)
        self.actor_target.load_state_dict(self.actor_local.state_dict())
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=LR_ACTOR)

        self.critic_local = Critic(state_size, action_size).to(device)
        self.critic_target = Critic(state_size, action_size).to(device)
        self.critic_target.load_state_dict(self.critic_local.state_dict())
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=LR_CRITIC, weight_decay=WEIGHT_DECAY)

        self.noise = OUNoise(action_size) if NOISE_TYPE.lower() == "ou" else GaussianNoise(action_size)
        self.memory = ReplayBuffer(action_size, BUFFER_SIZE, BATCH_SIZE)

    def step(self, state, action, reward, next_state, done, stopped_early):
        self.memory.add(state, action, reward, next_state, done, stopped_early)
        if len(self.memory) > max(BATCH_SIZE, self.warmup_size):
            experiences = self.memory.sample()
            critic_loss = self.learn(experiences, GAMMA)
            return critic_loss
        return None

    def act(self, state):
        # Warmup: if not enough experiences, select a random action
        if len(self.memory) < self.warmup_size:
            random_action = np.random.uniform(-1, 1, size=self.action_size)
            random_action[2] = 1
            return random_action

        # Otherwise, follow the actor's policy with noise.
        state = torch.from_numpy(state).float().to(device)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state.unsqueeze(0)).cpu().data.numpy()
        self.actor_local.train()

        noise = self.noise.sample()
        action = action.squeeze()  # Squeeze from (1,3) to (3,)
        action[:2] += noise[:2]  # Add noise to the first two elements only

        if SQUASH_METHOD == "tanh":
            action = np.tanh(action)
        elif SQUASH_METHOD == "clip":
            action = np.clip(action, -1, 1)
        else:
            raise ValueError("squash_method must be 'tanh' or 'clip'")

        return action.squeeze()

    def reset(self):
        """Reset the noise process."""
        self.noise.reset_noise()

    def learn(self, experiences, gamma):
        states, actions, rewards, next_states, dones = experiences

        # ---------------------------- update critic ---------------------------- #
        actions_next = self.actor_target(next_states)
        Q_targets_next = self.critic_target(next_states, actions_next)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        Q_expected = self.critic_local(states, actions)
        critic_loss = nn.MSELoss()(Q_expected, Q_targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_value_(self.critic_local.parameters(), 1)
        self.critic_optimizer.step()

        # ---------------------------- update actor ---------------------------- #
        actions_pred = self.actor_local(states)
        actor_loss = -self.critic_local(states, actions_pred).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_value_(self.actor_local.parameters(), 1)
        self.actor_optimizer.step()

        # ----------------------- update target networks ----------------------- #
        self.soft_update(self.critic_local, self.critic_target, TAU)
        self.soft_update(self.actor_local, self.actor_target, TAU)

        return critic_loss.item()

    def soft_update(self, local_model, target_model, tau):
        """Soft update model parameters."""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
