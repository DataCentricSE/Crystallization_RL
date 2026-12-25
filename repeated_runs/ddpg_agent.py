"""DDPG agent with configurable network sizes and hyperparameters (the learning rule is that of ddpg/agent.py)."""
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ddpg.agent import GaussianNoise, OUNoise, ReplayBuffer


class OptimizedActor(nn.Module):
    """Actor network with configurable architecture."""

    def __init__(self, state_size, action_size, hidden_sizes):
        super(OptimizedActor, self).__init__()

        layers = []
        prev_size = state_size

        for i, hidden_size in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, action_size))
        layers.append(nn.Tanh())

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        return self.network(state)


class OptimizedCritic(nn.Module):
    """Critic network with configurable architecture."""

    def __init__(self, state_size, action_size, hidden_sizes):
        super(OptimizedCritic, self).__init__()

        # First layer processes state only
        self.state_layer = nn.Linear(state_size, hidden_sizes[0])
        self.state_norm = nn.LayerNorm(hidden_sizes[0])

        # Subsequent layers process concatenated state and action
        layers = []
        prev_size = hidden_sizes[0] + action_size

        for i in range(1, len(hidden_sizes)):
            layers.append(nn.Linear(prev_size, hidden_sizes[i]))
            layers.append(nn.LayerNorm(hidden_sizes[i]))
            layers.append(nn.ReLU())
            prev_size = hidden_sizes[i]

        layers.append(nn.Linear(prev_size, 1))

        self.action_layers = nn.Sequential(*layers)
        self.relu = nn.ReLU()

    def forward(self, state, action):
        xs = self.relu(self.state_norm(self.state_layer(state)))
        x = torch.cat((xs, action), dim=1)
        return self.action_layers(x)


class OptimizedDDPGAgent:
    """DDPG Agent with configurable hyperparameters."""

    def __init__(self, state_size, action_size, hyperparams: Dict[str, Any]):
        self.state_size = state_size
        self.action_size = action_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Extract hyperparameters
        self.gamma = hyperparams['gamma']
        self.tau = hyperparams['tau']
        self.warmup_transitions = hyperparams['warmup_transitions']

        # Network architecture
        actor_hidden_sizes = hyperparams['actor_hidden_sizes']
        critic_hidden_sizes = hyperparams['critic_hidden_sizes']

        # Initialize networks
        self.actor_local = OptimizedActor(state_size, action_size, actor_hidden_sizes).to(self.device)
        self.actor_target = OptimizedActor(state_size, action_size, actor_hidden_sizes).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=hyperparams['lr_actor'])

        self.critic_local = OptimizedCritic(state_size, action_size, critic_hidden_sizes).to(self.device)
        self.critic_target = OptimizedCritic(state_size, action_size, critic_hidden_sizes).to(self.device)
        self.critic_optimizer = optim.Adam(
            self.critic_local.parameters(),
            lr=hyperparams['lr_critic'],
            weight_decay=hyperparams['weight_decay']
        )

        # Initialize noise
        if hyperparams['noise_type'] == 'gaussian':
            self.noise = GaussianNoise(
                action_size,
                initial_sigma=hyperparams['noise_initial_sigma'],
                final_sigma=hyperparams['noise_final_sigma'],
                decay_episodes=hyperparams['noise_decay_episodes']
            )
        else:  # OU noise
            self.noise = OUNoise(
                action_size,
                theta=hyperparams['ou_theta'],
                sigma=hyperparams['ou_sigma']
            )

        # Initialize replay buffer
        self.memory = ReplayBuffer(
            action_size,
            hyperparams['buffer_size'],
            hyperparams['batch_size']
        )

        # Copy parameters to target networks
        self.soft_update(self.actor_local, self.actor_target, 1.0)
        self.soft_update(self.critic_local, self.critic_target, 1.0)

    def step(self, state, action, reward, next_state, done, stopped_early):
        """Save experience and learn if enough samples are available."""
        self.memory.add(state, action, reward, next_state, done, stopped_early)

        if len(self.memory) > self.warmup_transitions:
            experiences = self.memory.sample()
            return self.learn(experiences, self.gamma)
        return None

    def act(self, state, add_noise=True):
        """Returns actions for given state as per current policy."""
        state = torch.from_numpy(state).float().to(self.device)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy()
        self.actor_local.train()

        if add_noise:
            action += self.noise.sample()
            action = np.clip(action, -1, 1)

        return action

    def reset(self):
        """Reset noise for new episode."""
        self.noise.reset_noise()

    def learn(self, experiences, gamma):
        """Update policy and value parameters using given batch of experience tuples."""
        states, actions, rewards, next_states, dones = experiences

        # Update critic
        actions_next = self.actor_target(next_states)
        Q_targets_next = self.critic_target(next_states, actions_next)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        Q_expected = self.critic_local(states, actions)
        critic_loss = nn.functional.mse_loss(Q_expected, Q_targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1)
        self.critic_optimizer.step()

        # Update actor
        actions_pred = self.actor_local(states)
        actor_loss = -self.critic_local(states, actions_pred).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update target networks
        self.soft_update(self.critic_local, self.critic_target, self.tau)
        self.soft_update(self.actor_local, self.actor_target, self.tau)

        return critic_loss.item()

    def soft_update(self, local_model, target_model, tau):
        """Soft update model parameters."""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
