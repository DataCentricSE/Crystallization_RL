# =========================
# DDPG/ENVIRONMENT CONSTANTS
# =========================

NUM_EPISODES_DDPG = 10_000  # Number of training episodes (DDPG)
PLOT_WINDOW_SIZE_DDPG = 100  # Window size for moving average plots

NOISE_TYPE = "gaussian"  # Type of noise for exploration
SQUASH_METHOD = "clip"  # Method to squash actions to valid range
ASSIGN_FINAL_REWARD_TO_ALL_STEPS = True  # Assign final reward to all steps in episode

STATE_SIZE = 11  # Dimension of the state space
ACTION_SIZE = 3  # Dimension of the action space

TEMP_MIN, TEMP_MAX = 20, 50  # Temperature range (°C)
TIME_MIN, TIME_MAX = 900, 7200  # Time range for actions (seconds), 15 min to 2 hours
SIMULATION_TIME_LIMIT = 9000  # Maximum simulation time (seconds), 2h 30m
COOLDOWN_DURATION = 7200  # Cooldown period duration (seconds)
PRE_COOLDOWN_DURATION = 1800  # Pre-cooldown period duration (seconds)
COOLDOWN_TEMP = 20  # Temperature during cooldown periods (°C)

BUFFER_SIZE = 25_000  # Replay memory size (DDPG)
BATCH_SIZE = 128  # Mini-batch size (DDPG)
GAMMA = 0.99  # Discount factor (DDPG)
TAU = 0.005  # Soft update parameter for target networks (DDPG)
LR_ACTOR = 1e-4  # Learning rate for the actor network (DDPG)
LR_CRITIC = 3e-4  # Learning rate for the critic network (DDPG)
WEIGHT_DECAY = 0  # L2 weight decay for optimizer (DDPG)

GAUSSIAN_NOISE_INITIAL_SIGMA = 0.5  # Initial standard deviation for Gaussian noise
GAUSSIAN_NOISE_FINAL_SIGMA = 0.05  # Final standard deviation for Gaussian noise
GAUSSIAN_NOISE_DECAY_EPISODES = 8000  # Number of episodes over which sigma decays

WARMUP_TRANSITIONS = 500  # Number of initial random transitions to populate the replay buffer

# =========================
# DQN CONSTANTS
# =========================

NUM_EPISODES_DQN = 1600  # Number of training episodes (DQN)
EPS_DECAY_EPISODES = 1400  # Number of episodes over which epsilon decays
PLOT_WINDOW_SIZE_DQN = 50  # Window size for moving average plots (DQN)
REPLAY_MEMORY = 512  # Capacity of the replay buffer (DQN)
DQN_BATCH_SIZE = 32  # Mini-batch size (DQN)
DQN_GAMMA = 0.99  # Discount factor (DQN)
EPS_START = 1.00  # Starting value of epsilon (exploration rate)
EPS_END = 0.05  # Final value of epsilon (exploration rate)
DQN_TAU = 0.005  # Update rate of the target network (DQN)
LR = 1e-3  # Learning rate for the AdamW optimizer (DQN)

# =========================
# GA CONSTANTS
# =========================

CONFIG = {
    "POPULATION_SIZE": 50,  # Number of individuals in each generation
    "GENERATIONS": 10,  # Total number of generations to evolve
    "MUTATION_RATE": 0.2,  # Probability that a gene in an offspring mutates
    "CROSSOVER_RATE": 0.8,  # Probability that two parents perform crossover
    "TOURNAMENT_SIZE": 3,  # Number of candidates sampled per tournament selection
    "ACTION_SPACE_SIZE": 49,  # Cardinality of the discrete action space encoded in genes
    "MIN_SEQ_LEN": 2,  # Minimum chromosome length (actions per individual)
    "MAX_SEQ_LEN": 10,  # Maximum chromosome length (actions per individual)
}

# =========================
# PHYSICAL & PROCESS CONSTANTS
# =========================

kV = 1.85
rhoCryst = 1350
rhoSol = 1000
MATERIAL = {"kV": kV, "rhoCryst": rhoCryst}
SOLUBILITY_CONSTANTS = [9.2e-3, 4.43e-2]
PRIMARY_NUCLEATION_CONSTANTS = [7.18e25, 3.41, 103500, 0]
GROWTH_CONSTANTS = [8.43e6 * 1e6, 2.47, 76740, 0]
DISSOLUTION_CONSTANTS = [2.94e2 * 1e6, 0.51, 51610, 0]
SECONDARY_NUCLEATION_CONSTANTS = [3.52e11, 2.6, 0, 0]

# =========================
# SIMULATION FOLDER SETUP
# =========================

import os
from datetime import datetime

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SIM_START = datetime.now()
SIM_FOLDER_NAME = SIM_START.strftime("%m%d_%H%M")
SIM_FOLDER = os.path.join(BASE_PATH, SIM_FOLDER_NAME)
