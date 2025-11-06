import numpy as np

from dqn.agent import DQNAgent
from common.plot_utils import plot_crystallization_results_dqn
from common.crystallization_env_utils import (
    init_env_constants,
    init_env_grid,
    reset_env,
    solve_env_dynamics,
    calculate_env_results,
)
import common.constants as constants


class CrystallizationEnv:
    def __init__(self):
        init_env_constants(self, constants)
        init_env_grid(self)
        self.time_vec = []
        self.temp_vec = []
        self.steps_taken = 0
        self.agent = DQNAgent(state_size=6, action_size=49)

    def reset(self):
        return reset_env(self, initial_temp=50)

    def get_observation(self):
        """
        Get the current observation of the environment.
        Interpolates temperature values to fixed time intervals and scales them between -1 and 1.
        """
        target_times = np.linspace(0, 9000, 6)  # 0 to 2.5 hours, 6 intervals
        interpolated_temps = np.interp(target_times, self.time_vec, self.temp_vec, left=0, right=0)
        min_temp, max_temp = 0, 50
        scaled_temps = 2 * (interpolated_temps - min_temp) / (max_temp - min_temp) - 1
        return scaled_temps

    def step(self, action_idx):
        """
        Perform one step in the environment by taking an action.
        """
        temp_values = list(range(20, 51, 5))  # [20, 25, 30, 35, 40, 45, 50]
        time_values = [x * 60 for x in [30, 45, 60, 75, 90, 105, 120]]  # Minutes converted to seconds

        temp_next = temp_values[action_idx % 7]
        time_next = time_values[action_idx // 7]

        self.steps_taken += 1
        self.time_vec.append(self.time_vec[-1] + time_next)
        self.temp_vec.append(temp_next)

        total_time = self.time_vec[-1]

        if total_time >= 9000:  # Check if total time exceeds or reaches 2 hours 30 minutes (9000 seconds)
            if total_time > 9000:
                excess_time = total_time - 9000
                self.time_vec[-1] -= excess_time  # Ensure the total time is exactly 2 hours 30 minutes

            # Begin cooldown: drop temperature to 20°C at 3 hours (10800 sec)
            cooldown_time = 10800 - self.time_vec[-1]
            self.time_vec.append(self.time_vec[-1] + cooldown_time)
            self.temp_vec.append(20)

            # Maintain temperature at 20°C for 2 additional hours (until 5 hours / 18000 sec)
            extended_cooldown_time = 18000 - self.time_vec[-1]
            self.time_vec.append(self.time_vec[-1] + extended_cooldown_time)
            self.temp_vec.append(20)

            self.solve_dynamics()
            reward = self.calculate_results()
            return self.get_observation(), reward, True  # Simulation ends after the full cooldown to 5 hours

        return self.get_observation(), 0, False  # Continue if total time is less than 2 hours 30 minutes

    def solve_dynamics(self):
        solve_env_dynamics(self)

    @staticmethod
    def reward(Dv_10, Dv_50, Dv_90, steps_taken):
        Dv_10_target, Dv_50_target, Dv_90_target = 65, 85, 115
        reward = 0

        # Reward or penalize for each Dv parameter
        reward += 10 if Dv_10 >= Dv_10_target else -5
        reward += 10 if Dv_50 >= Dv_50_target else -5
        reward += 10 if Dv_90 >= Dv_90_target else -5

        # Penalize for each step taken
        reward -= steps_taken

        return reward

    def calculate_results(self):
        tspan, CS, c, DV10, DV50, DV90, Temp = calculate_env_results(self)
        final_DV10, final_DV50, final_DV90 = DV10[-1], DV50[-1], DV90[-1]
        reward = self.reward(final_DV10, final_DV50, final_DV90, self.steps_taken)
        plot_crystallization_results_dqn(tspan, CS, c, DV10, DV50, DV90, Temp, reward, self.steps_taken)
        return reward
