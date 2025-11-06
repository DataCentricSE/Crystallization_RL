import numpy as np
from scipy.stats import lognorm
from scipy.integrate import solve_ivp
from ddpg.agent import DDPGAgent
from common.modell_fcns import diffEq, LXcalculator

import common.constants as constants
from common.constants import (
    SIMULATION_TIME_LIMIT,
    COOLDOWN_DURATION,
    COOLDOWN_TEMP,
    STATE_SIZE,
    ACTION_SIZE,
    PRE_COOLDOWN_DURATION,
)
from common.crystallization_env_utils import (
    init_env_constants,
    init_env_grid,
    reset_env,
    solve_env_dynamics,
    calculate_env_results,
)


class CrystallizationEnv:
    def __init__(self):
        # Use shared utilities for constants and grid
        init_env_constants(self, constants)
        init_env_grid(self)
        self.time_vec = []
        self.temp_vec = []
        self.steps_taken = 0
        self.agent = DDPGAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)

    def reset(self):
        return reset_env(self, initial_temp=50)

    def solve_dynamics(self):
        solve_env_dynamics(self)

    def step(self, action):
        temp_next = np.clip(action[0], constants.TEMP_MIN, constants.TEMP_MAX)
        time_next = np.clip(action[1], constants.TIME_MIN, constants.TIME_MAX)
        stop_flag = action[2]

        remaining_time = constants.SIMULATION_TIME_LIMIT - self.time_vec[-1]
        time_next = min(time_next, remaining_time)
        adjusted_action = np.array([temp_next, time_next, stop_flag])
        self.steps_taken += 1

        # If stop flag is active, do not update the control period
        if stop_flag < 0:
            reward = self.finalize_simulation(early_stop=True)
            return self.get_observation(), reward, True, adjusted_action

        # Otherwise update control period normally
        self.time_vec.append(self.time_vec[-1] + time_next)
        self.temp_vec.append(temp_next)

        total_time = self.time_vec[-1]
        if total_time >= constants.SIMULATION_TIME_LIMIT:
            reward = self.finalize_simulation(early_stop=False)
            return self.get_observation(), reward, True, adjusted_action

        return self.get_observation(), 0, False, adjusted_action

    def get_observation(self):
        """
        Get the current observation of the environment for DDPG.
        Interpolates temperature values to fixed time intervals and scales them between -1 and 1.
        """
        target_times = np.linspace(0, constants.SIMULATION_TIME_LIMIT, constants.STATE_SIZE)
        time_array = np.array(self.time_vec)
        temp_array = np.array(self.temp_vec)

        # If stopped early, cap the control period at self.final_time; otherwise, use SIMULATION_TIME_LIMIT.
        cap = (
            self.final_time
            if hasattr(self, "stopped_early") and self.stopped_early
            else constants.SIMULATION_TIME_LIMIT
        )

        # Only use (time, temp) pairs up to the cap.
        control_mask = time_array <= cap
        control_times = time_array[control_mask]
        control_temps = temp_array[control_mask]

        # Interpolate: for target times beyond the last decision point, np.interp returns 0.
        interpolated_temps = np.interp(target_times, control_times, control_temps, left=0, right=0)
        scaled_temps = 2 * (interpolated_temps - constants.TEMP_MIN) / (constants.TEMP_MAX - constants.TEMP_MIN) - 1
        return scaled_temps

    def calculate_results(self):
        tspan, CS, c, DV10, DV50, DV90, Temp = calculate_env_results(self)
        self.tspan = tspan
        self.CS = CS
        self.c = c
        self.DV10 = DV10
        self.DV50 = DV50
        self.DV90 = DV90
        self.Temp = Temp
        final_DV10, final_DV50, final_DV90 = DV10[-1], DV50[-1], DV90[-1]
        final_time = self.time_vec[-1]
        reward = self.reward(final_DV10, final_DV50, final_DV90, self.steps_taken, final_time)
        return reward

    def finalize_simulation(self, early_stop):
        final_time = min(self.time_vec[-1], SIMULATION_TIME_LIMIT)
        self.time_vec[-1] = final_time
        self.final_time = final_time
        self.stopped_early = early_stop  # record if we stopped early

        # Always append the cooldown for plotting/evaluation.
        cooldown_start = final_time + PRE_COOLDOWN_DURATION
        self.time_vec.append(cooldown_start)
        self.temp_vec.append(COOLDOWN_TEMP)

        cooldown_end = cooldown_start + COOLDOWN_DURATION
        self.time_vec.append(cooldown_end)
        self.temp_vec.append(COOLDOWN_TEMP)

        self.solve_dynamics()
        reward = self.calculate_results()
        return reward

    def calculate_results(self):
        n, c = self.Y[:, :-1], self.Y[:, -1]
        SIG, CS, DV10, DV50, DV90, Temp = [np.zeros_like(c) for _ in range(6)]
        tspan = np.linspace(0, self.time_vec[-1], 1000)

        for i, Ta in enumerate(np.interp(tspan, self.time_vec, self.temp_vec)):
            cs = self.solubilityConstants[0] * np.exp(Ta * self.solubilityConstants[1])
            SIG[i] = c[i] / cs - 1
            CS[i] = cs
            Temp[i] = Ta
            DV10[i] = LXcalculator(n[i], self.channelMeanSizes, 10)
            DV50[i] = LXcalculator(n[i], self.channelMeanSizes, 50)
            DV90[i] = LXcalculator(n[i], self.channelMeanSizes, 90)

        self.tspan = tspan
        self.CS = CS
        self.c = c
        self.DV10 = DV10
        self.DV50 = DV50
        self.DV90 = DV90
        self.Temp = Temp

        final_DV10, final_DV50, final_DV90 = DV10[-1], DV50[-1], DV90[-1]
        final_time = self.time_vec[-1]

        reward = self.reward(final_DV10, final_DV50, final_DV90, self.steps_taken, final_time)
        return reward

    def add_cooldown_period(self, duration):
        current_time = self.time_vec[-1]
        new_time = current_time + duration
        self.time_vec.append(new_time)
        self.temp_vec.append(COOLDOWN_TEMP)

    def solve_dynamics(self):
        tspan = np.linspace(0, self.time_vec[-1], 1000)
        ci = self.solubilityConstants[0] * np.exp(self.temp_vec[0] * self.solubilityConstants[1])
        csd = [35, 15]
        mu = np.log(csd[0] ** 2 / np.sqrt(csd[0] ** 2 + csd[1] ** 2))
        sig = np.sqrt(np.log(1 + csd[1] ** 2 / csd[0] ** 2))
        initialDistribution = lognorm.pdf(self.channelMeanSizes, sig, scale=np.exp(mu))
        vf = self.kV * np.sum(initialDistribution * self.channelMeanSizes**3 * self.channelWidth) / 1e18
        seedVolFrac = 0.004
        initialDistribution = seedVolFrac / vf * initialDistribution
        sol = solve_ivp(
            diffEq,
            (tspan[0], tspan[-1]),
            np.concatenate((initialDistribution, [ci])),
            method="RK23",
            args=(
                self.time_vec,
                self.temp_vec,
                self.channelWidth,
                self.channelMeanSizes,
                self.solubilityConstants,
                self.primaryNucleationConstants,
                self.growthConstants,
                self.dissolutionConstants,
                self.secondaryNucleationConstants,
                self.material,
            ),
            t_eval=tspan,
        )
        self.Y = sol.y.T

    @staticmethod
    def reward(Dv_10, Dv_50, Dv_90, steps_taken, total_time):
        DV10_target, DV50_target, DV90_target = 65, 85, 115
        num_targets_met = int(Dv_10 >= DV10_target) + int(Dv_50 >= DV50_target) + int(Dv_90 >= DV90_target)

        if num_targets_met == 1:
            target_reward = 20
        elif num_targets_met == 2:
            target_reward = 50
        elif num_targets_met == 3:
            target_reward = 100
        else:
            target_reward = 0

        step_penalty = 5 * steps_taken

        control_time = total_time - PRE_COOLDOWN_DURATION - COOLDOWN_DURATION
        if control_time < SIMULATION_TIME_LIMIT:
            if num_targets_met == 3:
                bonus_for_time = (SIMULATION_TIME_LIMIT - control_time) * (20 / 3600)
            else:
                # bonus_for_time = -50
                bonus_for_time = 0
        else:
            bonus_for_time = 0

        final_reward = target_reward - step_penalty + bonus_for_time
        return final_reward
