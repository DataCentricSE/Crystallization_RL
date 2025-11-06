import numpy as np
from scipy.stats import lognorm
from scipy.integrate import solve_ivp
from common.grid_fcns import gridGenerator
from common.modell_fcns import diffEq, LXcalculator


class CrystallizationEnv:
    def __init__(self):
        """
        Initialize the crystallization environment with constants and grid.
        """
        self.init_constants()
        self.init_grid()
        self.reset()

    def init_constants(self):
        """
        Initialize the constants required for the environment.
        """
        self.kV = 1.85
        self.rhoCryst = 1350
        self.rhoSol = 1000
        self.material = {"kV": self.kV, "rhoCryst": self.rhoCryst}
        self.solubilityConstants = [9.2e-3, 4.43e-2]
        self.primaryNucleationConstants = [7.18e25, 3.41, 103500, 0]
        self.growthConstants = [8.43e6 * 1e6, 2.47, 76740, 0]
        self.dissolutionConstants = [2.94e2 * 1e6, 0.51, 51610, 0]
        self.secondaryNucleationConstants = [3.52e11, 2.6, 0, 0]

    def init_grid(self):
        """
        Initialize the grid for the environment.
        """
        self.nMesh, self.maxSize, self.minMaxSizeRatio = 501, 1000, 3
        self.gridBoundary, self.channelWidth, self.channelMeanSizes = gridGenerator(
            self.nMesh, self.maxSize, self.minMaxSizeRatio
        )

    def reset(self):
        """
        Reset the environment to its initial state.
        """
        self.time_vec = [0]
        self.temp_vec = [50]
        self.steps_taken = 0

        self.Y = None
        self.tspan = None
        self.CS = None
        self.c = None
        self.DV10 = None
        self.DV50 = None
        self.DV90 = None
        self.Temp = None

        return self.get_observation()

    def get_observation(self):
        """
        Get the current observation of the environment.
        Interpolates temperature values to fixed time intervals and scales them between -1 and 1.
        """
        target_times = np.linspace(0, 10800, 6)  # 0 to 3 hours, 6 intervals
        interpolated_temps = np.interp(target_times, self.time_vec, self.temp_vec, left=0, right=0)
        min_temp, max_temp = 0, 50
        scaled_temps = 2 * (interpolated_temps - min_temp) / (max_temp - min_temp) - 1
        return scaled_temps

    def step(self, action_idx, is_ga_evaluation=False):
        """
        Perform one step in the environment by taking an action.
        The "done" condition is just a simple time check.
        """
        temp_values = list(range(20, 51, 5))
        time_values = [x * 60 for x in [30, 45, 60, 75, 90, 105, 120]]

        temp_next = temp_values[action_idx % 7]
        time_next = time_values[action_idx // 7]

        self.steps_taken += 1
        self.time_vec.append(self.time_vec[-1] + time_next)
        self.temp_vec.append(temp_next)

        total_time = self.time_vec[-1]
        done = total_time >= 9000

        return self.get_observation(), 0, done

    def solve_dynamics(self):
        """
        Finalize the time/temp profile by APPENDING the cooldown and holding periods to the end of the
        action sequence, matching DQN agent behavior (total process 5h/18000s).
        """
        # If it overshot the 9000s limit, cap it at 9000s.
        if self.time_vec[-1] > 9000:
            self.time_vec[-1] = 9000

        t_end_main_process = self.time_vec[-1]

        # 1. Append cooldown to reach 3h (10800s)
        cooldown_time = 10800 - t_end_main_process
        self.time_vec.append(self.time_vec[-1] + cooldown_time)
        self.temp_vec.append(20)

        # 2. Hold at 20°C until 5h (18000s)
        hold_time = 18000 - self.time_vec[-1]
        self.time_vec.append(self.time_vec[-1] + hold_time)
        self.temp_vec.append(20)

        # --- Solve the ODEs for the full, finalized profile ---
        self.tspan = np.linspace(0, self.time_vec[-1], 1000)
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
            (self.tspan[0], self.tspan[-1]),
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
            t_eval=self.tspan,
        )
        self.Y = sol.y.T

    @staticmethod
    def reward(Dv_10, Dv_50, Dv_90, chromosome_length):
        """
        Calculates the reward. The penalty is now based on the total
        length of the chromosome to favor shorter, more efficient solutions.
        """
        Dv_10_target, Dv_50_target, Dv_90_target = 65, 85, 115
        reward_val = 0

        reward_val += 10 if Dv_10 >= Dv_10_target else -5
        reward_val += 10 if Dv_50 >= Dv_50_target else -5
        reward_val += 10 if Dv_90 >= Dv_90_target else -5

        # The penalty is for the full length of the gene sequence
        reward_val -= chromosome_length

        return reward_val

    def calculate_results(self, chromosome_length, is_ga_evaluation=False):
        """
        Calculates results and computes the final reward, passing the
        chromosome length to the reward function for the penalty.
        """
        # Ensure the ODEs have been solved. If not (e.g., short action sequence), solve them now.
        if self.Y is None:
            self.solve_dynamics()
            if self.Y is None:  # If solving still fails
                return -100

        n = self.Y[:, :-1]
        self.c = self.Y[:, -1]

        # Initialize result vectors if they haven't been already
        if self.CS is None:
            self.CS = np.zeros_like(self.c)
        if self.DV10 is None:
            self.DV10 = np.zeros_like(self.c)
        if self.DV50 is None:
            self.DV50 = np.zeros_like(self.c)
        if self.DV90 is None:
            self.DV90 = np.zeros_like(self.c)
        if self.Temp is None:
            self.Temp = np.zeros_like(self.c)

        SIG = np.zeros_like(self.c)  # Local variable

        # Interpolated temperature at tspan points
        self.Temp = np.interp(self.tspan, self.time_vec, self.temp_vec)

        for i, Ta in enumerate(self.Temp):
            cs_val = self.solubilityConstants[0] * np.exp(Ta * self.solubilityConstants[1])
            SIG[i] = self.c[i] / cs_val - 1
            self.CS[i] = cs_val
            self.DV10[i], self.DV50[i], self.DV90[i] = [
                LXcalculator(n[i], self.channelMeanSizes, x) for x in (10, 50, 90)
            ]

        final_DV10, final_DV50, final_DV90 = self.DV10[-1], self.DV50[-1], self.DV90[-1]
        reward_val = self.reward(final_DV10, final_DV50, final_DV90, chromosome_length)

        if not is_ga_evaluation:
            print(f"Finalizing results...")
            print(f"Time Profile: {self.time_vec}")
            print(f"Temp Profile: {self.temp_vec}")

        return reward_val

    def get_final_dvs(self):
        """
        Return the final DV10, DV50 and DV90 values.
        If dynamics or post-processing have not been run yet, do them first.
        """

        if self.Y is None:
            self.solve_dynamics()

        # if DV arrays not yet computed, do the post-processing once
        if self.DV10 is None:
            n = self.Y[:, :-1]
            self.c = self.Y[:, -1]
            self.Temp = np.interp(self.tspan, self.time_vec, self.temp_vec)

            self.DV10 = np.zeros_like(self.c)
            self.DV50 = np.zeros_like(self.c)
            self.DV90 = np.zeros_like(self.c)

            for i in range(len(self.c)):
                self.DV10[i], self.DV50[i], self.DV90[i] = [
                    LXcalculator(n[i], self.channelMeanSizes, x) for x in (10, 50, 90)
                ]

        return self.DV10[-1], self.DV50[-1], self.DV90[-1]
