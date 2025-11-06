import numpy as np
from scipy.stats import lognorm
from scipy.integrate import solve_ivp
from common.grid_fcns import gridGenerator
from common.modell_fcns import diffEq, LXcalculator


def init_env_constants(env, constants):
    """
    Assigns shared physical and process constants from a constants module to the environment instance.
    """
    env.kV = constants.kV
    env.rhoCryst = constants.rhoCryst
    env.rhoSol = constants.rhoSol
    env.material = constants.MATERIAL
    env.solubilityConstants = constants.SOLUBILITY_CONSTANTS
    env.primaryNucleationConstants = constants.PRIMARY_NUCLEATION_CONSTANTS
    env.growthConstants = constants.GROWTH_CONSTANTS
    env.dissolutionConstants = constants.DISSOLUTION_CONSTANTS
    env.secondaryNucleationConstants = constants.SECONDARY_NUCLEATION_CONSTANTS


def init_env_grid(env, nMesh=501, maxSize=1000, minMaxSizeRatio=3):
    """
    Initializes the grid for the environment instance.
    """
    env.nMesh, env.maxSize, env.minMaxSizeRatio = nMesh, maxSize, minMaxSizeRatio
    env.gridBoundary, env.channelWidth, env.channelMeanSizes = gridGenerator(
        env.nMesh, env.maxSize, env.minMaxSizeRatio
    )


def reset_env(env, initial_temp=50):
    """
    Resets the environment's time, temperature vectors, and step counter.
    """
    env.time_vec = [0]
    env.temp_vec = [initial_temp]
    env.steps_taken = 0
    return env.get_observation()


def solve_env_dynamics(env):
    """
    Solves the dynamic equations for the crystallization process for the environment instance.
    """
    tspan = np.linspace(0, env.time_vec[-1], 1000)
    ci = env.solubilityConstants[0] * np.exp(env.temp_vec[0] * env.solubilityConstants[1])
    csd = [35, 15]
    mu = np.log(csd[0] ** 2 / np.sqrt(csd[0] ** 2 + csd[1] ** 2))
    sig = np.sqrt(np.log(1 + csd[1] ** 2 / csd[0] ** 2))
    initialDistribution = lognorm.pdf(env.channelMeanSizes, sig, scale=np.exp(mu))
    vf = env.kV * np.sum(initialDistribution * env.channelMeanSizes**3 * env.channelWidth) / 1e18
    seedVolFrac = 0.004
    initialDistribution = seedVolFrac / vf * initialDistribution
    sol = solve_ivp(
        diffEq,
        (tspan[0], tspan[-1]),
        np.concatenate((initialDistribution, [ci])),
        method="RK23",
        args=(
            env.time_vec,
            env.temp_vec,
            env.channelWidth,
            env.channelMeanSizes,
            env.solubilityConstants,
            env.primaryNucleationConstants,
            env.growthConstants,
            env.dissolutionConstants,
            env.secondaryNucleationConstants,
            env.material,
        ),
        t_eval=tspan,
    )
    env.Y = sol.y.T


def calculate_env_results(env):
    """
    Calculates SIG, CS, DV10, DV50, DV90, Temp for the environment instance.
    Returns tspan, CS, c, DV10, DV50, DV90, Temp.
    """
    n, c = env.Y[:, :-1], env.Y[:, -1]
    SIG, CS, DV10, DV50, DV90, Temp = [np.zeros_like(c) for _ in range(6)]
    tspan = np.linspace(0, env.time_vec[-1], 1000)
    for i, Ta in enumerate(np.interp(tspan, env.time_vec, env.temp_vec)):
        cs = env.solubilityConstants[0] * np.exp(Ta * env.solubilityConstants[1])
        SIG[i] = c[i] / cs - 1
        CS[i] = cs
        Temp[i] = Ta
        DV10[i] = LXcalculator(n[i], env.channelMeanSizes, 10)
        DV50[i] = LXcalculator(n[i], env.channelMeanSizes, 50)
        DV90[i] = LXcalculator(n[i], env.channelMeanSizes, 90)
    return tspan, CS, c, DV10, DV50, DV90, Temp
