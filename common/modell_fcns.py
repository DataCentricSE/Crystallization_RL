import numpy as np
from numpy import trapezoid as trapz
from scipy.interpolate import PchipInterpolator
import numpy as np


def actualKineticsCalculator(
    sig, growthConstants, dissolutionConstants, primaryNucleationConstants, secondaryNucleationConstants, T, Vc
):
    if sig > 0:
        Bp = (
            primaryNucleationConstants[0]
            * sig ** primaryNucleationConstants[1]
            * np.exp(-primaryNucleationConstants[2] / 8.31 / (T + 273.15))
        )
        Bs = secondaryNucleationConstants[0] * sig ** secondaryNucleationConstants[1] * Vc
        G = (
            growthConstants[0] * sig ** growthConstants[1] * np.exp(-growthConstants[2] / 8.31 / (T + 273.15))
        )  # 100 % EE
        D = 0
    else:
        Bp = 0
        Bs = 0
        G = 0
        D = (
            dissolutionConstants[0]
            * (-sig) ** dissolutionConstants[1]
            * np.exp(-dissolutionConstants[2] / 8.31 / (T + 273.15))
        )

    return Bp, Bs, G, D


def fluxLimiterCalculator(n):
    # Variable initialization
    phi = np.zeros_like(n)

    # Sharpness of the distribution
    for i in range(1, len(n) - 1):
        if abs(n[i + 1] - n[i]) > np.finfo(float).eps:
            thetai = (n[i] - n[i - 1]) / (n[i + 1] - n[i])
        else:
            thetai = 0

        # Van Leer flux limiter
        athetai = abs(thetai)
        phi[i] = (athetai + thetai) / (1 + athetai)

    return phi


def growingFlux(G, B, phi, n, channelWidth, channelMeanSizes):
    # Variable initialization
    dn = np.zeros_like(channelMeanSizes)

    # Flux calculation
    dn[0] = B / channelWidth[0] - G * n[0] / channelWidth[0]

    for i in range(1, len(n) - 1):
        dn[i] = -(1 / channelWidth[i]) * G * (n[i] - n[i - 1]) - 0.5 / channelWidth[i] * G * (
            (n[i + 1] - n[i]) * phi[i] - (n[i] - n[i - 1]) * phi[i - 1]
        )

    dn[-1] = -G * n[-1] / channelWidth[-1]

    return dn


def dissolvingFlux(D, phi, n, channelWidth, channelMeanSizes):
    # Variable initialization
    dn = np.zeros_like(channelMeanSizes)

    # Flux calculation
    dn[0] = -D * n[0] / channelWidth[0]

    for i in range(1, len(n) - 1):
        dn[i] = -(1 / channelWidth[i]) * D * (n[i] - n[i + 1]) + 0.5 / channelWidth[i] * D * (
            (n[i + 1] - n[i]) * phi[i] - (n[i] - n[i - 1]) * phi[i - 1]
        )

    dn[-1] = -D * n[-1] / channelWidth[-1]

    return dn


def diffEq(
    t,
    y,
    tVec,
    Tvec,
    channelWidth,
    channelMeanSizes,
    solubilityConstants,
    primaryNucleationConstants,
    growthConstants,
    dissolutionConstants,
    secondaryNucleationConstants,
    material,
):
    # Actual states
    n = y[:-1]
    c = y[-1]
    # print(t)

    # Actual temperature
    T = np.interp(t, tVec, Tvec)

    # Actual solubility
    cs = solubilityConstants[0] * np.exp(T * solubilityConstants[1])

    # Actual supersaturation
    sig = c / cs - 1

    # Second and third moments
    m3 = -trapz(channelMeanSizes, channelMeanSizes**3 * n)
    m2 = -trapz(channelMeanSizes, channelMeanSizes**2 * n)

    # Crystal volume fractions within the suspension
    Vc = material["kV"] * m3 * 1e-18

    # Actual kinetics
    Bp, Bs, G, D = actualKineticsCalculator(
        sig, growthConstants, dissolutionConstants, primaryNucleationConstants, secondaryNucleationConstants, T, Vc
    )

    # Flux limiter function
    phi = fluxLimiterCalculator(n)

    # FVM
    if sig >= 0:
        dn = growingFlux(G, Bp + Bs, phi, n, channelWidth, channelMeanSizes)
        dc = -material["kV"] * material["rhoCryst"] * (3 * G * m2) * 1e-21
    else:
        dn = dissolvingFlux(D, phi, n, channelWidth, channelMeanSizes)
        dc = material["kV"] * material["rhoCryst"] * (3 * D * m2) * 1e-21
    dydt = np.concatenate((dn, [dc]))

    return dydt


def volumebased1D(CSD, fdh, h=1):
    """
    Calculates volume-based CSDv corresponding to CSD

    Parameters:
        CSD: array_like
            Number-based number density function
        fdh: array_like
            Grid cell sizes
        h: float, optional
            Grid width

    Returns:
        CSDv: array_like
            Volume-based number density function
    """
    CSD = CSD * h
    CSDv = CSD * fdh**3
    S = np.sum(CSDv)
    if S > 0:
        CSDv = CSDv / S
    return CSDv


def cumulative1D(CSD):
    """
    Calculates cumulative CSDc corresponding to CSD

    Parameters:
        CSD: array_like
            Number-based number density function

    Returns:
        CSDc: array_like
            Number-based cumulative distribution function
    """
    CSDc = np.zeros_like(CSD)
    CSDc[0] = CSD[0]
    for i in range(1, len(CSD)):
        CSDc[i] = CSDc[i - 1] + CSD[i]
    return CSDc


def LXcalculator(CSD, fdh, V):
    # Calculate interpolated CSD
    fdhnew = np.linspace(fdh[0], fdh[-1], 10000)
    pchip_interp = PchipInterpolator(fdh, CSD)
    CSD_interp = pchip_interp(fdhnew)

    #    CSD_interp = interp1d(fdh, CSD, kind='pchip')(fdhnew)

    # Calculate grid cell sizes
    fdh = fdhnew
    h = np.diff(fdh)
    h = np.concatenate(([h[0]], h))

    # Correct CSD with the cell size
    CSD_corr = CSD_interp * h

    # Calculate volume-based CSD
    CSDv = volumebased1D(CSD_corr, fdhnew)

    # Calculate volume-based cumulative distribution
    CSDcv = cumulative1D(CSDv)

    # Find the critical size
    V = V / 100
    nr = np.where(CSDcv < V)[0]

    if len(nr) == 0:
        nr = len(fdhnew)
    else:
        nr = nr[-1]

    if nr == len(fdhnew):
        FL = 0
    else:
        FL = fdhnew[nr]

    return FL
