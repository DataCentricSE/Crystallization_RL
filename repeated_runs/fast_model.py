"""Fast version of the process model: the finite-volume model of common/modell_fcns.py compiled with Numba.

The CSD percentiles are evaluated at the end of the batch only, because the reward uses nothing else.
check() compares it with the original model; repeat_runs.py verify does the same for all reported temperature profiles.
"""
import os, random, sys, time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # the networks are small, the simulation runs on the CPU
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.stats import lognorm


def grid(nMesh, maxSize, ratio):
    """common.grid_fcns.gridGenerator with explicit scalars (the original fails on recent NumPy versions)"""
    A = np.array([[nMesh, np.sum(np.arange(nMesh))], [ratio - 1, -(nMesh - 1)]])
    s = np.linalg.solve(A, np.array([[maxSize], [0]]))
    h, dH = float(s[0, 0]), float(s[1, 0])
    b = np.zeros(nMesh)
    for i in range(1, nMesh):
        b[i] = b[i - 1] + h + (i - 1) * dH
    w = np.diff(b)
    return b, w, b[1:] - w / 2


import common.grid_fcns as _GF
_GF.gridGenerator = grid
import common.constants as K
import common.modell_fcns as M

_, CW, L = grid(501, 1000, 3)
TARGET = np.array([65.0, 85.0, 115.0])  # Dv10, Dv50, Dv90 in um
PARAMETERS = dict(
    kb=K.PRIMARY_NUCLEATION_CONSTANTS[0], p=K.PRIMARY_NUCLEATION_CONSTANTS[1], Eb=K.PRIMARY_NUCLEATION_CONSTANTS[2],
    ks=K.SECONDARY_NUCLEATION_CONSTANTS[0], s=K.SECONDARY_NUCLEATION_CONSTANTS[1],
    kg=K.GROWTH_CONSTANTS[0], g=K.GROWTH_CONSTANTS[1], Eg=K.GROWTH_CONSTANTS[2],
    kd=K.DISSOLUTION_CONSTANTS[0], d=K.DISSOLUTION_CONSTANTS[1], Ed=K.DISSOLUTION_CONSTANTS[2],
    a0=K.SOLUBILITY_CONSTANTS[0], a1=K.SOLUBILITY_CONSTANTS[1])
PAR = tuple(float(PARAMETERS[k]) for k in ("kb", "p", "Eb", "ks", "s", "kg", "g", "Eg", "kd", "d", "Ed", "a0", "a1"))
SEED_LOADING = 0.004  # volume fraction


@njit
def rhs(t, y, tv, Tv, cw, L, par):
    kb, p, Eb, ks, s, kg, g, Eg, kd, d, Ed, a0, a1 = par
    N = len(L); n = y[:N]; c = y[N]
    T = np.interp(t, tv, Tv); sig = c / (a0 * np.exp(a1 * T)) - 1
    m2 = 0.0; m3 = 0.0
    for i in range(N - 1):  # same quadrature as in common/modell_fcns.py: m_k = -trapz(L, x=L^k n)
        w = (L[i] + L[i + 1]) / 2
        m3 -= (L[i + 1] ** 3 * n[i + 1] - L[i] ** 3 * n[i]) * w
        m2 -= (L[i + 1] ** 2 * n[i + 1] - L[i] ** 2 * n[i]) * w
    Vc = 1.85 * m3 * 1e-18
    phi = np.zeros(N)
    for i in range(1, N - 1):
        den = n[i + 1] - n[i]
        th = (n[i] - n[i - 1]) / den if abs(den) > 2.220446049250313e-16 else 0.0
        phi[i] = (abs(th) + th) / (1 + abs(th))
    dy = np.zeros(N + 1); RT = 8.31 * (T + 273.15)
    if sig > 0:
        B = kb * sig ** p * np.exp(-Eb / RT) + ks * sig ** s * Vc
        G = kg * sig ** g * np.exp(-Eg / RT)
        dy[0] = B / cw[0] - G * n[0] / cw[0]
        for i in range(1, N - 1):
            dy[i] = -G / cw[i] * (n[i] - n[i - 1]) - 0.5 / cw[i] * G * (
                (n[i + 1] - n[i]) * phi[i] - (n[i] - n[i - 1]) * phi[i - 1])
        dy[N - 1] = -G * n[N - 1] / cw[N - 1]
        dy[N] = -1.85 * 1350 * 3 * G * m2 * 1e-21
    elif sig < 0:
        D = kd * (-sig) ** d * np.exp(-Ed / RT)
        dy[0] = -D * n[0] / cw[0]
        for i in range(1, N - 1):
            dy[i] = -D / cw[i] * (n[i] - n[i + 1]) + 0.5 / cw[i] * D * (
                (n[i + 1] - n[i]) * phi[i] - (n[i] - n[i - 1]) * phi[i - 1])
        dy[N - 1] = -D * n[N - 1] / cw[N - 1]
        dy[N] = 1.85 * 1350 * 3 * D * m2 * 1e-21
    return dy


def initial_state(T0):
    mu = np.log(35 ** 2 / np.sqrt(35 ** 2 + 15 ** 2)); sg = np.sqrt(np.log(1 + 15 ** 2 / 35 ** 2))
    f = lognorm.pdf(L, sg, scale=np.exp(mu))
    f = f * SEED_LOADING / (1.85 * np.sum(f * L ** 3 * CW) / 1e18)
    return np.r_[f, K.SOLUBILITY_CONSTANTS[0] * np.exp(T0 * K.SOLUBILITY_CONSTANTS[1])]


_cache = {}


def start_clock():
    """compile the model, then start with an empty cache, so that the seeds do not speed each other up"""
    simulate([0.0, 60.0], [50.0, 49.0]); _cache.clear()
    return time.perf_counter()


def simulate(tv, Tv):
    """final Dv10, Dv50, Dv90 for a complete piecewise-linear temperature profile"""
    key = (tuple(tv), tuple(Tv))
    if key in _cache:
        return _cache[key]
    tv, Tv = np.array(tv, float), np.array(Tv, float)
    sol = solve_ivp(rhs, (0, tv[-1]), initial_state(Tv[0]), method="RK23", t_eval=[tv[-1]],
                    args=(tv, Tv, CW, L, PAR))
    D = [float(M.LXcalculator(sol.y[:-1, -1], L, q)) for q in (10, 50, 90)]
    _cache[key] = D
    return D


def fast_solve(self):
    self.D = simulate(self.time_vec, self.temp_vec)


def simulate_original(tv, Tv):
    """final Dv10, Dv50, Dv90 with the original model (common/modell_fcns.py)"""
    s = solve_ivp(M.diffEq, (0, tv[-1]), initial_state(Tv[0]), method="RK23", t_eval=[tv[-1]],
                  args=(tv, Tv, CW, L, K.SOLUBILITY_CONSTANTS, K.PRIMARY_NUCLEATION_CONSTANTS, K.GROWTH_CONSTANTS,
                        K.DISSOLUTION_CONSTANTS, K.SECONDARY_NUCLEATION_CONSTANTS, K.MATERIAL))
    return [float(M.LXcalculator(s.y[:-1, -1], L, q)) for q in (10, 50, 90)]


def check():
    """five random temperature profiles with the original and the fast model"""
    rng = random.Random(7); same = 0
    TV = list(range(20, 51, 5)); DV = [x * 60 for x in (30, 45, 60, 75, 90, 105, 120)]
    for _ in range(5):
        tv, Tv = [0.0], [50.0]
        while tv[-1] < 9000:
            a = rng.randrange(49); tv.append(min(tv[-1] + DV[a // 7], 9000.0)); Tv.append(float(TV[a % 7]))
        tv += [10800.0, 18000.0]; Tv += [20.0, 20.0]
        a = np.array(simulate_original(tv, Tv)); b = np.array(simulate(tv, Tv))
        same += np.allclose(a, b, atol=0.15); print("original", a.round(2), " fast", b.round(2))
    print(f"agreement within 0.15 um: {same}/5")
