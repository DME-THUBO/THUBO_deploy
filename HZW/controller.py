"""CPU implementation of the bounded HZW periodic controller, shared by train and play."""

import math

import numpy as np
from . import njit

from .parameters import CORRECTION, high, low, q0
from .parameters import PERIOD_COEFFICIENTS as p

tick = 2 * np.pi / 4096
phase = 0.215 * np.pi * 2 / 19
NOMINAL = np.rint(q0[7:] / tick)
SCALE = 0.022


@njit(cache=True)
def act(p, t, phase, obs):
    # Oscillator plus state-feedback policy evaluated at 50 Hz.
    a = np.empty(12)
    ramp = min(1.0, t / 0.46)
    u = t * 2 * math.pi / p[0] + phase
    sn = math.sin(u)
    cs = math.cos(u)
    roll, pitch, yaw, wx, wy = obs
    for j in range(2):
        s = 1 - 2 * j
        i = j * 6
        swing = max(0.0, s * sn)
        lift = p[3] * swing + p[10] * sn * s
        move = s * p[4] * cs
        a[i] = ramp * (s * (p[13] * sn + p[14] * cs) + p[21]) - yaw * 0.18
        a[i + 1] = (
            ramp * (p[1] * math.sin(u + p[2]) + p[9] + s * p[22])
            + p[17] * roll
            + p[18] * wx
        )
        a[i + 2] = ramp * (p[6] + move - 0.60 * lift + p[11] * s * sn + p[15] * s)
        a[i + 3] = ramp * (p[7] + lift + p[16] * s * cs + p[23] * s)
        a[i + 4] = (
            ramp * (p[8] - s * p[5] * cs - 0.40 * lift) - p[19] * pitch - p[20] * wy
        )
        a[i + 5] = ramp * (-p[1] * sn + p[12] * cs - p[9]) - p[17] * roll - p[18] * wx
    return a


@njit(cache=True)
def filtercmd(goal, prev, L, H):
    cc = np.empty(12)
    for j in range(12):
        x = min(H[j], max(L[j], round(goal[j])))
        cc[j] = (
            prev[j]
            if abs(x - prev[j]) <= 2
            else min(prev[j] + 12, max(prev[j] - 12, x))
        )
    return cc


@njit(cache=True)
def command(q, v, t, prev, filt, residual, memory, state, load, feedback, tuning):
    n = len(t)
    result = np.empty((n, 2, 12))
    for i in range(n):
        w, x, y, z = q[i, 3:7]
        obs = np.array(
            [
                np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                np.arcsin(min(1.0, max(-1.0, 2 * (w * y - z * x)))),
                np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
                v[i, 3],
                v[i, 4],
            ]
        )
        if t[i] == 0:
            state[i] = 0.0
            prev[i] = NOMINAL
            filt[i] = 0.0
            memory[i] = 0.0
        filt[i] = 0.8 * filt[i] + 0.2 * obs
        memory[i] = 0.75 * memory[i] + 0.25 * np.tanh(residual[i])
        ramp = min(1.0, t[i] / 23)
        raw = act(p, t[i] * 0.02, phase, filt[i]) + ramp * SCALE * memory[i]
        if feedback:
            state[i, 0] = 0.94 * state[i, 0] + 0.06 * (q[i, 1] - q0[1])
            state[i, 1] = 0.92 * state[i, 1] + 0.08 * obs[2]
            delta = (
                ramp
                * min(0.030, max(-0.030, 0.6 * state[i, 0] + 0.17 * state[i, 1]))
                * math.cos(t[i] * 0.02 * 2 * math.pi / p[0] + phase)
            )
            for j in range(2):
                raw[6 * j + 2] += delta
                raw[6 * j + 4] -= delta
                bias = 0.006
                raw[6 * j + 1] += ramp * (bias - 0.0026 * state[i, 2 + j])
                raw[6 * j + 5] -= ramp * bias
                state[i, 2 + j] = 0.55 * state[i, 2 + j] + 0.45 * load[i, j]
        u = t[i] * 0.02 * 2 * math.pi / p[0] + phase
        sn, cs = math.sin(u), math.cos(u)
        for j in range(2):
            s = 1 - 2 * j
            k = j * 6
            raw[k + 1] += ramp * (
                tuning[0]
                + s * tuning[1]
                + sn * tuning[2]
                + cs * tuning[3]
                + s * sn * tuning[4]
                + s * cs * tuning[5]
                + tuning[6] * math.sin(2 * u)
                + tuning[7] * math.cos(2 * u)
            )
            raw[k + 5] += ramp * (
                -tuning[0]
                + tuning[8]
                + s * tuning[9]
                + sn * tuning[10]
                + cs * tuning[11]
                + s * sn * tuning[12]
                + s * cs * tuning[13]
            )
            raw[k + 2] += ramp * (s * cs * tuning[14] + s * sn * tuning[15])
            raw[k + 4] += ramp * (s * cs * tuning[16] + s * sn * tuning[17])
            raw[k + 3] += ramp * (max(0.0, s * sn) * tuning[18] + s * cs * tuning[19])
        target = (q0[7:] + raw) / tick
        first = filtercmd((prev[i] + target) * 0.5, prev[i], low, high)
        last = filtercmd(target, first, low, high)
        result[i, 0] = first * tick
        result[i, 1] = last * tick
        prev[i] = last
    return result


class Driver:
    def __init__(self, n, tuning=None):
        self.tuning = CORRECTION if tuning is None else tuning
        self.state = np.zeros((n, 4))
        self.previous = np.tile(NOMINAL, (n, 1))
        self.filt = np.zeros((n, 5))
        self.memory = np.zeros((n, 12))

    def step(self, q, v, t, u, load, feedback=True):
        return command(
            q,
            v,
            t,
            self.previous,
            self.filt,
            u,
            self.memory,
            self.state,
            load,
            feedback,
            self.tuning,
        )
