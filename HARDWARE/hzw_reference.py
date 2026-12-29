"""Single-robot HZW residual controller, ported from training revision bb706e7.

Inputs are measured in the training line frame. Outputs are two model-relative
joint targets for the next 20 ms cycle. This module owns no hardware.
"""

import math

import numpy as np

from hzw_observation import STEP_S


TICK_RAD = 2 * np.pi / 4096
PHASE_OFFSET = 0.215 * np.pi * 2 / 19
RESIDUAL_SCALE = 0.022
NEUTRAL_JOINTS = np.array([
    0, 0.0375366, -0.39205173,
    0.82383649, -0.43178477, -0.0375366,
    0, -0.03750324, -0.39205689,
    0.82384691, -0.43179002, 0.03750324,
])
COEFFICIENTS = np.array([
    0.7000172659531938, 0.06556283272740988, 0.3544897002717705,
    0.16525627389601277, 0.12828415195675835, 0.10170261560923344,
    -0.006142863634922939, -0.10533563354753568, 0.08055893219185711,
    -0.008081392759339027, -0.0005786324332071764, -0.001987030154565988,
    -0.020235561305021858, 0.00016006944551140868, -0.0017778350853588276,
    0.003563291305567931, 0.009840602343865608, 0.05989688710710903,
    -0.022914772960529545, 0.11788370056822899, -0.013901278489931968,
    0.0025384621566633724, 0.02832532171894795, 0.000288624987382425,
])
CORRECTION = np.array([
    0.003930923128170464, -0.003996473147074178, -0.0017919988666690086,
    0.0027383486436143387, -0.00017423899430187205, -0.0006128755597903959,
    -0.002100267964619013, -0.0019187048670323554, -0.0007188535720229706,
    -0.0010465889611045332, -0.001421089447354659, -0.00400670035665035,
    0.00025170477569527163, -0.0012608979858952027, 0.0046251918799352565,
    0.00425120561333399, 0.004747500993437771, 0.0038621843536003056,
    -0.0024181986181382575, 0.001775020893278518,
])
LOW_COUNTS = np.array([
    -137, -22, -511,
    0, -318, -341,
    -170, -341, -511,
    0, -318, -341,
])
HIGH_COUNTS = np.array([
    170, 341, 511,
    1024, 341, 341,
    137, 22, 511,
    1024, 341, 341,
])
PERIOD_S = COEFFICIENTS[0]
NEUTRAL_COUNTS = np.rint(NEUTRAL_JOINTS / TICK_RAD)


def _limit_counts(target, previous):
    rounded = np.clip(np.rint(target), LOW_COUNTS, HIGH_COUNTS)
    delta = rounded - previous
    return previous + np.where(np.abs(delta) <= 2, 0, np.clip(delta, -12, 12))


def _periodic_reference(phase, ramp, orientation):
    p = COEFFICIENTS
    roll, pitch, yaw, wx, wy = orientation
    sn, cs = math.sin(phase), math.cos(phase)
    target = np.empty(12)
    for leg, side in enumerate((1, -1)):
        i = 6 * leg
        swing = max(0., side * sn)
        lift = p[3] * swing + p[10] * sn * side
        move = side * p[4] * cs
        target[i] = ramp * (side * (p[13] * sn + p[14] * cs) + p[21]) - yaw * .18
        target[i + 1] = (ramp * (p[1] * math.sin(phase + p[2]) + p[9] + side * p[22])
                         + p[17] * roll + p[18] * wx)
        target[i + 2] = ramp * (p[6] + move - .60 * lift + p[11] * side * sn + p[15] * side)
        target[i + 3] = ramp * (p[7] + lift + p[16] * side * cs + p[23] * side)
        target[i + 4] = ramp * (p[8] - side * p[5] * cs - .40 * lift) - p[19] * pitch - p[20] * wy
        target[i + 5] = ramp * (-p[1] * sn + p[12] * cs - p[9]) - p[17] * roll - p[18] * wx
    return target


def _apply_trim(target, phase, ramp):
    tune = CORRECTION
    sn, cs = math.sin(phase), math.cos(phase)
    for leg, side in enumerate((1, -1)):
        i = 6 * leg
        target[i + 1] += ramp * (
            tune[0] + side * tune[1] + sn * tune[2] + cs * tune[3]
            + side * sn * tune[4] + side * cs * tune[5]
            + tune[6] * math.sin(2 * phase) + tune[7] * math.cos(2 * phase)
        )
        target[i + 5] += ramp * (
            -tune[0] + tune[8] + side * tune[9] + sn * tune[10] + cs * tune[11]
            + side * sn * tune[12] + side * cs * tune[13]
        )
        target[i + 2] += ramp * (side * cs * tune[14] + side * sn * tune[15])
        target[i + 4] += ramp * (side * cs * tune[16] + side * sn * tune[17])
        target[i + 3] += ramp * (max(0., side * sn) * tune[18] + side * cs * tune[19])


class HzwReference:
    def __init__(self):
        self.last_step = -1
        self.counts = NEUTRAL_COUNTS.copy()
        self.orientation = np.zeros(5)
        self.residual = np.zeros(12)
        self.line = np.zeros(2)
        self.loads = np.zeros(2)

    def step(self, step, pelvis_quaternion, body_gyro, lateral_m, hip_load_nm, action):
        """Return the 10 ms and 20 ms targets for the current observation."""
        if step < 0 or int(step) != step or (step != 0 and step != self.last_step + 1):
            raise ValueError('HZW policy steps must be sequential and begin at zero.')

        quaternion, gyro, loads, residual = (
            np.asarray(values, dtype=np.float64)
            for values in (pelvis_quaternion, body_gyro, hip_load_nm, action)
        )
        if (quaternion.shape, gyro.shape, loads.shape, residual.shape) != ((4,), (3,), (2,), (12,)):
            raise ValueError('HZW needs orientation, three gyro axes, two hip loads, and 12 actions.')
        if not np.isclose(quaternion @ quaternion, 1., atol=1e-3):
            raise ValueError('HZW needs a normalized pelvis orientation.')
        if lateral_m is None or not math.isfinite(lateral_m) or not all(
            np.isfinite(values).all() for values in (gyro, loads, residual)
        ):
            raise ValueError('HZW needs finite lateral position, gyro, hip load, and residual measurements.')

        if step == 0:
            self.counts[:] = NEUTRAL_COUNTS
            self.orientation.fill(0.)
            self.residual.fill(0.)
            self.line.fill(0.)
            self.loads.fill(0.)

        w, x, y, z = quaternion
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(np.clip(2 * (w * y - z * x), -1., 1.))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.orientation = .8 * self.orientation + .2 * np.array([roll, pitch, yaw, gyro[0], gyro[1]])
        self.residual = .75 * self.residual + .25 * np.tanh(residual)
        self.line[0] = .94 * self.line[0] + .06 * lateral_m
        self.line[1] = .92 * self.line[1] + .08 * yaw

        elapsed = step * STEP_S
        phase = elapsed * 2 * math.pi / PERIOD_S + PHASE_OFFSET
        ramp = min(1., step / 23)
        target = _periodic_reference(phase, min(1., elapsed / .46), self.orientation)
        target += ramp * RESIDUAL_SCALE * self.residual

        lateral, heading = self.line
        delta = ramp * np.clip(.6 * lateral + .17 * heading, -.030, .030) * math.cos(phase)
        target[[2, 8]] += delta
        target[[4, 10]] -= delta
        target[[1, 7]] += ramp * (.006 - .0026 * self.loads)
        target[[5, 11]] -= ramp * .006
        self.loads = .55 * self.loads + .45 * loads
        _apply_trim(target, phase, ramp)

        goal = (NEUTRAL_JOINTS + target) / TICK_RAD
        first = _limit_counts((self.counts + goal) * .5, self.counts)
        second = _limit_counts(goal, first)
        self.counts = second
        self.last_step = step
        return np.stack((first, second)) * TICK_RAD
