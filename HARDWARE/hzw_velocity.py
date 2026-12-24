"""Single-I35 NumPy port of THUBO_rl_mjlab afa4b955, velocity_command.

Both vx_0p3 actors use the same gait and quantization. The woIMU variant
disables base feedback. Outputs are model-relative angles, before hardware
calibration, servo speed control or any decision to transmit a command.
"""

import math

import numpy as np


STEP_S = 0.02
PERIOD_S = 0.60
SWING_RATIO = 0.44
VELOCITY_RANGE = (0.10, 0.30)
ROOT_HEIGHT_RANGE = (0.398, 0.402)
TICK_RAD = 2 * math.pi / 4096

# I35 mjcf/THUBO.xml: thigh, shank, hip roll Z, fixed drop, sole Z and half-thickness.
GEOMETRY = (0.1, 0.1, 0.0, 0.15, -0.058, 0.001)
NEUTRAL_JOINTS = np.array([
    0., 0.03753660, -0.39205173, 0.82383649, -0.43178477, -0.03753660,
    0., -0.03750324, -0.39205689, 0.82384691, -0.43179002, 0.03750324,
])
NEUTRAL_COUNTS = np.rint(NEUTRAL_JOINTS / TICK_RAD)
LOW_COUNTS = np.array([-137, -22, -511, 0, -318, -341, -170, -341, -511, 0, -318, -341])
HIGH_COUNTS = np.array([170, 341, 511, 1024, 341, 341, 137, 22, 511, 1024, 341, 341])


def velocity_root_height(speed):
    lo, hi = VELOCITY_RANGE
    lower, upper = ROOT_HEIGHT_RANGE
    fraction = min(1., max(0., (speed - lo) / (hi - lo)))
    return lower + fraction * (upper - lower)


def gait_reference(speed, phase):
    """Periodic two-link IK in training joint order, left leg first."""
    a, b, roll_z, fixed_drop, sole_z, sole_half = GEOMETRY
    h = velocity_root_height(speed)
    angle = 2 * math.pi * phase
    lateral = -0.03 * math.sin(angle) / (1 + h * (2 * math.pi / PERIOD_S)**2 / 9.81)
    h -= 0.004 * math.cos(2 * angle)
    reference = np.zeros(12)
    stance_ratio = 1.0 - SWING_RATIO
    for leg in range(2):
        offset = leg * 6
        foot_phase = (phase + 0.5 * leg) % 1.0
        stance_phase = (foot_phase - SWING_RATIO) % 1.0
        u = max(0., (stance_phase - stance_ratio) / SWING_RATIO)
        advance = u**3 * (10 - 15 * u + 6 * u**2)
        dx = speed * PERIOD_S * (0.5 * stance_ratio - stance_phase + advance)
        lift = 0.006 * math.sin(math.pi * u)**2
        down = h + roll_z + sole_z - sole_half - lift
        roll = math.atan2(-lateral, down)
        dz = math.hypot(lateral, down) - fixed_drop
        cosine = (dx**2 + dz**2 - a*a - b*b) / (2 * a * b)
        knee = math.acos(min(1., max(-1., cosine)))
        hip = math.atan2(-dx, dz) - math.atan2(b * math.sin(knee), a + b * math.cos(knee))
        reference[offset+1:offset+6] = (roll, hip, knee, -hip - knee, -roll)
    return reference


def _filtered_counts(goal, previous):
    # This revision keeps a two-tick deadband. Servo speed is separate.
    rounded = np.clip(np.rint(goal), LOW_COUNTS, HIGH_COUNTS)
    return np.where(np.abs(rounded - previous) <= 2, previous, rounded)


def _vector(value, size, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f'Expected {size} finite values for {name}')
    return value


class VelocityDriver:
    """Advance once per 20 ms policy frame. Step zero resets episode state."""

    def __init__(self):
        self.previous = NEUTRAL_COUNTS.copy()
        self.memory = np.zeros(12)
        self.blend = 0.
        self.speed = 0.
        self.last_step = -1

    def step(self, step, quat, gyro, action, speed, feedback=True):
        """Return (2, 12) target radians for 10 ms and 20 ms, given WXYZ and rad/s."""
        if not math.isfinite(step) or int(step) != step or step < 0 or step not in (0, self.last_step + 1):
            raise ValueError('Velocity steps must start at zero and be sequential')
        if not math.isfinite(speed):
            raise ValueError('Expected a finite forward speed')
        speed = float(speed)
        action = _vector(action, 12, 'action')
        if feedback:
            orientation = _vector(quat, 4, 'quaternion')
            if not np.isclose(orientation @ orientation, 1., atol=1e-3):
                raise ValueError('Expected a normalized WXYZ quaternion')
            w, x, y, z = orientation
            wx, wy, _ = _vector(gyro, 3, 'gyro')

        if step == 0:
            self.previous[:] = NEUTRAL_COUNTS
            self.memory.fill(0.)
            self.blend = self.speed = 0.
        if speed >= VELOCITY_RANGE[0] - 1e-6:
            self.blend = min(1., self.blend + 0.025)
            if self.speed == 0.:
                self.speed = speed
            self.speed += 0.12 * (speed - self.speed)
        else:
            self.blend = max(0., self.blend - 0.025)

        phase = (int(step) * STEP_S / PERIOD_S) % 1.0
        reference = gait_reference(self.speed, phase)
        target = NEUTRAL_JOINTS + self.blend * (reference - NEUTRAL_JOINTS)
        self.memory = 0.6 * self.memory + 0.4 * np.tanh(action)
        target += (0.06 + 0.19 * self.blend) * self.memory
        if feedback:
            roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
            pitch = math.asin(min(1., max(-1., 2 * (w*y - z*x))))
            for leg in range(2):
                offset = leg * 6
                foot_phase = (phase + 0.5 * leg) % 1.0
                support = 1.0 if foot_phase >= SWING_RATIO else 1.0 - self.blend
                target[offset + 1] += min(0.08, max(-0.08, 0.25 * roll))
                target[offset + 4] += support * min(0.10, max(-0.10, 0.25 * pitch + 0.05 * wy))
                target[offset + 5] += support * min(0.10, max(-0.10, 0.05 * wx))

        counts = target / TICK_RAD
        first = _filtered_counts((self.previous + counts) * 0.5, self.previous)
        self.previous = _filtered_counts(counts, first)
        self.last_step = int(step)
        return np.stack((first, self.previous)) * TICK_RAD
