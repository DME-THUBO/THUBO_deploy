"""Short-horizon I35 lateral odometry for the 50 Hz vx_0p3 actor.

Encoder and mounted BNO085 data cannot detect suspension, common foot slip
or translation in flight. Use only after independently confirming support on
level, high-traction ground. The estimator has no absolute position fix.
"""

import math
from numbers import Integral, Real

import numpy as np

import safety_switches as switches
from hzw_velocity import PERIOD_S, STEP_S, SWING_RATIO, VELOCITY_RANGE


# PHH thubo_i35.xml, metres. The sole point is the bottom face centre of
# the collision box, 20 mm forward of the named sole site.
_HALF_LENGTH = .080
_HALF_WIDTH = .044
_STEPS = round(PERIOD_S / STEP_S)


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((1., 0., 0.), (0., c, -s), (0., s, c)))


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, 0., s), (0., 1., 0.), (-s, 0., c)))


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)))


def _sole_frames(q, quat):
    """Bottom centres relative to pelvis origin and rotations, in line axes."""
    w, x, y, z = quat
    base = np.array((
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    ))
    centres = np.empty((2, 3))
    rotations = np.empty((2, 3, 3))
    for i, side in enumerate((1, -1)):
        yaw, roll, hip, knee, ankle, bank = q[6*i:6*i+6]
        # Hip yaw and roll are vertically aligned. The yaw rotation leaves
        # their (+43, -43) mm vertical offsets exactly cancelling.
        pos = base @ (-.050, side*.055, 0.)
        frame = base @ _rz(yaw) @ _rx(roll)
        pos -= .075 * frame[:, 2]
        for angle, length in ((hip, .100), (knee, .100), (ankle, .075)):
            frame = frame @ _ry(angle)
            pos -= length * frame[:, 2]
        rotations[i] = frame @ _rx(bank)
        centres[i] = pos + rotations[i] @ (.020, 0., -.059)
    return centres, rotations


class StanceOdometry:
    """One estimate per walk, starting at step zero in double support.

    A failed measurement invalidates this run. Construct a fresh instance
    only after re-establishing the starting pose, heading and ground contact.
    Thresholds are plausibility screens, not contact or slip measurements.
    """

    def __init__(self, *, ground_confirmed=False):
        self.ground_confirmed = ground_confirmed is True
        self._next = 0
        self._lateral = 0.
        self._previous = None

    def update(self, q, quat, step, speed):
        """Return estimated metres left of the initial line.

        q is 12 model radians, left leg first. quat is WXYZ for the pelvis
        in the initial heading frame. speed is the command in m/s, used for
        phase selection only, never integrated as a measurement.
        """
        if not self.ground_confirmed:
            raise ValueError('Stance odometry requires confirmed ground support.')
        expected = self._next
        self._next = None  # fail closed on rejected frames, including malformed data
        if isinstance(step, bool) or not isinstance(step, Integral) or step != expected:
            raise ValueError('Odometry requires consecutive 50 Hz samples from step zero.')
        low, high = VELOCITY_RANGE
        if (isinstance(speed, bool) or not isinstance(speed, Real)
                or not (speed == 0 or low - 1e-6 <= speed <= high + 1e-6)):
            raise ValueError('Expected a stand or vx_0p3 command.')
        q = np.asarray(q, dtype=float)
        quat = np.asarray(quat, dtype=float)
        if q.shape != (12,) or not np.isfinite(q).all() or np.max(np.abs(q)) > 2.:
            raise ValueError('Invalid I35 joint angles.')
        if (quat.shape != (4,) or not np.isfinite(quat).all()
                or abs(quat @ quat - 1.) > 1e-3):
            raise ValueError('Expected a normalized WXYZ quaternion.')
        centres, frames = _sole_frames(q, quat / np.linalg.norm(quat))
        # Account for a tilted rectangular sole touching at an edge.
        lowest = (centres[:, 2] - _HALF_LENGTH * np.abs(frames[:, 2, 0])
                  - _HALF_WIDTH * np.abs(frames[:, 2, 1]))
        if not .30 <= -min(lowest) <= .44:
            raise ValueError('Implausible pelvis height for ground support.')
        # Four mm exceeds several encoder ticks at full leg extension but is
        # below the velocity reference's 6 mm swing peak. CHECK_STANCE_HEIGHT_DIFF
        # = False bypasses this height criterion independently of sole tilt.
        if switches.CHECK_STANCE_HEIGHT_DIFF:
            level = lowest - min(lowest) <= .004
        else:
            level = np.ones(2, dtype=bool)
        possible = level & (frames[:, 2, 2] >= math.cos(.35))
        if self._previous is None:
            start_possible = possible if switches.CHECK_STANCE_START_SOLE_TILT else level
            if not start_possible.all():
                raise ValueError('Start with both soles level on the ground.')
        else:
            old, previous_frames, previous_possible = self._previous
            # Use only a foot that could be in contact across BOTH frames.
            # At a support transfer, no position is accumulated for the swing.
            common = previous_possible & possible
            if not common.any():
                raise ValueError('No continuous stance across this interval.')
            # A loaded sole can pivot about a corner. Track the same material
            # point at both ends of the interval. Blend towards the centre
            # for nearly level feet (slope below 0.01, about 0.6 degrees).
            slope = (previous_frames[:, 2, :2] + frames[:, 2, :2]) * .5
            pivot = np.clip(-slope / .01, -1., 1.) * (_HALF_LENGTH, _HALF_WIDTH)
            delta = old[:, 1] - centres[:, 1]
            delta += ((previous_frames[:, 1, :2] - frames[:, 1, :2]) * pivot).sum(axis=1)
            # Training vx_0p3: 0.60 s / 30 samples, left swings first for
            # 44% of a cycle. Touchdown within an interval doesn't mean we
            # can average its swing motion into the standing-foot estimate.
            phase = ((int(step) - 1) % _STEPS) / _STEPS
            swing = 0 if phase < .5 else 1
            swing_phase = phase % .5
            if speed and swing_phase < SWING_RATIO and common[1-swing]:
                dy = delta[1-swing]
            else:
                if speed and .08 < swing_phase < SWING_RATIO - .08:
                    raise ValueError('Observed stance disagrees with gait phase.')
                if common.all() and abs(delta[0] - delta[1]) > .008:
                    raise ValueError('Double support lateral estimates disagree.')
                dy = float(delta[common].mean())
            if abs(dy) > .016 or abs(self._lateral + dy) > .15:
                raise ValueError('Lateral step or offset outside odometry envelope.')
            self._lateral += float(dy)
        self._previous = centres, frames, possible
        self._next = int(step) + 1
        return self._lateral
