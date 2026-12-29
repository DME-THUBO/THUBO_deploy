"""Build the HZW actor observation from calibrated measurements in its line frame."""

import math

import numpy as np


STEP_S = .02
FORWARD_COMMAND = (.14, 0., 0.)


class HzwObservation:
    def __init__(self, neutral_joints, period):
        self.neutral_joints = np.asarray(neutral_joints, dtype=np.float32)
        self.period = np.float32(period)
        if self.neutral_joints.shape != (12,) or not np.isfinite(self.neutral_joints).all():
            raise ValueError('HZW needs 12 finite training joint offsets.')
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError('HZW needs a positive gait period.')

    def build(self, joint_position, joint_velocity, body_gyro, pelvis_quaternion,
              lateral_m, last_action, step, *, command=FORWARD_COMMAND):
        """Use WXYZ orientation and lateral position relative to the start line."""
        joints, velocity, gyro, action = (
            np.asarray(values, dtype=np.float32)
            for values in (joint_position, joint_velocity, body_gyro, last_action)
        )
        if (joints.shape, velocity.shape, gyro.shape, action.shape) != ((12,), (12,), (3,), (12,)):
            raise ValueError('HZW needs 12 joint positions, 12 joint velocities, 3 gyro axes, and 12 previous actions.')
        quaternion = np.asarray(pelvis_quaternion, dtype=np.float32)
        if quaternion.shape != (4,) or not np.isclose(quaternion @ quaternion, 1., atol=1e-3):
            raise ValueError('HZW needs a normalized pelvis orientation.')
        if lateral_m is None or not math.isfinite(lateral_m):
            raise ValueError('HZW needs a finite lateral position in meters.')

        if not math.isfinite(step) or step < 0 or step != int(step):
            raise ValueError('HZW needs a nonnegative policy step index.')

        w, x, y, z = quaternion
        gravity = (2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1)
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        elapsed = np.float32(step) * np.float32(STEP_S)
        angle = np.remainder(elapsed / self.period, np.float32(1.)) * np.float32(2 * np.pi)
        line = np.clip((lateral_m / .05, yaw / .10), -3., 3.)

        observation = np.concatenate((
            joints - self.neutral_joints, velocity, gyro, gravity, action, command,
            (np.sin(angle), np.cos(angle)), line,
        )).astype(np.float32)
        if observation.shape != (49,) or not np.isfinite(observation).all():
            raise ValueError('HZW needs 49 finite observation values.')
        return observation
