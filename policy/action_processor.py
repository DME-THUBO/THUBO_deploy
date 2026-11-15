import numpy as np
from robot.robot_command import RobotCommand
from robot.joint_mapping import JointMapping

class ActionProcessor:
    def __init__(self, config, mapping=None):
        self.config = config
        self.mapping = mapping or JointMapping()

    def targets(self, action):
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError("Invalid action")
        return a * np.float32(self.config['action_scale']) + np.asarray(self.config['default_joint_pos'], dtype=np.float32)

    def process(self, action, *, saturate=False):
        target = self.targets(action)
        limits = np.asarray(self.config['joint_limits'])
        if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
            if not saturate:
                raise ValueError("Target exceeds model joint limits")
            target = np.clip(target, limits[:, 0], limits[:, 1]).astype(np.float32)
        return RobotCommand(self.mapping.to_device(target))
