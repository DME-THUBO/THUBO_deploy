import time
import numpy as np

class SafetyController:
    def __init__(self, config, max_age=0.1):
        self.limits = np.asarray(config['joint_limits'])
        self.max_age = max_age

    def check(self, state):
        age = time.monotonic()-state.timestamp
        if not state.valid or state.fault or not np.isfinite(age) or not 0 <= age <= self.max_age:
            raise RuntimeError("Invalid or stale robot state")
        if np.shape(state.joint_pos) != (12,) or np.shape(state.joint_vel) != (12,) or np.shape(state.base_ang_vel) != (3,):
            raise ValueError("Invalid sensor shapes")
        for a in [state.joint_pos, state.joint_vel, state.base_quat, state.base_ang_vel]:
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite sensor state")
        if np.any(state.joint_pos < self.limits[:,0]) or np.any(state.joint_pos > self.limits[:,1]):
            raise ValueError("Joint position outside model limits")
