from dataclasses import dataclass
import numpy as np

@dataclass
class RobotState:
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    base_quat: np.ndarray  # wxyz, body to world; right-handed, z up
    base_ang_vel: np.ndarray  # body frame, rad/s
    timestamp: float  # monotonic seconds
    valid: bool = True
    fault: str | None = None

    @property
    def projected_gravity(self):
        q = np.asarray(self.base_quat, dtype=np.float32)
        if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > 1e-3:
            raise ValueError("Quaternion must be finite unit wxyz")
        w, x, y, z = q
        return np.array([2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1], dtype=np.float32)
