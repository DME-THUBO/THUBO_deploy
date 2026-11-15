from dataclasses import dataclass
import numpy as np

@dataclass
class RobotCommand:
    joint_pos: np.ndarray  # rad, device order
