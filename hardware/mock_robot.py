import time
import numpy as np
from robot.robot_state import RobotState

class MockRobot:
    def __init__(self, config):
        self.q = np.asarray(config['default_joint_pos'], dtype=np.float32)
        self.v = np.zeros(12, dtype=np.float32)
        self.timeout = False
        self.motor_fault = False
        self.closed = False

    def get_state(self):
        return RobotState(self.q.copy(), self.v.copy(), np.array([1,0,0,0], dtype=np.float32),
                          np.zeros(3, dtype=np.float32), time.monotonic()-(1 if self.timeout else 0),
                          not self.motor_fault, 'motor fault' if self.motor_fault else None)

    def send_command(self, command):
        if self.closed or self.motor_fault or self.timeout:
            raise RuntimeError("Mock communication unavailable")
        # A sensor fixture, not a dynamics simulator: record commands without
        # fabricating instantaneous position tracking and joint velocities.
        self.last_command = command.joint_pos.copy()

    def close(self):
        self.closed = True
