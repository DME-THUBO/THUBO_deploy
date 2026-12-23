"""Loaded I35 MuJoCo replay of the Orange Pi's HZW controller at 100 Hz."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .clearance import unsafe_path
from .controller import tick
from .parameters import PERIOD, low, high
from .profile import CYCLES, velocity
from .robot import Gait, NEUTRAL

XML = Path(__file__).with_name("loaded_i35.xml")


def _sensor(d):
    w, x, y, z = d.qpos[3:7]
    return dict(roll=math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                pitch=math.asin(max(-1., min(1., 2*(w*y-z*x)))),
                yaw=math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
                gx=d.qvel[3], gy=d.qvel[4], gz=d.qvel[5])


class Replay:
    """A display-only walk. Each step applies one quantized 10 ms target."""
    def __init__(self, pol, stand_q, stand_cmd, cycles, speed):
        if type(cycles) is not int or cycles not in CYCLES:
            raise ValueError("Unsupported HZW cycle count")
        self.speed = velocity(speed)
        self.pol = pol
        self.mode = "imu" if pol.weights is None else "cem"
        self.model = m = mj.MjModel.from_xml_path(str(XML))
        if (m.nq, m.nv, m.nu) != (19, 18, 12) or abs(m.opt.timestep-.002) > 1e-9:
            raise ValueError("Expected 12-axis HZW I35 at 500 Hz")
        self.data = d = mj.MjData(m)
        self.qpos, self.qvel = d.qpos, d.qvel
        self.qpos[:] = stand_q
        self.home = np.array(stand_cmd, float, copy=True)
        if (self.home.shape != (12,) or not np.isfinite(self.qpos).all() or
                not np.isfinite(self.home).all() or np.max(abs(self.home-NEUTRAL)) > .14):
            raise ValueError("Invalid I35 initial pose")
        self.target = np.rint(self.home/tick)*tick
        if unsafe_path((self.target, NEUTRAL)):
            raise ValueError("I35 entry clearance")
        d.ctrl[:] = self.target
        mj.mj_forward(m, d)
        self.limit = 2 * round(cycles * PERIOD / .02)
        self.gait = self.pair = None
        self.actual = self.target.copy()
        self.k = 0
        self.done = False
        self.reason = ""
        self._begin("in")

    @property
    def time(self):
        return self.data.time

    def _begin(self, phase):
        self.phase = phase
        self.n = 0
        self.src = self.target

    def _next(self, speed):
        if self.phase == "walk":
            if self.n % 2 == 0:
                sample = _sensor(self.data)
                if self.gait is None:
                    self.gait = Gait(sample["yaw"], mode=self.mode, speed=speed,
                                     weights=self.pol.weights)
                self.pair = self.gait.command(sample, self.actual, speed)
                self.speed = self.gait.speed
            return self.pair[self.n % 2]
        # Match the two glide segments in HZW.robot.stream. The second
        # segment starts at the quantized neutral command.
        if self.phase == "in":
            dst, t = NEUTRAL, (self.n+1) / 90
        elif self.n < 55:
            dst, t = NEUTRAL, (self.n+1) / 55
        else:
            if self.n == 55:
                self.src = self.target
            dst, t = self.home, (self.n-54) / 90
        return self.src + (dst-self.src)*t*t*(3-2*t)

    def _check_pose(self):
        if not (np.isfinite(self.qpos).all() and np.isfinite(self.qvel).all()):
            raise ValueError("invalid MuJoCo state")
        if (1-2*np.dot(self.qpos[4:6],self.qpos[4:6]) < math.cos(math.radians(18))
                or self.qpos[2] < .20):
            raise ValueError("pelvis tilt or height")
        if np.linalg.norm(self.qvel[3:6]) > 2.:
            raise ValueError("angular velocity limit")

    def _advance(self, raw):
        old = self.actual
        if self.k % 2 == 0:
            self.actual = np.rint(self.qpos[7:]/tick)*tick
            if np.max(abs(self.target-self.actual)) > math.radians(12):
                raise ValueError("joint tracking error")
        units = np.rint(raw/tick)
        target = units*tick
        if (not np.isfinite(raw).all() or (units < low).any() or (units > high).any()
                or np.max(abs(units-np.rint(self.target/tick))) > 12
                or unsafe_path((old,self.actual), (self.actual,target), (self.target,target))):
            raise ValueError("I35 clearance, angle or slew limit")
        self.target = target
        self.data.ctrl[:] = target
        mj.mj_step(self.model, self.data, nstep=5)
        self._check_pose()
        self.k += 1
        self.n += 1
        if abs(self.time - self.k*.01) > 1e-6:
            raise ValueError("unexpected MuJoCo time reset")
        if self.phase == "in" and self.n == 90:
            self._begin("walk")
        elif self.phase == "walk" and self.n == self.limit:
            self._begin("out")
        elif self.phase == "out" and self.n == 145:
            self.done = True

    def step(self, speed, quit=False):
        if not self.done:
            try:
                if quit and self.phase != "out":
                    self._begin("out")
                self._check_pose()
                self._advance(self._next(speed))
            except (ValueError, FloatingPointError, mj.FatalError) as exc:
                self.reason = str(exc)
                self.done = True
        return self.target.copy()
