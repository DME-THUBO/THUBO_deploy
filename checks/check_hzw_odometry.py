"""Static I35 geometry and synthetic motion checks. No actor or device access."""

import math
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'HARDWARE'))
from hzw_odometry import StanceOdometry, _sole_frames
from hzw_velocity import gait_reference, velocity_root_height


LEVEL = (1., 0., 0., 0.)


def pose(step, y):
    """Known pelvis shift with horizontal soles and a moving swing foot."""
    q = []
    for leg in range(2):
        phase = (step / 30. + .5 * leg) % 1.
        swing = math.sin(math.pi * phase / .44)**2 if phase < .44 else 0.
        half_knee = .35 + .13 * swing
        reach = .15 + .20 * math.cos(half_knee)
        roll = math.asin((.012 * swing - y) / reach)
        q.extend((0., roll, -half_knee, 2*half_knee, -half_knee, -roll))
    return np.array(q)


class OdometryTests(unittest.TestCase):
    def test_fk_against_phh_mjcf(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT/'MODEL_I35_FOOT88/thubo_i35.xml'))
        data = mujoco.MjData(model)
        rng = np.random.default_rng(425)
        for _ in range(100):
            q = rng.uniform(*model.jnt_range[1:].T)
            quat = rng.normal(size=4)
            quat /= np.linalg.norm(quat)
            data.qpos[:3] = rng.uniform(-1, 1, 3)
            data.qpos[3:7] = quat
            data.qpos[7:] = q
            mujoco.mj_fwdPosition(model, data)
            centres, frames = _sole_frames(q, quat)
            for i, side in enumerate(('left', 'right')):
                name = side + '_sole_collision'
                geom = data.geom(name)
                rotation = geom.xmat.reshape(3, 3)
                size = model.geom(name).size
                np.testing.assert_allclose(size, [.080, .044, .001], atol=1e-12)
                bottom = geom.xpos - data.qpos[:3] - size[2] * rotation[:, 2]
                np.testing.assert_allclose(centres[i], bottom, atol=1e-12)
                np.testing.assert_allclose(frames[i], rotation, atol=1e-12)

    def test_continuous_switches_and_standing(self):
        for speed in (.1, .3):
            estimator = StanceOdometry(ground_confirmed=True)
            for step in range(121):
                y = .01 * math.sin(2*math.pi*step/30) + .0001 * step
                measured = estimator.update(pose(step, y), LEVEL, step, speed)
                self.assertAlmostEqual(measured, y, places=11)
            for step in range(121, 126):
                y -= .001
                self.assertAlmostEqual(estimator.update(pose(0, y), LEVEL, step, 0.), y)

    def test_encoder_quantization(self):
        estimator = StanceOdometry(ground_confirmed=True)
        tick = 2 * math.pi / 4096
        for step in range(90):
            y = .006 * math.sin(2*math.pi * step/30)
            q = np.rint(pose(step, y)/tick) * tick
            measured = estimator.update(q, LEVEL, step, .2)
            self.assertLess(abs(measured - y), .002)

    def test_velocity_reference(self):
        for speed in (.10, .20, .30):
            estimator = StanceOdometry(ground_confirmed=True)
            h = velocity_root_height(speed)
            amplitude = -.03 / (1 + h*(2*math.pi/.60)**2/9.81)
            for step in range(121):
                phase = (step / 30.) % 1.
                q = gait_reference(speed, phase)
                measured = estimator.update(q, LEVEL, step, speed)
                self.assertAlmostEqual(measured, amplitude*math.sin(2*math.pi*phase), places=11)

    def test_pivot_at_toe(self):
        # Positive pitch puts the toes down. With the toe stationary,
        # turning the hip moves the pelvis about that toe, not the centre.
        est = StanceOdometry(ground_confirmed=True)
        q = np.zeros(12)
        q[[4,10]] = .08
        est.update(q, LEVEL, 0, 0.)
        q[[0,6]] = .02
        arm = .10*math.cos(.08) - (.075 + .059)*math.sin(.08)
        self.assertAlmostEqual(est.update(q, LEVEL, 1, 0.), -arm*math.sin(.02), places=10)

    def test_heading_frame(self):
        # Counter-yaw at the hips cancels the base rotation in the leg chains.
        # The midpoint of the hip axes is 50 mm behind the pelvis origin.
        est = StanceOdometry(ground_confirmed=True)
        q = np.zeros(12)
        est.update(q, LEVEL, 0, 0.)
        for step in range(1, 16):
            yaw = .004 * step
            quat = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
            q[[0,6]] = -yaw
            expected = .05*math.sin(yaw)
            self.assertAlmostEqual(est.update(q, quat, step, 0.), expected, places=11)

    def test_unconfirmed_and_unreliable(self):
        start = pose(0, 0.)
        with self.assertRaises(ValueError):
            StanceOdometry().update(start, LEVEL, 0, .1)
        for q, quat, step, speed in [
            (start[:8], LEVEL, 0, .1), (start*np.nan, LEVEL, 0, .1),
            (start, [2., 0., 0., 0.], 0, .1), (start, LEVEL, 1, .1),
            (start, LEVEL, 0, .45), (pose(7, 0.), LEVEL, 0, .1),
        ]:
            with self.assertRaises(ValueError):
                StanceOdometry(ground_confirmed=True).update(q, quat, step, speed)
        for bad in (pose(0,.025), np.r_[pose(0,.007)[:6],pose(0,-.007)[6:]]):
            est = StanceOdometry(ground_confirmed=True)
            est.update(start, LEVEL, 0, 0.)
            with self.assertRaises(ValueError):
                est.update(bad, LEVEL, 1, 0.)
            with self.assertRaises(ValueError):
                est.update(start, LEVEL, 1, 0.)

    def test_gap_in_contact(self):
        est = StanceOdometry(ground_confirmed=True)
        est.update(pose(0,0.), LEVEL, 0, .1)
        est.update(pose(7,0.), LEVEL, 1, .1)
        with self.assertRaises(ValueError):
            est.update(pose(22,0.), LEVEL, 2, .1)


if __name__ == '__main__':
    unittest.main()
