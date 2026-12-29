"""Model 2000 deployment. No hardware imports, network access or automatic inference."""
import hashlib
import math
from pathlib import Path

import numpy as np

from hzw_observation import HzwObservation, STEP_S
from hzw_velocity import VelocityDriver, NEUTRAL_JOINTS, PERIOD_S, TICK_RAD, VELOCITY_RANGE
from rl_policy import forward_actor

# Fingerprints cover the float32 layers, not a filename or mutable metadata.
ACTORS = {
    'with_imu': '4b056fcd51acb996801de7716940cda3790f14efb3eb2a59736a48a079fda122',
    'without_imu': '9e26e09f09d1be87ef7aff8f1d9480c1ed2ddee2c46fb54cdbaabbddd3921e3a',
}
JOINTS = [side+'_'+joint for side in ('left','right') for joint in
          ('hip_yaw','hip_roll','hip_pitch','knee_pitch','ankle_pitch','ankle_roll')]
LAYOUT = ['joint_pos_relative:12','joint_vel:12','pelvis_gyro:3','gravity:3',
          'previous_action:12','command:3','phase:2','lateral:1','yaw:1']
REVISION = 'afa4b9551fb9860c77e856e6870568a89d2d3f28'
IDENTITY = (1.,0.,0.,0.)
CONTRACT = 'phh-i35-hzw49-vx0p3-v1'


def fingerprint(weights, biases):
    shapes = [(256,49),(128,256),(12,128)]
    if len(weights)!=3 or len(biases)!=3:
        raise ValueError('Expected three actor layers.')
    digest = hashlib.sha256()
    for w,b,shape in zip(weights,biases,shapes):
        if w.shape!=shape or b.shape!=(shape[0],):
            raise ValueError('Unexpected HZW layer dimensions.')
        for a in (w,b):
            if a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError('Expected finite float32 actor parameters.')
            digest.update(a.astype('<f4',copy=False).tobytes())
    return digest.hexdigest()


def metadata(variant):
    return dict(contract=CONTRACT, variant=variant, iteration=2000, activation='elu',
                dt=STEP_S, joints=JOINTS, layout=LAYOUT, forward_vx=list(VELOCITY_RANGE),
                training_revision=REVISION,
                actor_sha256=ACTORS[variant], gait_period=float(PERIOD_S))


def attitude(s, origin):
    """Mounted ZYX angles -> WXYZ in a frame aligned to the initial heading."""
    yaw = math.remainder(s['yaw'] - origin, 2*math.pi)
    r,p,h = s['roll']/2,s['pitch']/2,yaw/2
    cr,cp,ch = math.cos(r),math.cos(p),math.cos(h)
    sr,sp,sh = math.sin(r),math.sin(p),math.sin(h)
    return np.array([cr*cp*ch+sr*sp*sh, sr*cp*ch-cr*sp*sh,
                     cr*sp*ch+sr*cp*sh, cr*cp*sh-sr*sp*ch])


class Policy49:
    """Raw actor residuals enter the HZW driver, never the absolute-position head."""
    q0 = NEUTRAL_JOINTS
    hzw49 = True

    def __init__(self, weights, biases, meta):
        variant = meta.get('variant')
        if variant not in ACTORS or meta.get('not_for_robot'):
            raise ValueError('Unsupported HZW package or offline-only archive.')
        if meta != metadata(variant) or fingerprint(weights,biases)!=ACTORS[variant]:
            raise ValueError('Unrecognized HZW actor or observation contract.')
        self.variant = variant
        self.with_imu = variant=='with_imu'
        self.meta = meta
        self.W,self.b = weights,biases
        self.builder = HzwObservation(self.q0,PERIOD_S)
        self.reset()

    def reset(self):
        self.k = 0
        self.last = np.zeros(12,np.float32)
        self.driver = VelocityDriver()
        self.obs = None

    def observation(self, q, dq, gyro, quat, lateral, speed):
        if type(speed) not in (float,int) or (speed != 0 and not VELOCITY_RANGE[0]<=speed<=VELOCITY_RANGE[1]):
            raise ValueError('Expected stand or a forward command between 0.10 and 0.30 m/s.')
        if not self.with_imu:
            gyro,quat,lateral = (0.,0.,0.),IDENTITY,0.
        obs = self.builder.build(q,dq,gyro,quat,lateral,self.last,self.k,command=(speed,0.,0.))
        if speed == 0:
            obs[45:47] = 0.
        return obs

    def pair(self, q, dq, gyro, quat, lateral, speed):
        # The woIMU actor masks inertial and line channels. Its controller also
        # omits body/line feedback. Physical IMU interlocks remain independent.
        if not self.with_imu:
            gyro,quat,lateral = (0.,0.,0.),IDENTITY,0.
        self.obs = self.observation(q,dq,gyro,quat,lateral,speed)
        action = forward_actor(self.W,self.b,self.obs)
        pair = self.driver.step(self.k,quat,gyro,action,speed,feedback=self.with_imu)
        if pair.shape != (2,12) or not np.isfinite(pair).all():
            raise ValueError('Invalid HZW target pair.')
        self.last = action.copy()
        self.k += 1
        return pair


def controller_id():
    """Bind offline comparison results to the actual deployed implementation."""
    h = hashlib.sha256()
    for name in ('hzw49.py','hzw_observation.py','hzw_velocity.py','rl_policy.py'):
        h.update(Path(__file__).with_name(name).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def encoder_angles(raw, zero, signs):
    raw = np.asarray(raw)
    if raw.shape != (12,) or raw.dtype.kind not in 'iu' or np.any((raw<0)|(raw>4095)):
        raise ValueError('Invalid joint counts.')
    return (raw.astype(float)-zero)*signs*TICK_RAD
