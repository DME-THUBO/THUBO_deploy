"""Typed HZW policy shared by the I35 app and Orange Pi. No pickle or Torch."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .parameters import PERIOD

NAME = 'hzw_i35_cem.npz'
TASK = 'hzw_i35_cem'
DEFAULT = Path(__file__).resolve().parents[1] / 'POLICY' / NAME
WEIGHTS_ID = '466486db324d7633c3a69470bf343b8e09508220369b424bf5a70e46cdb33575'
CYCLES = (1, 3, 5, 7, 14)
SECONDS = tuple(f'{c*PERIOD:.1f}' for c in CYCLES)
MIN_SPEED, MAX_SPEED = .06, .14


def velocity(speed):
    if isinstance(speed, bool) or not isinstance(speed,(float,int,np.floating)):
        raise ValueError('HZW requires numeric forward speed in m/s')
    speed = float(speed)
    if not math.isfinite(speed) or not MIN_SPEED <= speed <= MAX_SPEED:
        raise ValueError('HZW forward speed must be 0.06–0.14 m/s')
    return speed


class Profile:
    def __init__(self, path=DEFAULT, reference=False):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            if (meta.get('task')!=TASK or meta.get('version')!=1 or meta.get('algorithm')!='CEM'
                    or meta.get('forward_vx')!=[MIN_SPEED,MAX_SPEED] or meta.get('action_scale')!=.022
                    or meta.get('dt')!=.02 or meta.get('gait_period')!=PERIOD
                    or meta.get('layout')!=['sin_phase','cos_phase','roll_x20','gx_x2','leg_side']
                    or meta.get('output')!=['hip_roll','ankle_roll']):
                raise ValueError('Incompatible HZW I35 profile')
            w = z['weights']
            if w.shape!=(2,5) or w.dtype.kind!='f' or not np.isfinite(w).all():
                raise ValueError('Expected a finite 2×5 HZW correction matrix')
            self.identity = hashlib.sha256(w.astype('<f8').tobytes()).hexdigest()
            if self.identity != WEIGHTS_ID:
                raise ValueError('HZW coefficients differ from the validated Pi controller')
            self.meta=meta
            self.weights=None if reference else w
            self.mode='imu' if reference else 'cem'


def is_hzw(path):
    with np.load(path,allow_pickle=False) as z:
        return json.loads(str(z['meta'])).get('task')==TASK
