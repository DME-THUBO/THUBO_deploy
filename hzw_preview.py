"""Run one local HZW preview in the adjacent training simulator."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'HARDWARE'))

from hzw_observation import STEP_S
from operator_policy import load_actor
from rl_policy import forward_actor

FRAME_PREFIX = 'THUBO_PREVIEW '


def report(**fields):
    print(FRAME_PREFIX + json.dumps(fields, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    parser.add_argument('--speed', type=float, default=.10)
    parser.add_argument('--seconds', type=float, default=1.20)
    args = parser.parse_args()
    try:
        preview(args.policy, args.speed, args.seconds)
    except Exception as exc:
        report(error=str(exc) or type(exc).__name__)
        raise SystemExit(1) from exc


def preview(path, speed=.10, seconds=1.20):
    training = ROOT.parent / 'THUBO_rl_mjlab_hzw'
    if not (training / 'src' / 'tasks' / 'velocity' / 'hzw').is_dir():
        raise RuntimeError('The HZW training checkout is required for local walk preview.')
    sys.path.insert(0, str(training))
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.velocity.hzw import THUBO_HZW_VX_0P3, THUBO_HZW_VX_0P3_WOIMU
    from src.tasks.velocity.hzw.parameters import VELOCITY_RANGE
    from mjlab.tasks.registry import load_env_cfg

    weights, biases, meta = load_actor(path)
    variant = meta.get('variant')
    tasks = {
        'with_imu': THUBO_HZW_VX_0P3,
        'without_imu': THUBO_HZW_VX_0P3_WOIMU,
    }
    if weights[0].shape[1] != 49 or meta.get('activation') != 'elu' or variant not in tasks:
        raise ValueError('Dry Run requires a bundled With IMU or Without IMU HZW49 policy.')
    if not VELOCITY_RANGE[0] <= speed <= VELOCITY_RANGE[1]:
        raise ValueError(f'Speed must be between {VELOCITY_RANGE[0]:.2f} and {VELOCITY_RANGE[1]:.2f} m/s.')
    steps = round(seconds / STEP_S)
    if (steps < 1 or steps > 3000 or
            not math.isclose(steps * STEP_S, seconds, rel_tol=0, abs_tol=1e-8)):
        raise ValueError('Duration must be a multiple of 0.02 s between 0.02 and 60.00 s.')

    torch.set_num_threads(1)
    config = load_env_cfg(tasks[variant], play=True)
    config.scene.num_envs = 1
    twist = config.commands['twist']
    twist.rel_standing_envs = 0.
    twist.ranges.lin_vel_x = (speed, speed)
    env = ManagerBasedRlEnv(cfg=config, device='cpu')
    try:
        observations, _ = env.reset()
        data = env.sim.data
        start_xy = data.qpos[0, :2].cpu().numpy().copy()
        start = time.monotonic()
        report(started=True, variant=variant, speed=speed, seconds=seconds)

        with torch.inference_mode():
            for index in range(steps):
                q = data.qpos[0].cpu().numpy()
                if index % 5 == 0:
                    report(joints=q[7:].tolist(), base=q[:7].tolist(),
                           distance=(q[:2] - start_xy).tolist(), time=index * STEP_S)
                inputs = observations['actor'][0].cpu().numpy()
                action = forward_actor(weights, biases, inputs)
                observations, _, terminated, timeout, _ = env.step(torch.from_numpy(action[None, :]))
                if bool(terminated[0] or timeout[0]):
                    report(done=f'The training simulator ended the walk at {(index + 1) * STEP_S:.2f} s.')
                    return
                time.sleep(max(0., start + (index + 1) * STEP_S - time.monotonic()))
        forward, lateral = data.qpos[0, :2].cpu().numpy() - start_xy
        report(done=f'Dry Run finished. Forward displacement {forward:.2f} m, '
                    f'lateral displacement {lateral:+.3f} m.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
