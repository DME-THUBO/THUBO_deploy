"""Run one local HZW preview in the adjacent training simulator."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'HARDWARE'))

from hzw_observation import HzwObservation, STEP_S
from hzw_reference import HzwReference, NEUTRAL_JOINTS, PERIOD_S
from operator_policy import HZW_VX_EXPERIMENT, HZW_WOIMU_EXPERIMENT, checkpoint_experiment, load_actor
from rl_policy import forward_actor

FRAME_PREFIX = 'THUBO_PREVIEW '


def report(**fields):
    print(FRAME_PREFIX + json.dumps(fields, allow_nan=False), flush=True)


class SimulationDriver:
    """Connect the deploy-side reference controller to MJLab's batch interface."""

    def __init__(self, line_origin_y):
        self.controller = HzwReference()
        self.line_origin_y = line_origin_y

    def step(self, position, velocity, step, action, loads):
        targets = self.controller.step(
            step[0], position[0, 3:7], velocity[0, 3:6], position[0, 1] - self.line_origin_y,
            loads[0], action[0],
        )
        return targets[None, :, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    args = parser.parse_args()
    try:
        preview(args.policy)
    except Exception as exc:
        report(error=str(exc) or type(exc).__name__)
        raise SystemExit(1) from exc


def preview(path):
    training = ROOT.parent / 'THUBO_rl_mjlab_hzw'
    if not (training / 'src' / 'tasks' / 'velocity' / 'hzw').is_dir():
        raise RuntimeError('The HZW training checkout is required for local walk preview.')
    sys.path.insert(0, str(training))
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.velocity.hzw import THUBO_HZW_VELOCITY, THUBO_HZW_VX_0P3, THUBO_HZW_VX_0P3_WOIMU
    from src.tasks.velocity.hzw.parameters import q0
    from mjlab.tasks.registry import load_env_cfg

    weights, biases, meta = load_actor(path)
    if weights[0].shape[1] != 49 or meta.get('activation') != 'elu':
        raise ValueError('Local HZW preview requires a 49-input ELU actor.')

    torch.set_num_threads(1)
    experiment = checkpoint_experiment(path)
    task = {
        HZW_VX_EXPERIMENT: THUBO_HZW_VX_0P3,
        HZW_WOIMU_EXPERIMENT: THUBO_HZW_VX_0P3_WOIMU,
    }.get(experiment, THUBO_HZW_VELOCITY)
    legacy = task == THUBO_HZW_VELOCITY
    config = load_env_cfg(task, play=True)
    config.scene.num_envs = 1
    if not legacy:
        twist = config.commands['twist']
        twist.rel_standing_envs = 0.
        speed = twist.ranges.lin_vel_x[1]
        twist.ranges.lin_vel_x = (speed, speed)
    env = ManagerBasedRlEnv(cfg=config, device='cpu')
    try:
        if legacy:
            env.action_manager.get_term('joint_pos').driver = SimulationDriver(float(q0[1]))
        observations, _ = env.reset()
        observation = HzwObservation(NEUTRAL_JOINTS, PERIOD_S)
        last_action = np.zeros(12, dtype=np.float32)
        data = env.sim.data
        origin_y = float(env.scene.env_origins[0, 1])
        start_xy = data.qpos[0, :2].cpu().numpy().copy()
        start = time.monotonic()

        with torch.inference_mode():
            for index in range(200):
                q = data.qpos[0].cpu().numpy()
                if index % 5 == 0:
                    report(joints=q[7:].tolist(), base=q[:7].tolist(),
                           distance=(q[:2] - start_xy).tolist(), time=index * STEP_S)
                if legacy:
                    v = data.qvel[0].cpu().numpy()
                    inputs = observation.build(q[7:], v[6:], v[3:6], q[3:7],
                                               float(q[1]) - origin_y - q0[1], last_action, index)
                else:
                    inputs = observations['actor'][0].cpu().numpy()
                last_action = forward_actor(weights, biases, inputs)
                observations, _, terminated, timeout, _ = env.step(torch.from_numpy(last_action[None, :]))
                if bool(terminated[0] or timeout[0]):
                    report(done=f'The training simulator ended the walk at {(index + 1) * STEP_S:.2f} s.')
                    return
                time.sleep(max(0., start + (index + 1) * STEP_S - time.monotonic()))
        forward, lateral = data.qpos[0, :2].cpu().numpy() - start_xy
        report(done=f'Local HZW preview finished. Forward displacement {forward:.2f} m, '
                    f'lateral displacement {lateral:+.3f} m.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
