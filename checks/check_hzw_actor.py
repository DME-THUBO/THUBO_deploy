"""Compare a deployment actor with its checkpoint on the registered HZW task."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'HARDWARE'))

from hzw_observation import HzwObservation
from hzw_reference import HzwReference, NEUTRAL_JOINTS, PERIOD_S, TICK_RAD
from operator_policy import LEGACY_CHECKPOINT, load_actor
from rl_policy import forward_actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=ROOT.parent / 'THUBO_rl_mjlab_hzw')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--policy-npz', type=Path, help='Export of the same checkpoint')
    parser.add_argument('--steps', type=int, default=200)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')

    checkpoint = args.checkpoint or LEGACY_CHECKPOINT
    actor_path = args.policy_npz or checkpoint
    weights, biases, meta = load_actor(actor_path)
    if weights[0].shape[1] != 49 or meta.get('activation') != 'elu':
        parser.error('Expected a 49-input ELU HZW actor')

    sys.path.insert(0, str(args.training.resolve()))
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from src.tasks.velocity.hzw import THUBO_HZW_VELOCITY
    from src.tasks.velocity.hzw.controller import Driver
    from src.tasks.velocity.hzw.parameters import q0

    torch.set_num_threads(1)
    task = THUBO_HZW_VELOCITY
    config = load_env_cfg(task, play=True)
    config.scene.num_envs = 1
    agent = load_rl_cfg(task)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=config, device='cpu'),
                             clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(task)(env, asdict(agent), device='cpu')
        runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location='cpu')
        reference = runner.get_inference_policy(device='cpu')
        obs, _ = env.reset()

        observation_builder = HzwObservation(NEUTRAL_JOINTS, PERIOD_S)
        last_action = np.zeros(12, np.float32)
        maximum_observation_error = 0.
        maximum_action_error = 0.
        maximum_target_delta = 0

        # The two drivers keep independent filter and slew histories.
        candidate_driver = HzwReference()
        baseline_driver = Driver(1)
        simulation = env.unwrapped
        resets = []
        with torch.inference_mode():
            for index in range(args.steps):
                data = simulation.sim.data
                position = data.qpos.cpu().numpy().astype(np.float64)
                velocity = data.qvel.cpu().numpy().astype(np.float64)
                loads = data.actuator_force[:, [1, 7]].cpu().numpy().astype(np.float64)
                step = simulation.episode_length_buf.cpu().numpy()
                # Same origin convention as ProtectedAction.process_actions.
                position[:, 1] -= simulation.scene.env_origins[:, 1].cpu().numpy()
                sample = observation_builder.build(
                    position[0, 7:], velocity[0, 6:], velocity[0, 3:6], position[0, 3:7],
                    position[0, 1] - q0[1], last_action, step[0],
                )

                reference_observation = obs['actor'][0].cpu().numpy()
                np.testing.assert_allclose(sample, reference_observation, rtol=1e-5, atol=3e-6,
                                           err_msg=f'HZW observation frame {index + 1}')
                error = float(np.abs(sample - reference_observation).max())
                maximum_observation_error = max(maximum_observation_error, error)

                actual = forward_actor(weights, biases, sample)
                action = reference(obs)
                expected = action[0].cpu().numpy()
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6,
                                           err_msg=f'HZW actor frame {index + 1}')
                maximum_action_error = max(maximum_action_error, float(np.abs(actual - expected).max()))

                candidate = candidate_driver.step(
                    step[0], position[0, 3:7], velocity[0, 3:6], position[0, 1] - q0[1],
                    loads[0], actual,
                )
                baseline = baseline_driver.step(position, velocity, step, expected[None, :], loads)
                delta = int(np.rint(np.max(np.abs(candidate - baseline)) / TICK_RAD))
                if delta > 1:
                    raise AssertionError(f'HZW target frame {index + 1} differs by {delta} encoder counts.')
                maximum_target_delta = max(maximum_target_delta, delta)

                obs, _, done, _ = env.step(action)
                if bool(done[0]):
                    resets.append(index + 1)
                    last_action.fill(0.)
                else:
                    last_action = expected.copy()

        print(f'Actor {actor_path.name} matched {checkpoint.name} on {args.steps} observation frames.')
        print(f'Maximum observation and action differences {maximum_observation_error:.3g} and '
              f'{maximum_action_error:.3g}.')
        print(f'Maximum target difference {maximum_target_delta} encoder counts.')
        print(f'Environment reset frames {resets}.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
