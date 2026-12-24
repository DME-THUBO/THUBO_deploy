"""Offline CPU comparison of both model_2000 exports with the velocity tasks."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'HARDWARE'))

from hzw_velocity import TICK_RAD
from operator_policy import walking_policy


def actor(state, obs):
    for i in (0, 2, 4):
        obs = F.linear(obs, state[f'mlp.{i}.weight'], state[f'mlp.{i}.bias'])
        if i < 4:
            obs = F.elu(obs)
    return obs


def compare(task, variant, steps, save_dir, torque):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from src.tasks.velocity.hzw.parameters import q0

    checkpoint = ROOT / 'POLICY' / variant / 'model_2000.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['actor_state_dict']
    export = ROOT / 'POLICY' / f'hzw49_{variant}_2000.npz'
    speeds = (0., .10, .20, .30)
    policies = [walking_policy(export)[0] for _ in speeds]
    command = torch.tensor(speeds, dtype=torch.float32)
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = len(speeds)
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
    errors = np.zeros((len(speeds), 3))
    resets = [[] for _ in speeds]
    trace = dict(qpos=[], qvel=[], step=[], resets=[], contacts=[])
    torque_history = []
    substeps = []
    sim_step = env.sim.step

    def record_force():
        sim_step()
        substeps.append(env.sim.data.actuator_force.clone())

    try:
        env.reset()
        term = env.action_manager.get_term('joint_pos')
        if torque:
            env.sim.step = record_force
            model = env.sim.mj_model
            for idx, name in ((1, 'left_hip_roll'), (7, 'right_hip_roll')):
                if model.actuator(idx).name.split('/')[-1] != name:
                    raise AssertionError('Unexpected hip-roll actuator order')
                np.testing.assert_allclose(model.actuator_forcerange[idx], [-2.45, 2.45])
                np.testing.assert_array_equal(model.actuator_gear[idx], [1, 0, 0, 0, 0, 0])
                if not model.actuator_forcelimited[idx]:
                    raise AssertionError('Hip actuator force limit is inactive')
        with torch.inference_mode():
            for index in range(steps):
                # Set each environment's command before both observation and control.
                twist = env.command_manager.get_command('twist')
                twist.zero_()
                twist[:, 0] = command
                obs = env.observation_manager.compute_group('actor')
                action = actor(state, obs)
                q = env.sim.data.qpos.numpy().astype(np.float64)
                v = env.sim.data.qvel.numpy().astype(np.float64)
                lateral = q[:, 1] - env.scene.env_origins[:, 1].numpy() - q0[1]
                if save_dir:
                    local_q = q.copy()
                    local_q[:, :3] -= env.scene.env_origins.numpy()
                    trace['qpos'].append(local_q)
                    trace['qvel'].append(v)
                    trace['step'].append(env.episode_length_buf.numpy().copy())
                    trace['contacts'].append(env.scene['feet_contact'].data.found.numpy().copy())
                pairs = []
                for i, (pol, speed) in enumerate(zip(policies, speeds)):
                    if pol.k != int(env.episode_length_buf[i]):
                        raise AssertionError(f'Frame mismatch for {variant} at {index}/{i}')
                    pairs.append(pol.pair(q[i, 7:], v[i, 6:], v[i, 3:6], q[i, 3:7],
                                          float(lateral[i]), speed))
                    errors[i, 0] = max(errors[i, 0], abs(pol.obs - obs[i].numpy()).max())
                    errors[i, 1] = max(errors[i, 1], abs(pol.last - action[i].numpy()).max())
                substeps.clear()
                _, _, terminated, timed_out, _ = env.step(action)
                if torque:
                    # Cross-check the task buffer against all ten native 2 ms
                    # physics samples before MJLab recomputes post-step forces.
                    if len(substeps) != 10 or not torch.equal(torch.stack(substeps, 1), term.all_tau):
                        raise AssertionError('all_tau disagrees with raw substep force readings')
                    torque_history.append(term.all_tau.numpy().copy())
                if save_dir:
                    trace['resets'].append((terminated | timed_out).numpy().copy())
                expected = term.path[:, 1:3].numpy()
                delta = abs(np.rint(np.array(pairs) / TICK_RAD) - np.rint(expected / TICK_RAD))
                errors[:, 2] = np.maximum(errors[:, 2], delta.max(axis=(1, 2)))
                for i in range(len(policies)):
                    if terminated[i] or timed_out[i]:
                        resets[i].append(index + 1)
                        policies[i].reset()
    finally:
        if torque:
            env.sim.step = sim_step
        env.close()
    if torque:
        tau = np.stack(torque_history)
        trace['all_tau'] = tau
        for idx, side in ((1, 'left'), (7, 'right')):
            hip = tau[:, speeds.index(.10), :, idx].ravel()
            saturated = np.count_nonzero(abs(hip) >= 2.45 - 1e-6)
            print(f'{variant} vx=0.10 {side} hip roll, verified all_tau, '
                  f'nonzero={np.count_nonzero(hip)}/{hip.size}, '
                  f'range=[{hip.min():.6f},{hip.max():.6f}] Nm, '
                  f'saturated={saturated} at 2.45 Nm', flush=True)
    if save_dir:
        save_dir.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(save_dir / f'reference_{variant}.npz', speeds=speeds, **trace)
    for speed, (obs_err, act_err, tick_err), stops in zip(speeds, errors, resets):
        print(f'{variant} vx={speed:.2f} frames={steps} max_obs={obs_err:.3g} '
              f'max_action={act_err:.3g} target_ticks={tick_err:.0f} resets={stops}', flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=ROOT.parent / 'THUBO_rl_mjlab_hzw')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--save-dir', type=Path, help='Save CPU reference traces with scene origins removed')
    parser.add_argument('--torque', action='store_true', help='Audit the simulated hip torque substeps')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    sys.path.insert(0, str(args.training.resolve()))
    from src.tasks.velocity.hzw import THUBO_HZW_VX_0P3, THUBO_HZW_VX_0P3_WOIMU
    torch.set_num_threads(1)
    errors = np.vstack((compare(THUBO_HZW_VX_0P3, 'with_imu', args.steps, args.save_dir, args.torque),
                        compare(THUBO_HZW_VX_0P3_WOIMU, 'without_imu', args.steps, args.save_dir, args.torque)))
    if not np.all(errors <= (1e-5, 1e-5, 1)):
        raise AssertionError('Velocity deployment parity exceeded tolerance')


if __name__ == '__main__':
    main()
