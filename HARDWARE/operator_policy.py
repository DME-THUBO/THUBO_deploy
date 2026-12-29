"""Loading training checkpoints for inspection and installed policies for walking."""

import json
import re
from pathlib import Path

import numpy as np

import rl_policy
import robot_core as rc


HZW_RUNS = Path(__file__).resolve().parents[2] / 'THUBO_rl_mjlab_hzw' / 'logs' / 'rsl_rl'
HZW_EXPERIMENT = 'logikthubo_i35_flat_velocity_hzw'
HZW_VX_EXPERIMENT = HZW_EXPERIMENT + '_vx_0p3'
HZW_WOIMU_EXPERIMENT = HZW_VX_EXPERIMENT + '_woimu'
LEGACY_CHECKPOINT = (
    HZW_RUNS / HZW_EXPERIMENT / '2026-12-23_22-31-55_thubo_hotload_20261223_223152' / 'model_300.pt'
)
POLICY_DIR = Path(__file__).resolve().parents[1] / 'POLICY'


def default_checkpoint():
    return POLICY_DIR / 'with_imu' / 'model_2000.pt'


def default_no_imu_checkpoint():
    return POLICY_DIR / 'without_imu' / 'model_2000.pt'


def checkpoint_experiment(path):
    path = Path(path).resolve()
    if path == default_checkpoint():
        return HZW_VX_EXPERIMENT
    if path == default_no_imu_checkpoint():
        return HZW_WOIMU_EXPERIMENT
    return path.parent.parent.name


def load_actor(path):
    path = Path(path)
    if path.suffix == '.pt':
        import torch

        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        actor = checkpoint['actor_state_dict']
        if any('normal' in name.lower() for name in actor):
            raise ValueError('This checkpoint uses observation normalization.')
        keys = sorted(
            (name for name in actor if re.fullmatch(r'mlp\.\d+\.weight', name)),
            key=lambda name: int(name.split('.')[1]),
        )
        weights = [actor[key].detach().numpy() for key in keys]
        biases = [actor[key.removesuffix('weight') + 'bias'].detach().numpy() for key in keys]
        meta = {'iteration': checkpoint.get('iter'), 'activation': 'elu'}
    elif path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['meta']))
            weights = [data[f'W{i}'] for i in range(sum(bool(re.fullmatch(r'W\d+', k)) for k in data.files))]
            biases = [data[f'b{i}'] for i in range(len(weights))]
    else:
        raise ValueError('Choose a .pt or .npz file.')

    if not isinstance(meta, dict):
        raise ValueError('Policy metadata must be a JSON object.')
    if not weights:
        raise ValueError('The file contains no walking actor layers.')
    width = weights[0].shape[1] if weights[0].ndim == 2 else 0
    if width not in (47, 49):
        raise ValueError(f'Expected 47 or 49 actor inputs, got {width}.')
    for layer, bias in zip(weights, biases):
        if layer.ndim != 2 or layer.shape[1] != width or bias.shape != (layer.shape[0],):
            raise ValueError('Actor layers have inconsistent dimensions.')
        if not np.isfinite(layer).all() or not np.isfinite(bias).all():
            raise ValueError('The actor contains non-finite parameters.')
        width = layer.shape[0]
    if width != 12:
        raise ValueError(f'Expected 12 actor outputs, got {width}.')
    return weights, biases, meta


def inspect_actor(path):
    weights, biases, meta = load_actor(path)
    inputs = int(weights[0].shape[1])
    if meta.get('activation') != 'elu':
        raise ValueError('The actor must declare ELU activation for this check.')
    value = rl_policy.forward_actor(weights, biases, np.zeros(inputs, dtype=np.float32))
    return inputs, meta.get('iteration'), float(np.abs(value).max())


def walking_policy(path):
    weights, biases, meta = load_actor(path)
    if path.suffix != '.npz':
        raise ValueError('Training checkpoints are for offline inspection.')
    if meta.get('not_for_robot'):
        raise ValueError('This policy is marked for offline use.')
    if weights[0].shape[1] == 49:
        from hzw49 import Policy49, VELOCITY_RANGE
        return Policy49(weights,biases,meta), VELOCITY_RANGE[0]
    if list(meta.get('joints', [])) != rc.NAMES:
        raise ValueError('Policy joint order differs from the I35 joint order.')
    policy = rl_policy.Policy(weights, biases, meta)
    if not np.isclose(policy.dt, 0.02, rtol=0, atol=1e-6):
        raise ValueError('The policy step must be 20 ms.')
    policy.rate = float(policy.rate or 0)
    policy.wn = float(policy.wn or 0)
    if not 0 < policy.rate <= rc.POL_RATE or not 0 < policy.wn <= rc.POL_WN:
        raise ValueError('The policy requires valid joint speed and low-pass limits.')
    for values in (policy.q0, policy.lo, policy.hi):
        if values.shape != (12,) or not np.isfinite(values).all():
            raise ValueError('Invalid policy joint limits or default pose.')
    if np.any(policy.lo > policy.q0) or np.any(policy.q0 > policy.hi):
        raise ValueError('The policy default pose is outside its joint limits.')
    if not np.isfinite([policy.period, policy.scale0]).all() or policy.period <= 0 or policy.scale0 < .05:
        raise ValueError('Invalid gait period or action scale.')
    for field in ('heading_gain', 'heading_max_rate', 'straight_min_vx', 'fade_phase'):
        if field in meta and (type(meta[field]) not in (int, float) or not np.isfinite(meta[field])):
            raise ValueError(f'Invalid {field}.')
    if 'heading_gain' not in meta or 'heading_max_rate' not in meta or meta['heading_max_rate'] < 0:
        raise ValueError('Policy heading control settings are missing or invalid.')
    if policy.clip is not None and (type(policy.clip) not in (int, float)
                                    or not np.isfinite(policy.clip) or policy.clip <= 0):
        raise ValueError('Invalid action clip.')
    vx_min, vx_max = map(float, meta['vx_range'])
    forward = meta.get('forward_vx', (vx_min, vx_max))
    speed = float(forward[0])
    if not vx_min <= speed <= vx_max:
        raise ValueError('The forward speed is outside the policy command range.')
    if not 0 < speed <= float(forward[1]) <= rc.POL_CMD[1, 0]:
        raise ValueError('The policy needs a supported positive forward speed range.')
    return policy, speed
