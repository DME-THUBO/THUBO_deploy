import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import onnx
import torch
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy.onnx_runner import OnnxRunner
from tools.inspect_checkpoint import inspect

ROOT = Path(__file__).resolve().parents[1]

def load_actor(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['actor_state_dict']
    expected = {'distribution.std_param', *[f'mlp.{i}.{p}' for i in (0,2,4) for p in ('weight','bias')]}
    if set(state) != expected:
        raise ValueError('Unsupported actor keys; investigate normalization/architecture')
    actor = torch.nn.Sequential(torch.nn.Linear(47,256), torch.nn.ELU(), torch.nn.Linear(256,128), torch.nn.ELU(), torch.nn.Linear(128,12))
    actor.load_state_dict({k.removeprefix('mlp.'):v for k,v in state.items() if k.startswith('mlp.')}, strict=True)
    return actor.eval()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--training-repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.training_repo))
    from dme_thubo.robot import JOINT_NAMES, get_robot_cfg
    import mujoco
    from src.tasks.velocity.config import thubo_velocity_env_cfg
    from dme_thubo.rl_cfg import dme_thubo_ppo_runner_cfg
    cfg = thubo_velocity_env_cfg(play=True)
    if list(cfg.observations['actor'].terms) != ['joint_pos','joint_vel','base_ang_vel','projected_gravity','last_action','command','gait_phase']:
        raise ValueError('Observation source changed')
    model = mujoco.MjModel.from_xml_path(str(args.training_repo/'mjcf/THUBO.xml'))
    robot = get_robot_cfg()
    defaults = [robot.init_state.joint_pos[n] for n in JOINT_NAMES]
    limits = [model.joint(n).range.tolist() for n in JOINT_NAMES]
    out = ROOT/'models/dme_thubo_flat_velocity'
    out.mkdir(parents=True, exist_ok=True)
    config = {'observation_dim':47, 'action_dim':12, 'joint_names':list(JOINT_NAMES), 'default_joint_pos':defaults,
              'joint_limits':limits, 'action_scale':0.35, 'action_clip':dme_thubo_ppo_runner_cfg().clip_actions,
              'policy_dt':0.02, 'gait_period':0.8, 'normalization':'identity', 'history':0,
              'observation_terms':{'joint_pos_rel':[0,12], 'joint_vel_rel':[12,24], 'base_ang_vel':[24,27],
                                   'projected_gravity':[27,30], 'last_action':[30,42], 'command':[42,45], 'gait_phase':[45,47]}}
    if config['action_clip'] is not None:
        raise ValueError('Wrapper action clipping now requires adaptation')
    (out/'model_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (ROOT/'config/robot.yaml').write_text(yaml.safe_dump({'joint_names':list(JOINT_NAMES), 'mapping':'identity_mock_only', 'hardware_calibrated':False}))
    actor = load_actor(args.checkpoint)
    torch.onnx.export(actor, torch.zeros(1,47), str(out/'policy.onnx'), input_names=['observation'], output_names=['action'], opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(out/'policy.onnx'))
    runner = OnnxRunner(out/'policy.onnx')
    samples = np.random.default_rng(42).normal(size=(256,47)).astype(np.float32)
    with torch.inference_mode():
        ref = actor(torch.from_numpy(samples)).numpy()
    actual = np.stack([runner(o) for o in samples])
    error = np.abs(ref-actual)
    assert error.max() < 1e-4
    for _ in range(20): runner(samples[0])
    times = []
    for _ in range(200):
        t = time.perf_counter(); runner(samples[0]); times.append((time.perf_counter()-t)*1000)
    info = {'checkpoint':str(args.checkpoint.resolve()), 'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'training_commit':subprocess.check_output(['git','-C',str(args.training_repo),'rev-parse','HEAD'],text=True).strip(),
            'training_worktree_status':subprocess.check_output(['git','-C',str(args.training_repo),'status','--short'],text=True),
            'training_torch_version':'unknown: not recorded in checkpoint; original environment unavailable',
            'versions':{n:importlib.metadata.version(n) for n in ['torch','onnx','onnxruntime','mjlab','rsl-rl-lib','numpy']},
            'inspection':inspect(args.checkpoint), 'random_validation':{'samples':256,'max_abs_error':float(error.max()),'mean_abs_error':float(error.mean())},
            'latency_ms':{'mean':float(np.mean(times)), 'p99':float(np.percentile(times,99))}}
    (out/'export_info.json').write_text(json.dumps(info, indent=2))
    (out/'SHA256SUMS').write_text(''.join(hashlib.sha256((out/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in ['policy.onnx','model_config.yaml','export_info.json']))
    print(json.dumps(info, indent=2))

if __name__ == '__main__': main()
