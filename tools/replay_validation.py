"""Capture actual MJLab states and independently reconstruct deployment inputs."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot.robot_state import RobotState
from policy.observation import ObservationBuilder
from policy.action_processor import ActionProcessor
from policy.onnx_runner import OnnxRunner
from tools.export_onnx import load_actor

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--training-repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.training_repo))
    from src.tasks.velocity.config import thubo_velocity_env_cfg
    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict
    from rsl_rl.models import MLPModel
    from dataclasses import asdict
    from dme_thubo.rl_cfg import dme_thubo_ppo_runner_cfg
    cfg = thubo_velocity_env_cfg(play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
    config = yaml.safe_load((ROOT/'models/rainbow_stand_flat_woimu/model_config.yaml').read_text())
    builder = ObservationBuilder(config)
    processor = ActionProcessor(config)
    runner = OnnxRunner(ROOT/'models/rainbow_stand_flat_woimu/policy.onnx')
    actor = load_actor(args.checkpoint, int(config['observation_dim']))
    rows = {n:[] for n in ['joint_pos','joint_vel','quat','ang_vel','command','step','previous_action','observation','action','target']}
    obs_errors, action_errors, target_errors, pt_errors = [], [], [], []
    try:
        env.reset()
        initial = env.get_observations()
        actor_cfg = asdict(dme_thubo_ppo_runner_cfg().actor)
        import inspect
        actor_cfg = {k:v for k,v in actor_cfg.items() if k in inspect.signature(MLPModel).parameters}
        original_actor = MLPModel(TensorDict(initial, batch_size=[1]), {'actor':['actor']}, 'actor', 12, **actor_cfg)
        original_actor.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['actor_state_dict'], strict=True)
        original_actor.eval()
        for command in [[0,0,0],[0.3,0,0],[0,0.2,0],[0.2,-0.1,0.3]]:
            env.reset()
            builder.reset()
            for _ in range(24):
                term = env.command_manager.get_term('twist')
                term.command[:] = torch.tensor([command])
                observations = env.observation_manager.compute(update_history=True)
                ref_obs = observations['actor'][0].detach().numpy().copy()
                data = env.scene['robot'].data
                state = RobotState(data.joint_pos[0].numpy().copy(),data.joint_vel[0].numpy().copy(),
                                   data.root_link_quat_w[0].numpy().copy(),data.root_link_ang_vel_b[0].numpy().copy(),time.monotonic())
                step = int(env.episode_length_buf[0])
                rebuilt = builder.build(state, command, step)
                with torch.inference_mode():
                    ref_action = original_actor(TensorDict(observations, batch_size=[1]))[0].numpy()
                    pt_action = actor(torch.from_numpy(rebuilt[None]))[0].numpy()
                action = runner(rebuilt)
                obs_errors.append(float(np.max(np.abs(rebuilt-ref_obs))))
                action_errors.append(float(np.max(np.abs(action-ref_action))))
                pt_errors.append(float(np.max(np.abs(pt_action-ref_action))))
                for n,v in zip(rows,[state.joint_pos,state.joint_vel,state.base_quat,state.base_ang_vel,command,step,
                                     builder.previous_action.copy(),ref_obs,ref_action,processor.targets(ref_action)]):
                    rows[n].append(v)
                builder.record_action(ref_action)
                result = env.step(torch.from_numpy(ref_action[None]))
                training_target = env.action_manager.get_term('joint_pos')._processed_actions[0].numpy()
                target_errors.append(float(np.max(np.abs(training_target-processor.targets(ref_action)))))
                if bool(result[2][0]) or bool(result[3][0]):
                    builder.reset()
        report = {'samples':len(obs_errors), 'commands':4, 'max_observation_error':max(obs_errors),
                  'max_original_actor_vs_export_actor_error':max(pt_errors),'max_onnx_action_error':max(action_errors),
                  'max_target_error':max(target_errors), 'source':'actual MJLab CPU simulation, environment index 0',
                  'tolerance':1e-4}
        assert max(obs_errors) < 1e-5 and max(action_errors) < 1e-4 and max(pt_errors) < 1e-4 and max(target_errors) < 1e-6, report
        out = ROOT/'tests/data'; out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'training_replay.npz', **{n:np.asarray(v) for n,v in rows.items()})
        (out/'replay_report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    finally:
        env.close()

if __name__ == '__main__': main()
