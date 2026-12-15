"""Turn a checkpoint of the reinforcement-learning repository (THUBO_rl_mjlab, RSL-RL PPO) into the small file the robot
runs: POLICY/<name>.npz with the actor weights and everything the robot-side code (HARDWARE/rl_policy.py) must know
about the observation and the action. Run with the Python of the MJLab environment (it needs torch and mjlab):

  <mjlab python> SOURCE/export_policy.py <model_N.pt> [out.npz] [--servo real|ideal] [--fixture SECONDS] [--vx 0.3]

--servo says which servo model the checkpoint was trained with (DME_THUBO_SERVO of the repository): 'real' = speed limit,
torque falling with speed, command latency, randomised robot; 'slow' = 'gentle' with a 2 s step cycle and joint targets limited to 1.5 rad/s; 'gentle' = the same with filtered targets, a 1.0 s step and
penalties on jumping targets (after the first walk on the robot); 'ideal' = the unlimited actuator of the first runs. It is
written into the file, and logikTHubo warns before an 'ideal' policy goes to the real robot.

--fixture also replays the policy in the training simulator and stores what that simulator fed the policy next to the
raw joint / IMU values (CHECKS/I35/policy_fixture.npz): SOURCE/pi_test.py rebuilds the observation from the raw values
with the robot-side code and must get the same numbers.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

FINAL = Path(__file__).resolve().parents[1]
LAYOUT = ['joint_pos', 'joint_vel', 'base_ang_vel', 'projected_gravity', 'last_action', 'command', 'gait_phase']      # what HARDWARE/rl_policy.py builds, in this order


def repo_of(ckpt):
    for p in Path(ckpt).resolve().parents:
        if (p / 'dme_thubo').is_dir() and (p / 'src' / 'tasks').is_dir():
            return p
    raise SystemExit('체크포인트 위쪽 폴더에서 강화학습 저장소(dme_thubo, src/tasks)를 찾지 못했습니다. --repo 로 알려 주세요.')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('checkpoint'); ap.add_argument('out', nargs='?'); ap.add_argument('--repo'); ap.add_argument('--task', default='THUBO-Flat-Velocity')
    ap.add_argument('--servo', default='real', choices=('real', 'gentle', 'slow', 'ideal')); ap.add_argument('--fixture', type=float, default=0.); ap.add_argument('--vx', type=float, default=0.3); ap.add_argument('--fixture-out'); a = ap.parse_args()
    ckpt = Path(a.checkpoint).resolve(); repo = Path(a.repo).resolve() if a.repo else repo_of(ckpt)
    os.environ.setdefault('DME_THUBO_MODEL', 'i35'); os.environ['DME_THUBO_SERVO'] = a.servo; os.chdir(repo); sys.path.insert(0, str(repo))
    import torch, mujoco
    import src.tasks  # noqa: F401  (registers the tasks)
    from mjlab.tasks.registry import load_env_cfg
    from dme_thubo.robot import JOINT_NAMES, MJCF_PATH, get_robot_cfg
    from dme_thubo.rl_cfg import dme_thubo_ppo_runner_cfg
    clip = dme_thubo_ppo_runner_cfg().clip_actions

    c = torch.load(ckpt, map_location='cpu', weights_only=False); sd = c['actor_state_dict']
    keys = sorted(k for k in sd if k.startswith('mlp.') and k.endswith('.weight'))
    W = [sd[k].numpy().astype(np.float32) for k in keys]; B = [sd[k.replace('weight', 'bias')].numpy().astype(np.float32) for k in keys]
    if [k for k in sd if 'normal' in k.lower()]:
        raise SystemExit('이 체크포인트는 관측 정규화를 씁니다: rl_policy.py가 아직 다루지 않습니다.')

    cfg = load_env_cfg(a.task, play=True); terms = cfg.observations['actor'].terms
    if list(terms) != LAYOUT:
        raise SystemExit(f'관측 구성이 실행부와 다릅니다: {list(terms)} (실행부: {LAYOUT})')
    act = cfg.actions['joint_pos']; dt = cfg.decimation * cfg.sim.mujoco.timestep; cmd_p = terms['command'].params; tw = cfg.commands['twist']
    robot = get_robot_cfg(); init = robot.init_state.joint_pos; q0 = [float(init[n]) for n in JOINT_NAMES]; pd = robot.articulation.actuators[0]
    m = mujoco.MjModel.from_xml_path(str(MJCF_PATH)); rng = np.array([m.joint(n).range for n in JOINT_NAMES]); mid, half = rng.mean(1), .5 * (rng[:, 1] - rng[:, 0]) * robot.articulation.soft_joint_pos_limit_factor
    if W[0].shape[1] != 47 or W[-1].shape[0] != 12 or not act.use_default_offset:
        raise SystemExit(f'신경망 크기가 예상과 다릅니다: 입력 {W[0].shape[1]}, 출력 {W[-1].shape[0]}')
    meta = dict(task=a.task, servo=a.servo, iteration=int(c.get('iter', -1)), checkpoint=str(ckpt), exported=time.strftime('%Y-%m-%d %H:%M:%S'), layout=LAYOUT, joints=list(JOINT_NAMES), activation='elu',
                default_q=q0, action_scale=float(act.scale), target_filter=float(getattr(act, 'smooth', 1.)), target_rate=getattr(act, 'max_rate', None), target_wn=getattr(act, 'natural_freq', None), action_clip=None if clip is None else float(clip), dt=float(dt), gait_period=float(terms['gait_phase'].params['period']),
                heading_gain=float(cmd_p['gain']), heading_max_rate=float(cmd_p['max_rate']), straight_min_vx=float(getattr(__import__('dme_thubo.mdp', fromlist=['x']), 'STRAIGHT_MIN', .05)),
                q_lo=(mid - half).tolist(), q_hi=(mid + half).tolist(), vx_range=list(tw.ranges.lin_vel_x), forward_vx=list(getattr(tw, 'forward_range', (0.3, tw.ranges.lin_vel_x[1]))),
                train_kp=float(pd.stiffness), train_kd=float(pd.damping), train_effort=float(pd.effort_limit), train_armature=float(pd.armature), train_frictionloss=float(pd.frictionloss))
    out = Path(a.out).resolve() if a.out else FINAL / 'POLICY' / f'thubo_i35_iter{meta["iteration"]}_{a.servo}.npz'; out.parent.mkdir(parents=True, exist_ok=True)
    data = {f'W{i}': w for i, w in enumerate(W)}; data.update({f'b{i}': b for i, b in enumerate(B)})
    np.savez_compressed(out, meta=json.dumps(meta, ensure_ascii=False), **data)

    sys.path.insert(0, str(FINAL / 'HARDWARE')); import rl_policy
    pol = rl_policy.Policy.load(out); net = torch.nn.Sequential(*[x for i in range(len(W)) for x in ([torch.nn.Linear(W[i].shape[1], W[i].shape[0])] + ([torch.nn.ELU()] if i < len(W) - 1 else []))])
    net.load_state_dict({k.replace('mlp.', ''): v for k, v in sd.items() if k.startswith('mlp.')}); x = np.random.default_rng(0).normal(size=(200, 47)).astype(np.float32)
    err = float(np.abs(net(torch.from_numpy(x)).detach().numpy() - np.array([pol.forward(v) for v in x])).max())
    print(f'내보냄: {out}  (학습 {meta["iteration"]}회, 신경망 {[w.shape[1] for w in W] + [12]}, torch와의 최대 차이 {err:.1e})')
    if err > 1e-4:
        raise SystemExit('numpy 신경망이 torch와 다릅니다.')
    if a.fixture <= 0:
        return

    # ---- the same policy in the training simulator, straight ahead at --vx ----
    from mjlab.envs import ManagerBasedRlEnv
    from dme_thubo import mdp as task_mdp
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    r = tw.ranges; r.lin_vel_x = (a.vx, a.vx); r.lin_vel_y = (0., 0.); r.ang_vel_z = (0., 0.); tw.rel_standing_envs = 0.; tw.rel_forward_envs = 1.
    if hasattr(tw, 'forward_range'):
        tw.forward_range = (a.vx, a.vx)
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode == 'reset'}; cfg.observations['actor'].enable_corruption = False      # the nominal robot, exact sensors
    cfg.scene.num_envs = 1; dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'; env = ManagerBasedRlEnv(cfg=cfg, device=dev); net = net.to(dev)
    obs, _ = env.reset(); rb = env.scene['robot']; soles = SceneEntityCfg('robot', geom_names=('left_sole_collision', 'right_sole_collision')); soles.resolve(env.scene)
    rec = {k: [] for k in ('obs', 'act', 'q', 'dq', 'quat', 'gyro', 'cmd', 'root', 'gap', 'up_z')}
    for k in range(int(round(a.fixture / dt))):
        o = obs['actor']
        with torch.no_grad():
            u = net(o) if clip is None else net(o).clamp(-clip, clip)
        rec['obs'].append(o[0].cpu().numpy()); rec['act'].append(u[0].cpu().numpy()); rec['q'].append(rb.data.joint_pos[0].cpu().numpy()); rec['dq'].append(rb.data.joint_vel[0].cpu().numpy())
        rec['quat'].append(env.scene['robot/imu_quat'].data[0].cpu().numpy()); rec['gyro'].append(env.scene['robot/imu_gyro'].data[0].cpu().numpy())
        rec['cmd'].append(env.command_manager.get_command('twist')[0].cpu().numpy()); rec['root'].append(rb.data.root_link_pos_w[0].cpu().numpy())
        rec['gap'].append(float(task_mdp.sole_gap(env, soles)[0])); rec['up_z'].append(float(-task_mdp.imu_gravity(env)[0, 2]))
        obs, _, term, trunc, _ = env.step(u)
        if bool(term[0]) or bool(trunc[0]):
            print(f'  {k * dt:.2f}초에 에피소드가 끝났습니다 (넘어짐 또는 종료 조건)'); break
    rec = {k: np.array(v) for k, v in rec.items()}; n = len(rec['obs']); root = rec['root']
    fx = Path(a.fixture_out).resolve() if a.fixture_out else FINAL / 'CHECKS' / 'I35' / 'policy_fixture.npz'; fx.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fx, policy=out.name, vx=a.vx, dt=dt, **rec)
    tilt = np.rad2deg(np.arccos(np.clip(rec['up_z'], -1, 1)))
    print(f'학습 시뮬레이터 재생 {n * dt:.1f}초, 명령 {a.vx} m/s: 전진 {root[-1, 0] - root[0, 0]:+.2f} m (평균 {(root[-1, 0] - root[0, 0]) / (n * dt):.2f} m/s), 옆 {root[-1, 1] - root[0, 1]:+.2f} m, '
          f'최대 기울기 {tilt.max():.1f}°, 발바닥 간격 최소 {1000 * rec["gap"].min():.1f} mm  →  {fx}')
    env.close()


if __name__ == '__main__':
    main()
