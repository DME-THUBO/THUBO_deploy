"""logikTHubo: THUBO I30 / I33 / I35 제어 프로그램.

버튼·키보드로 보행 동작을 골라 화면의 시뮬레이션으로 재생하고, 서보 버스에 연결해 "서기"를 누른 뒤에는
같은 동작표를 실기 로봇(FEETECH STS3250 12개)에 100 Hz 위치 명령으로 보낸다. 영점 설정/보정 창 포함.

실행: 바탕화면의 "logikTHubo" 바로가기, 또는
      E:\\thubo_env\\Scripts\\python.exe logikTHubo.py
"""
import json, os, sys, threading, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'SOURCE')); sys.path.insert(0, str(HERE / 'HARDWARE'))
import mujoco as mj
import thubo_walk as w
import servo_bus as sb
import robot_core as rc
import pi_client as pc
import bno085_rvc as rvc
import rl_policy
import lang

APP = 'logikTHubo'
MOTIONS = [('walk_forward', '전진', 'Up'), ('walk_slow_first_trial', '저속 전진', 'w'), ('turn_left', '좌회전', 'Left'),
           ('turn_right', '우회전', 'Right'), ('step_in_place', '제자리 걸음', 'space'), ('walk_backward', '후진', 'Down')]
KEYTEXT = {'Up': '↑', 'Down': '↓', 'Left': '←', 'Right': '→', 'space': 'Space', 'w': 'W'}
CAL_PATH = HERE / 'HARDWARE' / 'calibration.json'
CAL_BACKUP = HERE / 'HARDWARE' / 'calibration_before_imu_zero.json'
SIDE_KO = {'left': '왼', 'right': '오른'}
JOINT_KO = {'hip_yaw': '고관절 yaw', 'hip_roll': '고관절 roll', 'hip_pitch': '고관절 pitch', 'knee_pitch': '무릎', 'ankle_pitch': '발목 pitch', 'ankle_roll': '발목 roll'}
JOINT_HINT = {'hip_yaw': '발끝이 왼쪽으로 돈다', 'hip_roll': '다리가 왼쪽으로 간다', 'hip_pitch': '다리가 뒤로 간다',
              'knee_pitch': '무릎이 굽는다 (정강이가 뒤로)', 'ankle_pitch': '발끝이 아래로 내려간다', 'ankle_roll': '발 왼쪽 가장자리가 올라간다'}
MAX_STEP, QUEUE_MAX = rc.MAX_STEP, rc.QUEUE_MAX


SETTINGS = HERE / 'logikTHubo_settings.json'
POLICY_ARMATURE = .005                                     # kg m2, rotor inertia at the joint in the policy preview. The first policy was trained and previewed with 0.04 and looked
                                                           # fine; on the robot it shook (2026-12-15), and the simulation shows the same shaking only at 0.002-0.005
POLICY_TORQUE = .825                                       # share of the nominal servo torque in the policy preview: middle of the 0.65-1.0 the training draws from
COUNT = 2 * np.pi / 4096                                   # rad per servo count
SERVO = dict(speed=rc.SERVO_SPEED, dead=rc.SERVO_DEAD)     # what the real servos are set to (counts/s, counts): the servos on screen behave the same
POLICY_DIR = HERE / 'POLICY'        # walking policies from reinforcement learning (SOURCE/export_policy.py), for the I35 body
RL_PYTHON = Path(os.environ.get('THUBO_RL_PYTHON') or Path.home() / 'miniforge3' / 'envs' / 'THUBO_mjlab' / 'python.exe')      # the MJLab environment's Python, to turn a checkpoint (.pt) into a policy file
BASE_WIDTH = 125         # foot spacing (mm) of the tables directly in MOTION/; other spacings live in MOTION/w<mm>/ (SOURCE/make_widths.py)
# Which hip links are on the robot. Each body has its own MuJoCo model and its own motion tables: the hip axes sit in different
# places (I30 roll/pitch axes 39/71 mm from the centre, I33 everything on one line at 55 mm), so the tables are not interchangeable.
VARIANTS = {'I30': dict(label='I30 고관절', model=HERE / 'MODEL' / 'thubo_i30.xml', motion=HERE / 'MOTION', base=BASE_WIDTH),
            'I33': dict(label='I33 고관절', model=HERE / 'MODEL_I33' / 'thubo_i33.xml', motion=HERE / 'MOTION_I33', base=None),
            # I35 = I33 with the reshaped upper hip frames L1/R1 (GitHub tag RAINBOW2-I35-L1-R1): same joint centres as I33, own model and tables
            # with the feet the robot has (sole 160 x 88 mm; the learned walks are trained on these), and with the I40 feet (CAD/I40_foot) once they are printed and fitted
            'I35': dict(label='I35 · 기존 발', model=HERE / 'MODEL_I35_FOOT88' / 'thubo_i35.xml', motion=HERE / 'MOTION_I35_FOOT88', base=None, kp=60., kd=1.68),
            'I40': dict(label='I35 · I40 발', model=HERE / 'MODEL_I35' / 'thubo_i35.xml', motion=HERE / 'MOTION_I35', base=None, kp=60., kd=1.68)}      # the servo the I35 tables are built for (SOURCE/make_widths.py, from the robot's logs of 2026-12-15)


def motion_dir(mm, var='I30'):
    V = VARIANTS[var]; return V['motion'] if mm == V['base'] else V['motion'] / f'w{mm}'


def widths(var='I30'):
    V = VARIANTS[var]
    extra = [int(d.name[1:]) for d in V['motion'].glob('w*') if d.name[1:].isdigit() and all((d / f'{n}.npz').exists() for n, _, _ in MOTIONS)]
    return sorted(([V['base']] if V['base'] else []) + extra)


def variants():
    return [v for v, V in VARIANTS.items() if V['model'].exists() and widths(v)]


def wkey(var):
    return 'width_mm' if var == 'I30' else f'width_mm_{var}'      # the chosen foot spacing is remembered per body


def load_motions(mm=BASE_WIDTH, var='I30'):
    out = {}
    for name, _, _ in MOTIONS:
        path = motion_dir(mm, var) / f'{name}.npz'
        if not path.exists() and name == 'turn_right' and var == 'I30' and mm == BASE_WIDTH:
            w.save_reference(w.plan(w.Gait(n_steps=12, step=0.0, turn=-np.deg2rad(8)), verbose=False), path)
        m = np.load(path)
        out[name] = dict(t=m['t'], qcmd=m['qcmd'], qref=m['qref'], wl=m['wl'])
    return out


def load_settings():
    s = dict(variant='I35', scale_left=1.0, scale_right=1.0, scale_for=0, pi_addr='', pi_mac='', port='', imu_fb=True, imu_gain=0.5, imu_port='', imu_head=True, servo_speed=rc.SERVO_SPEED, servo_dead=rc.SERVO_DEAD, feet_for=0)
    try:
        s.update(json.loads(SETTINGS.read_text(encoding='utf8')))
    except Exception:
        pass
    if s.get('scale_for', 0) < 2:                            # the I35 tables of 2026-12-15 are built for the servo as logged: 1.0 is the right setting now
        s['scale_note'] = (s['scale_left'], s['scale_right']) != (1.0, 1.0); s.update(scale_left=1.0, scale_right=1.0, scale_for=2)
    if s.get('feet_for', 0) < 1:                             # 'I35' meant the I40 feet for a day; it is the robot as it stands again, the I40 feet are their own entry
        s['feet_note'] = s['variant'] == 'I35'; s['feet_for'] = 1
    if s['variant'] not in variants():
        s['variant'] = 'I30'
    for var in variants():
        have = widths(var)
        if s.get(wkey(var)) not in have:
            s[wkey(var)] = 135 if 135 in have else have[0]        # 125 mm let the real feet touch
    return s


def load_cal():
    return json.loads(CAL_PATH.read_text(encoding='utf-8-sig'))


def id_text(ids):
    ids = sorted(ids); return f'{ids[0]}~{ids[-1]}' if len(ids) > 2 and ids == list(range(ids[0], ids[-1] + 1)) else ', '.join(map(str, ids))


class LiveSim:
    """Same servo surrogate and IMU feedback as thubo_walk.simulate, advanced one 10 ms command at a time."""
    def __init__(self, motions, cap=2.45, model=None, kp=80., kd=1.5):
        self.p = w.Plant(cap=cap, kp=kp, kd=kd); self.fb = w.Feedback()      # kp, kd = the servo the motion set was built for
        self.m = mj.MjModel.from_xml_path(str(model or VARIANTS['I30']['model'])); self.d = mj.MjData(self.m)
        self.pel = self.m.body('pelvis').id; self.lo, self.hi = self.m.jnt_range[1:, 0].copy(), self.m.jnt_range[1:, 1].copy()
        self.sub = int(round(0.01 / self.m.opt.timestep)); self.queue = []; self.table_servo = (self.m.dof_armature[6:].copy(), self.m.dof_frictionloss[6:].copy(), cap); self.use(motions)

    def use(self, motions):
        """Switch to another motion set (other foot spacing): new standing pose, robot back at the start."""
        self.motions = motions; self.stand_q = motions['walk_forward']['qref'][0].copy(); self.stand_cmd = motions['walk_forward']['qcmd'][0].copy(); self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d); self.d.qpos[:] = self.stand_q; mj.mj_forward(self.m, self.d)
        self.servo = self.stand_cmd.copy(); self.pending = []; self.u = np.zeros(12); self.sp = self.stand_cmd.copy(); self.table = False
        self.current = None; self.k = 0; self.queue.clear(); self.fallen = False; self.last_cmd = self.stand_cmd.copy(); self.tilt = 0.
        self.walk = None; self.walk_cmd = np.zeros(3); self.walk_quit = False; self.servo_of()

    def start_policy(self, pol, cmd, seconds):
        """Walk with a learned policy (rl_policy.Walk, the same sequence the robot runs). False when the robot is busy or down."""
        if self.fallen or self.current or self.queue or self.walk:
            return False
        self.walk = rl_policy.Walk(pol, self.last_cmd, self.stand_cmd, seconds); self.walk_cmd = np.asarray(cmd, float); self.walk_quit = False; self.servo_of(pol); return True

    def servo_of(self, pol=None):
        """The servo of the tables (pol None), or the one for a policy walk: gear friction of the training model, the middle of the
        torque range of the training, and a rotor inertia of at most POLICY_ARMATURE. Stiffness, speed limit and the 20 ms latency
        stay those fitted to the robot's logs."""
        arm, fl, cap = self.table_servo if pol is None else (min(pol.meta.get('train_armature', POLICY_ARMATURE), POLICY_ARMATURE), pol.meta.get('train_frictionloss', self.table_servo[1]), POLICY_TORQUE * pol.meta.get('train_effort', self.table_servo[2] / POLICY_TORQUE))
        self.m.dof_armature[6:] = arm; self.m.dof_frictionloss[6:] = fl; self.p.cap = float(cap)

    def sense(self):
        d = self.d; R = d.xmat[self.pel].reshape(3, 3)
        return d.qpos[7:].copy(), d.qvel[3:6].copy(), rl_policy.gravity(np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1))), float(np.arctan2(R[1, 0], R[0, 0]))

    def enqueue(self, name):
        if not self.fallen and not self.walk and len(self.queue) < QUEUE_MAX:
            self.queue.append(name)

    def step(self):
        """Advance one command period. Returns the joint command (rad) issued in this period."""
        m, d, p, fb = self.m, self.d, self.p, self.fb
        if self.walk is not None:                            # a learned policy drives the joints: no table, no table feedback
            if not self.fallen:
                self.last_cmd = self.walk.tick(self.sense, self.walk_cmd, self.walk_quit).copy(); self.last_wl = .5; self.advance(self.last_cmd)
            if self.fallen or self.walk.done:
                self.walk = None; self.servo_of()
            return self.last_cmd
        if self.current is None and self.queue and not self.fallen:
            self.current = self.queue.pop(0); self.k = 0
        if self.current:
            mo = self.motions[self.current]; cmd = mo['qcmd'][self.k].copy(); wl = float(mo['wl'][self.k]); self.k += 1; self.table = True
            if self.k >= len(mo['t']):
                self.current = None
        else:
            cmd = self.stand_cmd.copy(); wl = .5; self.table = False
        self.last_cmd = cmd.copy(); self.last_wl = wl
        R = d.xmat[self.pel].reshape(3, 3); roll = np.arctan2(R[2, 1], R[2, 2]); pitch = np.arcsin(np.clip(-R[2, 0], -1, 1)); gx, gy = d.qvel[3:5]
        for leg, wt in enumerate((wl, 1 - wl)):
            o = 6 * leg; c = lambda v: float(np.clip(v, -fb.max_offset, fb.max_offset))
            cmd[o + w.AP] += c(wt * (fb.ankle_p * pitch + fb.ankle_d * gy)); cmd[o + w.AR] += c(wt * (fb.ankle_p * roll + fb.ankle_d * gx))
            cmd[o + w.HP] += c(fb.hip_p * pitch); cmd[o + w.HR] += c(fb.hip_p * roll)
        self.advance(cmd)
        return self.last_cmd

    def advance(self, cmd, speed=None, dead=None):
        """10 ms of physics with the joint command `cmd` (rad) going to the servo surrogate as it is. The servo's own speed
        limit and dead zone (SERVO) as on the robot: its inner goal moves towards the command no faster than the limit
        (lifted while a table plays, robot_core.TABLE_SPEED), and within the dead zone of it the servo does not correct.
        speed (counts/s, 0 = none), dead (counts): what the servos hold in their registers, where a servo bus drives this robot."""
        m, d, p = self.m, self.d, self.p
        if speed is None:
            speed = 0 if self.table and self.walk is None else SERVO['speed']
        step = speed * COUNT * m.opt.timestep if speed else np.inf; dead = (SERVO['dead'] if dead is None else dead or 0) * COUNT
        cmd = np.clip(np.round(np.asarray(cmd, float) * 4096 / (2 * np.pi)) * 2 * np.pi / 4096, self.lo, self.hi)
        self.pending.append((d.time + p.delay, cmd))
        for _ in range(self.sub):
            while self.pending and self.pending[0][0] <= d.time + 1e-9:
                self.servo = self.pending.pop(0)[1]
            self.sp += np.clip(self.servo - self.sp, -step, step); err = self.sp - d.qpos[7:]
            want = p.kp * np.where(np.abs(err) > dead, err, 0.) - p.kd * d.qvel[6:]
            cap = np.minimum(p.cap, np.maximum(0, p.stall * (1 - np.minimum(np.abs(d.qvel[6:]) / p.w0, 1))))
            cap = np.where(want * d.qvel[6:] < 0, p.cap, cap)
            self.u += (1 - np.exp(-m.opt.timestep / p.lag)) * (np.clip(want, -cap, cap) - self.u); self.u = np.clip(self.u, -cap, cap)
            d.ctrl[:] = self.u; mj.mj_step(m, d)
        self.tilt = float(np.rad2deg(np.arccos(np.clip(d.xmat[self.pel][8], -1, 1))))
        if d.qpos[2] < .25 or self.tilt > 40:
            self.fallen = True; self.current = None; self.queue.clear()

    def yaw_deg(self):
        x = self.d.xmat[self.pel]; return float(np.rad2deg(np.arctan2(x[3], x[0])))


def leg_ik(m, q0, yaw=0., lift=(0., 0.), roll=0.):
    """Joint angles (12) for the pose q0 (19 numbers) after the pelvis is turned by `yaw` about the vertical through the
    middle of the feet, rolled by `roll` (+ = right side down) about its forward axis through the middle of the two hip
    joints, and the soles (left, right) are raised by `lift` m towards the pelvis. The soles stay flat where they are."""
    d = mj.MjData(m); d.qpos[:] = q0; mj.mj_forward(m, d); sid = [m.site('left_sole').id, m.site('right_sole').id]
    tp = [d.site_xpos[i] + [0, 0, lift[k]] for k, i in enumerate(sid)]; tR = [d.site_xmat[i].reshape(3, 3).copy() for i in sid]
    c = (tp[0] + tp[1]) / 2; cz, sz = np.cos(yaw), np.sin(yaw); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    pel = m.body('pelvis').id; quat = np.empty(4); mj.mju_mat2Quat(quat, np.ascontiguousarray(Rz @ d.xmat[pel].reshape(3, 3)).ravel())
    pos = c + Rz @ (q0[:3] - c); pos[2] = q0[2]; d.qpos[:3] = pos; d.qpos[3:7] = quat
    if roll:                                                 # about the pelvis' own forward axis, the point between the hip joints stays
        mj.mj_forward(m, d); R = d.xmat[pel].reshape(3, 3).copy(); h = (d.xanchor[m.joint('left_hip_roll').id] + d.xanchor[m.joint('right_hip_roll').id]) / 2
        cr, sr = np.cos(roll), np.sin(roll); Rx = R @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]) @ R.T
        mj.mju_mat2Quat(quat, np.ascontiguousarray(Rx @ R).ravel()); d.qpos[:3] = h + Rx @ (d.qpos[:3] - h); d.qpos[3:7] = quat
    for _ in range(40):
        mj.mj_forward(m, d); worst = 0.
        for leg, i in enumerate(sid):
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mj.mj_jacSite(m, d, jp, jr, i); E = tR[leg] @ d.site_xmat[i].reshape(3, 3).T
            e = np.concatenate([tp[leg] - d.site_xpos[i], .5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]); col = slice(6 + 6 * leg, 12 + 6 * leg)
            d.qpos[7 + 6 * leg:13 + 6 * leg] += np.linalg.lstsq(np.vstack([jp[:, col], jr[:, col]]), e, rcond=None)[0]; worst = max(worst, float(np.abs(e).max()))
        if worst < 1e-10:
            break
    q = d.qpos[7:].copy()
    if worst > 1e-6 or np.any(q < m.jnt_range[1:, 0] + np.deg2rad(1.)) or np.any(q > m.jnt_range[1:, 1] - np.deg2rad(1.)):
        raise ValueError('이 자세는 관절 범위를 벗어납니다.')
    return q


def lean_fix(m, stand_q, pitch_deg, roll_deg):
    """Joint offsets (12, rad) that stand the pelvis upright when the IMU found it leaning pitch_deg forward and roll_deg to
    the right in the stand pose. Forward/back lean goes to the two hip pitch joints (the trunk is turned back, the legs stay).
    Sideways the pelvis is rolled back about the middle of the hip joints (110 mm apart on I33/I35, whatever the foot
    spacing) with both soles flat where they stand: the hip roll joints turn by the lean and the legs change length by
    +-(half the hip spacing) x sin(lean), which the leg inverse kinematics works out on the model."""
    fix = leg_ik(m, stand_q, roll=-np.deg2rad(roll_deg)) - stand_q[7:] if roll_deg else np.zeros(12)
    fix[[rc.HP, 6 + rc.HP]] += np.deg2rad(pitch_deg)                 # hip pitch + turns the trunk back
    return fix


class TrunkWindow:
    """IMU 몸통 영점: 서 있는 로봇의 몸통을 버튼이나 IMU 값으로 기울여 똑바로 세운 뒤, 그 자세를 영점으로 저장한다.
    Leaning is done by moving the zeros (robot_core.Hardware.set_shift), so nothing is written until "save"."""
    STEP = ('0.2', '0.5', '1.0', '2.0'); LIMIT = (25., 8.)      # forward/back by the hip pitch joints, sideways by the leg lengths
    CHUNK = 6.; SURE = 5.        # deg: the automatic levelling moves this much at a time; a larger total is saved only after the user looked

    def __init__(self, app, one_press=False):
        tk, ttk = app.tk, app.ttk; self.app = app; self.hw = app.hw; self.P = 0.; self.R = 0.; self.auto = None; self.title = f'{APP} · IMU 몸통 영점'; self.one_press = one_press
        self.win = win = tk.Toplevel(app.root); win.title(self.title); win.configure(bg=app.BG); win.resizable(False, False); S = ('Malgun Gothic', 9); F = ('Malgun Gothic', 10)
        ttk.Label(win, wraplength=470, font=S, foreground='#9fb3c8', justify='left', text=(
            '로봇이 평평한 바닥에 두 발로 서 있고 손을 뗀 상태에서 씁니다.\n'
            '① "IMU로 자동 맞춤": IMU가 잰 기울기가 0이 될 때까지 몸통을 움직입니다 (IMU 보드가 골반에 평평하게 붙어 있어야 맞습니다).\n'
            '② 화살표 버튼: 눈으로 보면서 몸통을 직접 기울입니다.\n'
            '③ 똑바로 섰으면 "이 자세를 영점으로 저장". 저장하지 않고 닫으면 원래 자세로 돌아갑니다.')).grid(row=0, column=0, columnspan=3, padx=10, pady=(8, 6), sticky='w')
        self.l_imu = ttk.Label(win, text='', font=('Malgun Gothic', 11, 'bold')); self.l_imu.grid(row=1, column=0, columnspan=3, padx=10, sticky='w')
        self.l_fix = ttk.Label(win, text='', font=F); self.l_fix.grid(row=2, column=0, columnspan=3, padx=10, pady=(2, 6), sticky='w')
        pad = ttk.Frame(win); pad.grid(row=3, column=0, padx=10, pady=4, sticky='w'); B = lambda text, cmd, r, c: ttk.Button(pad, text=text, width=13, style='S.TButton', takefocus=0, command=cmd).grid(row=r, column=c, padx=2, pady=2)
        B('▲ 앞으로', lambda: self.jog(-1, 0), 0, 1); B('◀ 왼쪽으로', lambda: self.jog(0, 1), 1, 0); B('오른쪽으로 ▶', lambda: self.jog(0, -1), 1, 2); B('▼ 뒤로', lambda: self.jog(1, 0), 2, 1)
        side = ttk.Frame(win); side.grid(row=3, column=1, padx=10, sticky='n')
        ttk.Label(side, text='한 번에', font=F).grid(row=0, column=0, sticky='w'); self.step = tk.StringVar(value='0.5')
        ttk.Combobox(side, textvariable=self.step, values=list(self.STEP), width=4, state='readonly').grid(row=0, column=1, padx=4); ttk.Label(side, text='°', font=F).grid(row=0, column=2)
        ttk.Button(side, text='IMU로 자동 맞춤', style='S.TButton', takefocus=0, command=self.start_auto).grid(row=1, column=0, columnspan=3, pady=(8, 2), sticky='we')
        ttk.Button(side, text='처음 자세로', style='S.TButton', takefocus=0, command=self.reset).grid(row=2, column=0, columnspan=3, pady=2, sticky='we')
        self.msg = tk.StringVar(value=''); ttk.Label(win, textvariable=self.msg, wraplength=470, font=S, foreground='#ffd27f', justify='left').grid(row=4, column=0, columnspan=3, padx=10, pady=(4, 2), sticky='w')
        tk.Button(win, text='이 자세를 영점으로 저장', bg='#2e7d32', fg='white', activebackground='#388e3c', activeforeground='white', font=('Malgun Gothic', 10, 'bold'), relief='flat', bd=0, takefocus=0,
                  command=self.save).grid(row=5, column=0, columnspan=3, padx=10, pady=(4, 10), ipady=5, sticky='we')
        win.protocol('WM_DELETE_WINDOW', self.close); self.tick()
        if one_press:                                        # "IMU 자동 영점" of the main panel: level by the IMU, save, done
            self.start_auto()

    def moved(self):
        """What the trunk has been moved by, in words."""
        f = lambda v, plus, minus: f'{plus if v > 0 else minus} {abs(v):.1f}°'
        return f'{f(self.P, "뒤로", "앞으로")}, {f(self.R, "왼쪽으로", "오른쪽으로")}'

    def counts(self):
        cal = load_cal(); fix = lean_fix(self.app.sim.m, self.app.sim.stand_q, self.P, self.R)
        return [int(round(cal['joints'][n]['direction'] * fix[i] * 4096 / (2 * np.pi))) for i, n in enumerate(w.NAMES)], fix

    def apply(self):
        try:
            c, _ = self.counts(); self.hw.set_shift(c); return True
        except Exception as e:
            self.msg.set(str(e)); return False

    def jog(self, dp, dr):
        """dp, dr = change of the lean being corrected, in steps: the trunk moves back for +dp and to the left for +dr."""
        if self.auto is not None:
            return
        st = float(self.step.get()); P, R = self.P + dp * st, self.R + dr * st
        if abs(P) > self.LIMIT[0] or abs(R) > self.LIMIT[1]:
            self.msg.set(f'앞뒤 ±{self.LIMIT[0]:.0f}°, 좌우 ±{self.LIMIT[1]:.0f}° 까지만 움직입니다. 저장한 뒤에는 그 자세에서 다시 움직일 수 있습니다.'); return
        old = (self.P, self.R); self.P, self.R = P, R
        if not self.apply():
            self.P, self.R = old
        else:
            self.msg.set('')

    def reset(self):
        self.auto = None; self.P = self.R = 0.; self.apply(); self.msg.set('처음 자세로 돌아갑니다.')

    def start_auto(self):
        if self.auto is not None:
            return
        self.auto = dict(n=0, old=(self.hw.trim_res or {}).get('t'), t0=time.time(), wait=0.); self.msg.set('IMU로 재는 중… (IMU 방향을 아직 못 맞췄으면 먼저 몸통을 앞으로 8° 숙였다 돌아옵니다)')
        try:
            self.hw.imu_trim()
        except Exception as e:
            self.auto = None; self.one_press = False; self.msg.set(str(e))

    def auto_step(self):
        """One look at the automatic levelling (called from tick): measure, move by what was measured, measure again."""
        a, hw = self.auto, self.hw
        if time.time() < a['wait']:
            return
        if a.get('again'):
            a.update(again=False, old=(hw.trim_res or {}).get('t'), t0=time.time()); hw.imu_trim(); return
        r = hw.trim_res
        if not r or r.get('t') == a['old']:
            if time.time() - a['t0'] > 15:
                self.auto = None; self.msg.set('측정 결과가 오지 않았습니다.')
            return
        if not r.get('ok'):
            self.auto = None; self.one_press = False; self.msg.set('자동 맞춤을 할 수 없습니다: ' + r.get('text', '') + '\n화살표 버튼으로 직접 맞출 수는 있습니다.'); return
        p, ro = float(r['pitch']), float(r['roll']); a['n'] += 1
        if max(abs(p), abs(ro)) < .2:
            self.auto = None; self.msg.set(f'IMU 기준으로 똑바로 섰습니다 (남은 기울기 앞뒤 {p:+.1f}°, 좌우 {ro:+.1f}°). 눈으로도 확인한 뒤 저장하세요.')
            if self.one_press:
                self.one_press = False
                if self.P or self.R:                         # a small correction is saved at once; a large one only after the user looked at the robot
                    self.save(ask=max(abs(self.P), abs(self.R)) > self.SURE, big=True)
                else:
                    self.msg.set(f'몸통이 이미 똑바로 서 있습니다 (앞뒤 {p:+.1f}°, 좌우 {ro:+.1f}°). 영점은 그대로 둡니다.'); self.app.log('IMU 자동 영점: 몸통이 이미 똑바로 서 있어 영점을 그대로 둡니다.')
            return
        mp, mr = float(np.clip(p, -self.CHUNK, self.CHUNK)), float(np.clip(ro, -self.CHUNK, self.CHUNK))      # a large lean is taken out in several looks
        if a['n'] > 10 or abs(self.P + mp) > self.LIMIT[0] or abs(self.R + mr) > self.LIMIT[1]:
            self.auto = None; self.one_press = False
            self.msg.set(f'자동 맞춤을 멈췄습니다 (남은 기울기 앞뒤 {p:+.1f}°, 좌우 {ro:+.1f}°, 한계 앞뒤 ±{self.LIMIT[0]:.0f}° / 좌우 ±{self.LIMIT[1]:.0f}°). IMU 보드가 평평하게 붙어 있는지 확인하세요.'); return
        c0, _ = self.counts(); self.P += mp; self.R += mr
        if not self.apply():
            self.auto = None; return
        c1, _ = self.counts(); glide = .01 * max(abs(x - y) for x, y in zip(c1, c0))               # the robot moves the zeros one count per 10 ms
        self.msg.set(f'IMU가 잰 기울기 앞뒤 {p:+.1f}°, 좌우 {ro:+.1f}° → 몸통을 앞뒤 {mp:+.1f}°, 좌우 {mr:+.1f}° 만큼 바로 세웁니다… ({a["n"]}번째)'); a.update(again=True, wait=time.time() + glide + 1.2)

    def save(self, ask=True, big=False):
        if self.auto is not None:
            return
        try:
            c, fix = self.counts()
        except Exception as e:
            self.msg.set(str(e)); return
        if not any(c):
            self.msg.set('움직인 것이 없어 저장할 것이 없습니다.'); return
        cal = load_cal(); old = CAL_PATH.read_text(encoding='utf-8-sig'); moved = [f'{n} {np.rad2deg(fix[i]):+.1f}°' for i, n in enumerate(w.NAMES) if c[i]]
        head = (f'IMU 기준으로 몸통을 {self.moved()} 움직였습니다. 꽤 큰 값입니다.\n로봇을 보고, 눈으로도 몸통이 똑바로 섰으면 저장하세요 '
                '(반대로 기울어 보이면 IMU 보드가 평평하게 붙어 있지 않은 것입니다: 취소하고 창을 닫으면 원래 자세로 돌아갑니다).' if big else '지금 서 있는 자세를 영점으로 저장합니다.')
        if ask and not self.app.mb.askokcancel(self.title, head + '\n\n' + '   '.join(moved) + f'\n\n이전 영점은 {CAL_BACKUP.name}에 남깁니다. 저장할까요?'):
            if big:
                self.msg.set('저장하지 않았습니다. 화살표로 더 맞춘 뒤 저장하거나, 창을 닫으면 원래 자세로 돌아갑니다.')
            return
        for i, n in enumerate(w.NAMES):
            cal['joints'][n]['zero_count'] = int(cal['joints'][n]['zero_count']) + c[i]
        prev = cal.get('imu_trim', {}); cal['imu_trim'] = dict(pitch_deg=round(self.P, 2), roll_deg=round(self.R, 2), saved=time.strftime('%Y-%m-%d %H:%M'),
                                                               total_pitch_deg=round(prev.get('total_pitch_deg', prev.get('pitch_deg', 0.)) + self.P, 2), total_roll_deg=round(prev.get('total_roll_deg', prev.get('roll_deg', 0.)) + self.R, 2))
        CAL_BACKUP.write_text(old, encoding='utf8'); CAL_PATH.write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding='utf8')
        try:
            self.hw.set_shift([0] * 12, saved=True)
        except Exception as e:
            self.app.mb.showerror(self.title, f'영점 파일은 고쳤지만 로봇에 보내지 못했습니다: {e}'); return
        self.app.log(f'IMU 몸통 영점: 몸통을 {self.moved()} 움직인 자세를 영점으로 저장했습니다 ({len(moved)}개 관절).'); self.P = self.R = 0.
        self.msg.set(f'저장했습니다: {CAL_PATH.name}. 로봇은 지금 자세 그대로 서 있습니다.')

    def tick(self):
        hw = self.hw
        if not hw.bus or not hw.standing:                    # emergency stop, fall or disconnect: nothing to jog any more
            self.app.trunk_win = None; self.win.destroy(); return
        i = hw.imu if hw is self.app.remote else hw.att
        self.l_imu.configure(text=f'IMU 기울기   앞뒤 {np.rad2deg(i["pitch"]):+.1f}°   좌우 {np.rad2deg(i["roll"]):+.1f}°   (＋ 앞 / ＋ 오른쪽)' if i and i.get('ok') else 'IMU 기울기   — (IMU 없음 또는 방향 맞추기 전)')
        self.l_fix.configure(text=f'몸통을 움직인 양   {self.moved()}')
        if self.auto is not None:
            try:
                self.auto_step()
            except Exception as e:
                self.auto = None; self.msg.set(str(e))
        self.win.after(250, self.tick)

    def close(self):
        if self.P or self.R:
            try:
                self.hw.set_shift([0] * 12)
            except Exception:
                pass
            self.app.log('IMU 몸통 영점: 저장하지 않고 닫아 원래 자세로 돌아갑니다.')
        self.app.trunk_win = None; self.win.destroy()


class Hardware(rc.Hardware):
    """The streaming core lives in HARDWARE/robot_core.py (shared with the Orange Pi runtime). Here it reads this
    program's calibration file, wherever CAL_PATH points at the moment."""
    def __init__(self, log, log_dir=None):
        super().__init__(log, log_dir, cal=lambda: load_cal())


class CalWindow:
    """영점 설정 / 보정: 서보 ID, 회전 방향, 영점(모델 각도 0일 때의 서보 값)을 정해 calibration.json에 저장한다."""
    def __init__(self, app):
        tk, ttk = app.tk, app.ttk; self.app = app; self.hw = app.hw; self.goal = {}; self.alive = True; self.pi = app.hw is app.remote
        self.where = 'Orange Pi 경유' if self.pi else None
        self.win = win = tk.Toplevel(app.root); win.title(f'{APP} · 영점 설정 / 보정' + (' · Orange Pi 경유' if self.pi else '')); win.configure(bg=app.BG); win.resizable(False, False)
        cal = load_cal(); self.cal = cal; S = ('Malgun Gothic', 9); F = ('Malgun Gothic', 10)
        ttk.Label(win, wraplength=900, font=S, foreground='#9fb3c8', justify='left', text=(
            '순서  ① 서보 검색으로 12개가 응답하는지 확인  ② 로봇을 매달고, 관절마다 ＋ 를 눌러 오른쪽 설명대로 움직이는지 확인 (반대로 움직이면 "방향"을 눌러 뒤집기)  '
            '③ 토크를 끄고 다리를 곧게 편 중립 자세(발바닥 수평, 발끝 정면)로 잡은 뒤 "현재 자세를 전체 영점으로"  ④ 저장.  '
            '조립 때 서보를 2048에 두고 휠을 끼웠다면 ③ 대신 "전체 2048"을 써도 됩니다.')).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky='w')
        top = ttk.Frame(win); top.grid(row=1, column=0, columnspan=2, sticky='w', padx=10)
        for text, cmd in [('서보 검색', self.scan), ('현재값 읽기', self.read_all), ('현재 자세를 전체 영점으로', self.zero_all), ('전체 2048', self.all_2048), ('좌우 다리 맞바꾸기', self.swap_legs), ('토크 끄기', self.torque_off)]:
            ttk.Button(top, text=text, style='S.TButton', takefocus=0, command=self.guard(cmd)).pack(side='left', padx=(0, 6))
        ttk.Label(top, text='조그 크기', font=F).pack(side='left', padx=(10, 4))
        self.jog_deg = tk.StringVar(value='3'); ttk.Combobox(top, textvariable=self.jog_deg, values=['1', '3', '5', '10'], width=3, state='readonly').pack(side='left')
        ttk.Label(top, text='°', font=F).pack(side='left')
        self.live = tk.BooleanVar(value=True); ttk.Checkbutton(top, text='실시간 읽기', variable=self.live).pack(side='left', padx=10)
        grid = ttk.Frame(win); grid.grid(row=2, column=0, columnspan=2, padx=10, pady=6, sticky='w')
        for c, h in enumerate(['관절', 'ID', '방향', '영점', '현재값', '각도', '조그', '', '', '', '＋ 방향으로 움직이면']):
            ttk.Label(grid, text=h, font=S, foreground='#9fb3c8').grid(row=0, column=c, padx=4, sticky='w')
        self.rows = []
        for i, n in enumerate(w.NAMES):
            side, jn = n.split('_', 1); j = cal['joints'][n]; r = dict(name=n, id=tk.StringVar(value=str(j['id'])), dir=int(j['direction']), zero=tk.StringVar(value=str(j['zero_count'])), pos=None)
            y = i + 1 + (i >= 6)
            ttk.Label(grid, text=f'{SIDE_KO[side]} {JOINT_KO[jn]}', font=F, width=15).grid(row=y, column=0, padx=4, pady=1, sticky='w')
            ttk.Entry(grid, textvariable=r['id'], width=4, font=F, justify='center').grid(row=y, column=1, padx=4)
            r['bdir'] = ttk.Button(grid, text='+1' if r['dir'] > 0 else '−1', width=4, style='S.TButton', takefocus=0, command=lambda k=i: self.flip(k)); r['bdir'].grid(row=y, column=2, padx=4)
            ttk.Entry(grid, textvariable=r['zero'], width=6, font=F, justify='center').grid(row=y, column=3, padx=4)
            r['lpos'] = ttk.Label(grid, text='—', width=6, font=F, anchor='e'); r['lpos'].grid(row=y, column=4, padx=4)
            r['lang'] = ttk.Label(grid, text='—', width=8, font=F, anchor='e'); r['lang'].grid(row=y, column=5, padx=4)
            ttk.Button(grid, text='−', width=3, style='S.TButton', takefocus=0, command=self.guard(lambda k=i: self.jog(k, -1))).grid(row=y, column=6, padx=(8, 1))
            ttk.Button(grid, text='＋', width=3, style='S.TButton', takefocus=0, command=self.guard(lambda k=i: self.jog(k, +1))).grid(row=y, column=7, padx=(1, 8))
            ttk.Button(grid, text='영점', width=5, style='S.TButton', takefocus=0, command=self.guard(lambda k=i: self.zero_one(k))).grid(row=y, column=8, padx=4)
            ttk.Button(grid, text='중앙', width=5, style='S.TButton', takefocus=0, command=self.guard(lambda k=i: self.center_one(k))).grid(row=y, column=9, padx=4)
            ttk.Label(grid, text=JOINT_HINT[jn], font=S, foreground='#c8d2dc').grid(row=y, column=10, padx=4, sticky='w')
            self.rows.append(r)
        ttk.Frame(grid, height=8).grid(row=7, column=0)
        idf = ttk.Frame(win); idf.grid(row=3, column=0, sticky='w', padx=10, pady=(0, 4))
        ttk.Label(idf, text='서보 ID 바꾸기 (그 서보 하나만 연결한 상태에서):  현재', font=S).pack(side='left')
        self.id_old = tk.StringVar(value='1'); ttk.Entry(idf, textvariable=self.id_old, width=4, font=F, justify='center').pack(side='left', padx=4)
        ttk.Label(idf, text='→ 새 ID', font=S).pack(side='left')
        self.id_new = tk.StringVar(value='1'); ttk.Entry(idf, textvariable=self.id_new, width=4, font=F, justify='center').pack(side='left', padx=4)
        ttk.Button(idf, text='변경', style='S.TButton', takefocus=0, command=self.guard(self.change_id)).pack(side='left', padx=4)
        self.msg = tk.StringVar(value='저장됨: 보정 완료' if cal.get('calibrated') else cal.get('todo_ko', '아직 보정 전 (기본값 표시 중)'))
        ttk.Label(win, textvariable=self.msg, foreground='#ffd27a', font=F, wraplength=640, justify='left').grid(row=4, column=0, padx=10, pady=(2, 10), sticky='w')
        ttk.Button(win, text='저장 (보정 완료)', takefocus=0, command=self.guard(self.save)).grid(row=4, column=1, padx=10, pady=(2, 10), sticky='e')
        win.protocol('WM_DELETE_WINDOW', self.close); win.bind('<BackSpace>', lambda e: None if isinstance(e.widget, tk.Entry) else app.emergency())
        win.after(200, self.first_scan); win.after(900, self.poll)

    def guard(self, fn):
        def run():
            try:
                fn()
            except Exception as e:
                self.app.mb.showerror(APP, str(e), parent=self.win)
        return run

    def bus(self):
        if self.hw.alive():
            raise RuntimeError('기립·동작 전송 중에는 보정할 수 없습니다. 먼저 비상정지로 토크를 끄세요.')
        if self.pi:
            return self.hw.service_bus()                         # servo adapter on the Orange Pi: every call goes over the network
        if not self.hw.bus:
            self.hw.open(self.app.port.get())
        return self.hw.bus

    def val(self, r, key, lo, hi, what):
        try:
            v = int(r[key].get() if isinstance(r, dict) else r.get())
        except ValueError:
            v = None
        if v is None or not lo <= v <= hi:
            raise RuntimeError(f'{what}: {lo}~{hi} 사이의 정수를 넣으세요.')
        return v

    def show(self, r):
        pos = r['pos']; r['lpos'].configure(text='—' if pos is None else str(pos), foreground='#ff7a7a' if pos is None else '#e6e9ec')
        try:
            ang = (pos - int(r['zero'].get())) * r['dir'] * 360 / 4096; r['lang'].configure(text=f'{ang:+.1f}°')
        except (TypeError, ValueError):
            r['lang'].configure(text='—')

    def read_all(self, quiet=False):
        bus = self.bus(); bad = []; ids = [self.val(r, 'id', 1, 253, 'ID') for r in self.rows]
        got = bus.positions(ids) if hasattr(bus, 'positions') else None      # Orange Pi: all twelve in one request
        for k, r in enumerate(self.rows):
            try:
                r['pos'] = bus.position(ids[k]) if got is None else got[k]
                if r['pos'] is None:
                    raise IOError('no reply')
            except (IOError, RuntimeError):
                r['pos'] = None; bad.append(r['name'])
            self.show(r)
        if not quiet:
            self.msg.set('12개 모두 읽었습니다.' if not bad else f'응답 없는 관절 {len(bad)}개 (빨간 — 표시): 전원·배선·ID를 확인하세요.')
        return not bad

    def scan(self):
        bus = self.bus(); self.msg.set('검색 중…'); self.win.update_idletasks()
        found = bus.scan() if hasattr(bus, 'scan') else [i for i in range(1, 31) if bus.ping(i)]; want = sorted(self.val(r, 'id', 1, 253, 'ID') for r in self.rows)
        miss = [i for i in want if i not in found]; port = self.where or self.app.port.get()
        if miss and len(found) == 12 and not self.cal.get('calibrated'):      # robot numbered differently from the template: take its ids, in order
            for r, i in zip(self.rows, found):
                r['id'].set(str(i))
            self.msg.set(f'응답한 서보 12개의 ID({id_text(found)})를 표에 작은 번호부터 차례로 넣었습니다. 관절과 맞는지는 ＋ 조그로 확인하세요 (다른 관절이 움직이면 ID 칸을 고치기).  ·  포트 {port}')
        else:
            self.msg.set(f'응답한 서보 ID (1~30 검색): {id_text(found) if found else "없음"}' + (f'  ·  표에 있는데 응답 없는 ID: {miss}' if miss else '  ·  표의 12개 모두 응답') + f'  ·  포트 {port}')
        self.read_all(quiet=True)

    def first_scan(self):
        if self.alive and (self.hw.bus or self.app.port.get() != sb.SIM_PORT):
            try:
                self.scan()
            except Exception as e:
                self.msg.set(f'서보 버스를 읽지 못했습니다: {str(e).splitlines()[0]}')

    def zero_all(self):
        if not self.read_all(quiet=True):
            raise RuntimeError('응답하지 않는 서보가 있어 영점을 잡을 수 없습니다.')
        if not self.app.mb.askokcancel(APP, '지금 자세를 12개 관절 모두의 영점(각도 0)으로 잡습니다.\n\n다리를 곧게 펴고, 발바닥이 수평이고, 발끝이 정면을 향한 중립 자세입니까?', parent=self.win):
            return
        for r in self.rows:
            r['zero'].set(str(r['pos'])); self.show(r)
        self.msg.set('현재 자세를 영점으로 넣었습니다. "저장"을 눌러야 적용됩니다.')

    def zero_one(self, k):
        r = self.rows[k]; r['pos'] = self.bus().position(self.val(r, 'id', 1, 253, 'ID')); r['zero'].set(str(r['pos'])); self.show(r)
        self.msg.set(f'{r["name"]}: 영점 {r["pos"]} (저장 전)')

    def center_one(self, k):
        """The servo of this joint takes its present position as 2048: for a horn that went on off-centre."""
        r = self.rows[k]; sid = self.val(r, 'id', 1, 253, 'ID'); bus = self.bus(); name = f'{SIDE_KO[r["name"].split("_", 1)[0]]} {JOINT_KO[r["name"].split("_", 1)[1]]}'
        if not self.app.mb.askokcancel(f'{APP} · 서보 중앙 보정', f'{name} (ID {sid}) 서보가 지금 위치를 2048로 다시 세게 합니다.\n\n'
                                       '· 이 관절을 영점 자세(다리를 곧게 편 중립, 발바닥 수평·발끝 정면)에 두고 누르세요.\n· 이 서보의 토크가 꺼집니다. 로봇을 매달거나 받쳐 두세요.\n'
                                       '· 값은 서보 안(EEPROM)에 남습니다. 다시 누르면 그때 위치가 새 2048이 됩니다.\n\n휠(혼)이 중앙에서 벗어나게 끼워져 영점이 0이나 4095 근처일 때 쓰는 기능입니다. 진행할까요?', parent=self.win):
            return
        before, after = bus.center(sid); self.goal.pop(sid, None); r['pos'] = after; self.show(r)
        if abs(after - 2048) > 12:
            raise RuntimeError(f'{name}: 서보가 중앙 보정을 받아들이지 않았습니다 (보정 전 {before}, 보정 후 {after}). 영점은 바꾸지 않았습니다.')
        r['zero'].set(str(after)); self.show(r); self.msg.set(f'{name}: 서보 값 {before} → {after} 로 다시 세고, 영점을 {after}로 넣었습니다. "저장"을 눌러야 적용됩니다.')

    def all_2048(self):
        for r in self.rows:
            r['zero'].set('2048'); self.show(r)
        self.msg.set('영점을 모두 2048로 넣었습니다. "저장"을 눌러야 적용됩니다.')

    def swap_legs(self):
        """The servos wired as 'left' are on the right leg: exchange id, direction and zero between the two legs."""
        for a, b in zip(self.rows[:6], self.rows[6:]):
            keep = (a['id'].get(), a['zero'].get(), a['dir'], a['pos'])
            a['id'].set(b['id'].get()); a['zero'].set(b['zero'].get()); a['dir'] = b['dir']; a['pos'] = b['pos']
            b['id'].set(keep[0]); b['zero'].set(keep[1]); b['dir'] = keep[2]; b['pos'] = keep[3]
            for r in (a, b):
                r['bdir'].configure(text='+1' if r['dir'] > 0 else '−1'); self.show(r)
        self.msg.set('왼쪽·오른쪽 다리의 ID·방향·영점을 서로 맞바꿨습니다. "저장"을 눌러야 적용됩니다.')

    def flip(self, k):
        r = self.rows[k]; r['dir'] = -r['dir']; r['bdir'].configure(text='+1' if r['dir'] > 0 else '−1'); self.show(r)

    def jog(self, k, s):
        bus = self.bus(); r = self.rows[k]; sid = self.val(r, 'id', 1, 253, 'ID'); pos = bus.position(sid)
        if sid not in self.goal:                                 # first jog of this servo: hold where it is, with gentle speed
            bus.gentle(sid); bus.goal(sid, pos); bus.write(sid, sb.TORQUE, [1]); self.goal[sid] = pos; self.hw.torque_on = True
        step = s * r['dir'] * int(self.jog_deg.get()) * 4096 / 360
        tgt = int(np.clip(np.clip(self.goal[sid] + step, pos - 170, pos + 170), 0, 4095)); bus.goal(sid, tgt); self.goal[sid] = tgt
        self.msg.set(f'{r["name"]}: 모델 {"＋" if s > 0 else "−"} 방향으로 {self.jog_deg.get()}° → 서보 목표 {tgt}  ·  기대 동작(＋): {JOINT_HINT[r["name"].split("_", 1)[1]]}')

    def torque_off(self):
        self.goal.clear()
        if self.hw.bus or not self.hw.alive():
            self.bus().torque_off_all(); self.hw.torque_on = False; self.msg.set('모든 서보의 토크를 껐습니다. 손으로 관절을 움직일 수 있습니다.')

    def collect(self):
        cal = json.loads(json.dumps(self.cal)); ids = []; bad = []
        for r in self.rows:
            sid = self.val(r, 'id', 1, 253, f'{r["name"]} ID'); zero = self.val(r, 'zero', 0, 4095, f'{r["name"]} 영점'); ids.append(sid)
            lo, hi = cal['limits_deg'][r['name'].split('_', 1)[1]]; a, b = sorted(zero + r['dir'] * np.array([lo, hi]) * 4096 / 360)
            if a < 0 or b > 4095:
                bad.append(f'{r["name"]} (영점 {zero}, 필요 범위 {a:.0f}~{b:.0f})')
            cal['joints'][r['name']] = dict(id=sid, direction=r['dir'], zero_count=zero)
        if len(set(ids)) != 12:
            raise RuntimeError('ID가 겹칩니다. 12개 관절의 ID가 모두 달라야 합니다.')
        if bad:
            raise RuntimeError('아래 관절은 동작 범위가 서보의 0~4095를 벗어납니다.\n그 관절을 영점 자세에 두고 그 줄의 "중앙" 버튼을 누르세요 (서보가 지금 위치를 2048로 다시 셉니다).\n휠(혼)을 빼서 중앙(2048 근처)에 다시 끼워도 됩니다.\n\n' + '\n'.join(bad))
        return cal

    def save(self):
        cal = self.collect()
        if not self.app.mb.askokcancel(APP, 'ID·방향·영점을 저장하고 "보정 완료"로 표시합니다.\n\n방향이 틀리면 서기·보행 때 관절이 반대로 움직입니다. 12개 관절의 ＋ 방향을 모두 확인했습니까?', parent=self.win):
            return
        cal['calibrated'] = True; cal.pop('todo_ko', None); cal['variant'] = self.app.var; cal['note'] =f'Saved by {APP} on {time.strftime("%Y-%m-%d %H:%M")}. count = zero_count + direction * angle_rad * 4096 / (2 pi).'
        CAL_PATH.write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding='utf8'); self.cal = cal
        if self.pi:
            self.hw.send_cal(); self.msg.set(f'저장했습니다: {CAL_PATH.name} (Orange Pi에도 보냈습니다). 이 창을 닫고 "서기"를 누르면 이 값으로 움직입니다.'); return
        self.msg.set(f'저장했습니다: {CAL_PATH.name}. 주 화면에서 "연결" → "서기"를 누르면 이 값으로 움직입니다.')

    def change_id(self):
        old = self.val(self.id_old, None, 1, 253, '현재 ID'); new = self.val(self.id_new, None, 1, 253, '새 ID'); bus = self.bus()
        if not self.app.mb.askokcancel(APP, f'서보 ID {old} → {new} 로 바꿉니다 (서보 내부에 저장됨).\n버스에 그 서보 하나만 연결되어 있습니까?', parent=self.win):
            return
        bus.set_id(old, new); self.goal.pop(old, None); self.msg.set(f'ID {old} → {new} 변경 완료. 새 ID로 응답을 확인했습니다.')

    def poll(self):
        if not self.alive:
            return
        if self.live.get() and self.hw.bus and not self.hw.alive():
            try:
                self.read_all(quiet=True)
            except Exception:
                pass
        self.win.after(700, self.poll)

    def close(self):
        self.alive = False
        if self.goal and self.hw.bus and not self.hw.alive():      # jog left some servos powered: release them
            try:
                self.bus().torque_off_all(); self.hw.torque_on = False
            except Exception:
                pass
        self.app.cal_win = None; self.win.destroy()


class App:
    BG = '#1d2126'

    def __init__(self, scaling=None):
        import tkinter as tk
        from tkinter import ttk, messagebox, simpledialog
        from PIL import Image, ImageTk
        self.tk, self.ttk, self.mb, self.sd, self.Image, self.ImageTk = tk, ttk, messagebox, simpledialog, Image, ImageTk
        lang.install(); lang.set_language(os.environ.get('THUBO_LANG') or load_settings().get('lang', 'ko'))      # every text goes through lang.tr() on its way to the screen
        self.set = load_settings(); self.var = var = self.set['variant']; self.motions = load_motions(self.set[wkey(var)], var)
        self.sim = sim = LiveSim(self.motions, model=VARIANTS[var]['model'], kp=VARIANTS[var].get('kp', 80.), kd=VARIANTS[var].get('kd', 1.5)); self.cal_win = None; self.trunk_win = None
        self.root = root = tk.Tk(); root.title(f'{APP} · THUBO {var}'); root.configure(bg=self.BG)
        if scaling:
            root.tk.call('tk', 'scaling', scaling)
        F = ('Malgun Gothic', 11); FB = ('Malgun Gothic', 11, 'bold'); S = ('Malgun Gothic', 9); W, H = 860, 645; BG = self.BG
        style = ttk.Style(); style.theme_use('clam')
        style.configure('TFrame', background=BG); style.configure('TLabel', background=BG, foreground='#e6e9ec', font=F)
        style.configure('TLabelframe', background=BG, foreground='#9fb3c8'); style.configure('TLabelframe.Label', background=BG, foreground='#9fb3c8', font=F)
        style.configure('TButton', font=FB, padding=6); style.configure('Go.TButton', font=FB, padding=8); style.configure('S.TButton', font=('Malgun Gothic', 10), padding=3)
        style.configure('TCheckbutton', background=BG, foreground='#e6e9ec', font=('Malgun Gothic', 10)); style.map('TCheckbutton', background=[('active', BG)])
        self.view = view = tk.Label(root, bg='black', bd=0); view.grid(row=0, column=0, padx=(10, 6), pady=10)
        side = ttk.Frame(root); side.grid(row=0, column=1, sticky='ns', padx=(4, 10), pady=10)
        self.size = (H, W); self.renderer = mj.Renderer(sim.m, H, W); self.cam = cam = mj.MjvCamera(); cam.azimuth = 135; cam.elevation = -14; cam.distance = 1.3
        self.look = np.array([0., 0., .24]); self.photo = None; self.wall = time.perf_counter(); self.simt = 0.; self.dragp = None; self.shown = None
        self.logvar = tk.StringVar(value='하중 보상을 1.0으로 맞췄습니다: 새 동작표는 실제 서보 기록에 맞춰 만들어 1.0이 맞는 값입니다 (이전 설정 0.5는 예전 동작표용).' if self.set.pop('scale_note', False)
                                   else '준비됨 · 연결 전에는 화면의 시뮬레이션만 움직입니다.'); self.save_settings(); self.msgs = []; self.local = Hardware(self.msgs.append, HERE / 'LOGS')   # the streaming thread never touches Tk: tick() shows its messages
        self.remote = pc.RemoteHardware(self.msgs.append, load_cal); self.remote.fb_on = bool(self.set['imu_fb']); self.hw = self.local      # hw = whichever link is in use: USB adapter on this PC, or the Orange Pi

        # The only way to walk is the policy from reinforcement learning. The table motions (forward, turn, step in place ...)
        # have no buttons and no keys any more: a Space or arrow key pressed for a dialog used to start them on the real robot.
        pf = ttk.LabelFrame(side, text='강화학습 보행 (I35)'); pf.pack(fill='x', pady=(0, 6))
        p0 = ttk.Frame(pf); p0.pack(fill='x', padx=8, pady=(4, 2)); have = self.policies()
        first = self.set.get('policy') if self.set.get('policy') in have and not self.policy_banned(self.set.get('policy')) else next((n for n in have if not self.policy_banned(n)), have[0] if have else '')
        self.pol_name = tk.StringVar(value=first)   # the policy of last time, unless it has been barred from the robot since: then the newest that is not
        self.pol_box = ttk.Combobox(p0, textvariable=self.pol_name, values=have, width=27, state='readonly', font=S); self.pol_box.pack(side='left')
        self.pol_box.configure(postcommand=lambda: self.pol_box.configure(values=self.policies())); self.pol_box.bind('<<ComboboxSelected>>', lambda e: (root.focus_set(), self.policy_picked()))
        ttk.Button(p0, text='가져오기', style='S.TButton', takefocus=0, command=self.policy_import).pack(side='right')
        p1 = ttk.Frame(pf); p1.pack(fill='x', padx=8, pady=(2, 5))
        known = self.set.get('policy') == first and bool(first)                # another policy than last time: back to the careful first speed, not the one used with the old policy
        lo, hi = self.policy_range(first)
        self.pol_vx = tk.StringVar(value=f'{min(max(float(self.set.get("policy_vx", lo)), lo), hi) if known else lo:.2f}'); self.pol_sec = tk.StringVar(value=f'{int(self.set.get("policy_s", 6)) if known else 4}')
        self.pol_spin = ttk.Spinbox(p1, textvariable=self.pol_vx, from_=lo, to=hi, increment=0.01, width=4, state='readonly', format='%.2f', takefocus=0, command=self.policy_speed); self.pol_spin.pack(side='left')
        ttk.Label(p1, text='m/s', font=S).pack(side='left', padx=(2, 6))
        ttk.Spinbox(p1, textvariable=self.pol_sec, from_=2, to=30, increment=1, width=3, state='readonly', takefocus=0).pack(side='left')
        ttk.Label(p1, text='초', font=S).pack(side='left', padx=(2, 6))
        ttk.Label(p1, text='(앞으로 걷는 속도 · 걷는 시간)', font=S, foreground='#9fb3c8').pack(side='left')
        p1b = ttk.Frame(pf); p1b.pack(fill='x', padx=8, pady=(0, 5)); top = self.policy_scale(first)
        self.pol_size = tk.StringVar(value=f'{min(max(float(self.set.get("policy_scale", .1)), .1), top) if known else .1:.2f}')   # a policy new to this program starts with the smallest steps
        ttk.Label(p1b, text='동작 크기', font=S).pack(side='left', padx=(0, 4))
        self.pol_size_spin = ttk.Spinbox(p1b, textvariable=self.pol_size, from_=.1, to=top, increment=0.05, width=4, state='readonly', format='%.2f', takefocus=0); self.pol_size_spin.pack(side='left')
        ttk.Label(p1b, text=f'(처음엔 0.10, 괜찮으면 0.05씩 · 학습 값 {top:.2f})', font=S, foreground='#9fb3c8').pack(side='left', padx=(6, 0))
        p2 = ttk.Frame(pf); p2.pack(fill='x', padx=8, pady=(0, 6))
        ttk.Button(p2, text='RL 보행 시작', style='Go.TButton', takefocus=0, command=self.policy_walk).pack(side='left', expand=True, fill='x', padx=(0, 3))
        ttk.Button(p2, text='정지 [Esc]', style='Go.TButton', takefocus=0, command=self.clear_queue).pack(side='left', expand=True, fill='x', padx=(3, 0))
        ttk.Button(side, text='화면 처음으로 [R]', style='S.TButton', takefocus=0, command=self.reset_sim).pack(fill='x', pady=(0, 6))
        root.bind('<Escape>', lambda e: self.clear_queue()); root.bind('r', lambda e: self.reset_sim()); root.bind('<BackSpace>', lambda e: self.emergency())

        info = ttk.LabelFrame(side, text='화면 시뮬레이션'); info.pack(fill='x')
        self.labels = {}
        for i, k in enumerate(['동작', '위치', '기울기']):
            ttk.Label(info, text=k, foreground='#9fb3c8', font=('Malgun Gothic', 10)).grid(row=i, column=0, sticky='w', padx=8, pady=1)
            self.labels[k] = ttk.Label(info, text='-', width=30, font=('Malgun Gothic', 10)); self.labels[k].grid(row=i, column=1, sticky='w', padx=4)

        hwf = ttk.LabelFrame(side, text='실기 로봇'); hwf.pack(fill='x', pady=6)
        r0 = ttk.Frame(hwf); r0.pack(fill='x', padx=8, pady=(4, 2))
        ttk.Label(r0, text='포트', font=('Malgun Gothic', 10)).pack(side='left')
        self.port = tk.StringVar(value=self.set.get('port', '')); self.port_box = ttk.Combobox(r0, textvariable=self.port, width=17, state='readonly', font=('Malgun Gothic', 10)); self.port_box.pack(side='left', padx=6)
        self.port_box.configure(postcommand=lambda: self.port_box.configure(values=self.ports()))      # a newly plugged adapter shows up when the list opens
        self.port_box.bind('<<ComboboxSelected>>', lambda e: root.focus_set())
        ttk.Button(r0, text='새로고침', style='S.TButton', takefocus=0, command=self.refresh_ports).pack(side='left')
        r1 = ttk.Frame(hwf); r1.pack(fill='x', padx=8, pady=2)
        self.b_conn = ttk.Button(r1, text='연결', takefocus=0, width=10, command=self.toggle_conn); self.b_conn.pack(side='left', expand=True, fill='x', padx=(0, 3))
        self.b_stand = ttk.Button(r1, text='서기 (토크 ON)', takefocus=0, width=14, command=self.stand); self.b_stand.pack(side='left', expand=True, fill='x', padx=(3, 0))
        r2 = ttk.Frame(hwf); r2.pack(fill='x', padx=8, pady=2)
        ttk.Button(r2, text='영점 설정 / 보정', style='S.TButton', takefocus=0, command=self.open_cal).pack(side='left', expand=True, fill='x')
        r2b = ttk.Frame(hwf); r2b.pack(fill='x', padx=8, pady=2)
        ttk.Label(r2b, text='기체', font=('Malgun Gothic', 10)).pack(side='left')
        self.body = tk.StringVar(value=VARIANTS[var]['label'])
        self.body_box = ttk.Combobox(r2b, textvariable=self.body, values=[VARIANTS[v]['label'] for v in variants()], width=10, state='readonly', font=('Malgun Gothic', 10)); self.body_box.pack(side='left', padx=(4, 12))
        self.body_box.bind('<<ComboboxSelected>>', lambda e: self.set_variant())
        ttk.Label(r2b, text='발 간격', font=('Malgun Gothic', 10)).pack(side='left')
        self.width = tk.StringVar(value=f'{self.set[wkey(var)]} mm')
        self.width_box = ttk.Combobox(r2b, textvariable=self.width, values=[f'{v} mm' for v in widths(var)], width=7, state='readonly', font=('Malgun Gothic', 10)); self.width_box.pack(side='left', padx=(4, 0))
        self.width_box.bind('<<ComboboxSelected>>', lambda e: self.set_width())
        r3 = ttk.Frame(hwf); r3.pack(fill='x', padx=8, pady=2)
        ttk.Label(r3, text='하중 보상   왼쪽 다리', font=('Malgun Gothic', 10)).pack(side='left')
        self.scale_l = tk.StringVar(value=f'{self.set["scale_left"]:.1f}'); self.scale_r = tk.StringVar(value=f'{self.set["scale_right"]:.1f}')
        ttk.Spinbox(r3, textvariable=self.scale_l, from_=0.0, to=1.5, increment=0.1, width=4, state='readonly', format='%.1f', takefocus=0, command=self.set_scale).pack(side='left', padx=(4, 10))
        ttk.Label(r3, text='오른쪽 다리', font=('Malgun Gothic', 10)).pack(side='left')
        ttk.Spinbox(r3, textvariable=self.scale_r, from_=0.0, to=1.5, increment=0.1, width=4, state='readonly', format='%.1f', takefocus=0, command=self.set_scale).pack(side='left', padx=(4, 0))
        self.set_scale(save=False)
        r3b = ttk.Frame(hwf); r3b.pack(fill='x', padx=8, pady=2)                # what the servos themselves are set to: written at the next stand
        ttk.Label(r3b, text='서보 불감대', font=('Malgun Gothic', 10)).pack(side='left')
        self.dead = tk.StringVar(value=str(int(self.set['servo_dead']))); self.vmax = tk.StringVar(value=str(int(self.set['servo_speed'])))
        ttk.Spinbox(r3b, textvariable=self.dead, from_=0, to=sb.DEAD_MAX, increment=1, width=3, state='readonly', takefocus=0, command=self.set_servo).pack(side='left', padx=(4, 10))
        ttk.Label(r3b, text='속도 상한', font=('Malgun Gothic', 10)).pack(side='left')
        ttk.Spinbox(r3b, textvariable=self.vmax, from_=0, to=4000, increment=100, width=5, state='readonly', takefocus=0, command=self.set_servo).pack(side='left', padx=(4, 4))
        ttk.Label(r3b, text='칸/초', font=('Malgun Gothic', 10)).pack(side='left')
        self.set_servo(save=False)
        r4 = ttk.Frame(hwf); r4.pack(fill='x', padx=8, pady=2)                  # the IMU has its own USB-serial adapter: the URT-2 servo board cannot carry it
        self.l_imu = ttk.Label(r4, text='PC IMU', font=('Malgun Gothic', 10)); self.l_imu.pack(side='left'); self.pi_imu = tk.StringVar(value='Pi')
        self.imu = None; self.imu_port = tk.StringVar(value=self.set.get('imu_port') or rvc.NONE)
        self.imu_box = ttk.Combobox(r4, textvariable=self.imu_port, width=6, state='readonly', font=('Malgun Gothic', 10)); self.imu_box.pack(side='left', padx=6)
        self.imu_box.configure(postcommand=lambda: self.imu_box.configure(values=self.imu_ports())); self.imu_box.bind('<<ComboboxSelected>>', lambda e: root.focus_set())
        self.b_imu = ttk.Button(r4, text='IMU 연결', style='S.TButton', takefocus=0, command=self.toggle_imu); self.b_imu.pack(side='left')
        ttk.Button(r4, text='장착 보정', style='S.TButton', takefocus=0, command=self.imu_mount).pack(side='right')
        r5 = ttk.Frame(hwf); r5.pack(fill='x', padx=8, pady=2)
        self.fb_var = tk.BooleanVar(value=bool(self.set['imu_fb'])); self.local.fb_on = bool(self.set['imu_fb'])
        ttk.Checkbutton(r5, text='IMU 자세 보정', variable=self.fb_var, takefocus=0, command=self.set_fb).pack(side='left')
        self.head_var = tk.BooleanVar(value=bool(self.set['imu_head']))      # keeps the walking direction with the hip yaws (needs the heading of the Orange Pi's BNO085)
        ttk.Checkbutton(r5, text='방향 유지', variable=self.head_var, takefocus=0, command=self.set_fb).pack(side='left', padx=(10, 0))
        self.gain = tk.StringVar(value=f'{float(self.set["imu_gain"]):.1f}')      # 1.0 = the gains found in simulation; start low on the real robot
        ttk.Spinbox(r5, textvariable=self.gain, from_=0.1, to=1.5, increment=0.1, width=4, state='readonly', format='%.1f', takefocus=0, command=self.set_fb).pack(side='right')
        ttk.Label(r5, text='세기', font=('Malgun Gothic', 10)).pack(side='right', padx=(0, 4))
        self.local.fb.update(self.fb_gains()); self.remote.gains = self.fb_gains()
        r6 = ttk.Frame(hwf); r6.pack(fill='x', padx=8, pady=2)                  # zero by the IMU: one press, or by hand in the window
        ttk.Button(r6, text='IMU 자동 영점', style='S.TButton', takefocus=0, command=lambda: self.imu_zero(True)).pack(side='left', fill='x', expand=True, padx=(0, 4))
        ttk.Button(r6, text='몸통 영점 (직접)', style='S.TButton', takefocus=0, command=self.imu_zero).pack(side='left', fill='x', expand=True)
        tk.Button(hwf, text='비상정지 · 토크 OFF   [Backspace]', bg='#c62828', fg='white', activebackground='#e53935', activeforeground='white', font=FB, relief='flat', bd=0,
                  takefocus=0, command=self.emergency).pack(fill='x', padx=8, pady=(6, 4), ipady=7)
        self.l_state = ttk.Label(hwf, text='', font=('Malgun Gothic', 10, 'bold')); self.l_state.pack(fill='x', padx=8)
        self.l_health = ttk.Label(hwf, text='', font=S, foreground='#9fb3c8'); self.l_health.pack(fill='x', padx=8, pady=(0, 6))
        ttk.Label(side, textvariable=self.logvar, wraplength=320, foreground='#ffd27a', font=('Malgun Gothic', 10), justify='left').pack(fill='x', pady=2)
        foot = ttk.Frame(side); foot.pack(fill='x', side='bottom')
        ttk.Label(foot, text='화면 드래그: 시점 회전 · 휠: 확대', foreground='#9fb3c8', font=S).pack(side='left')
        self.b_lang = ttk.Button(foot, text=self.lang_name(), style='S.TButton', takefocus=0, width=8, command=self.switch_language); self.b_lang.pack(side='right')      # one click: Korean <-> English

        view.bind('<B1-Motion>', self.drag); view.bind('<ButtonRelease-1>', lambda e: setattr(self, 'dragp', None))
        view.bind('<MouseWheel>', lambda e: setattr(cam, 'distance', float(np.clip(cam.distance * (0.9 if e.delta > 0 else 1.1), .5, 4))))
        self.names = {n: l for n, l, _ in MOTIONS}
        self.refresh_ports(); root.protocol('WM_DELETE_WINDOW', self.quit); root.resizable(False, False); self.tick()

    def log(self, s):
        self.logvar.set(s)

    def ports(self):
        return sb.list_ports() + [pc.PI_PORT]

    def refresh_ports(self):
        ports = self.ports(); self.port_box.configure(values=ports)
        if self.port.get() not in ports:
            self.port.set(ports[0])
        self.root.focus_set()

    def play(self, name):
        hw, sim = self.hw, self.sim
        if hw.alive() and not hw.standing:
            self.log('기립 자세로 이동하는 중입니다. 도착한 뒤 누르세요.'); return
        if hw.standing:
            if sim.fallen:
                self.reset_sim()
            if len(hw.jobs) + hw.busy >= QUEUE_MAX:
                return
            hw.push(self.motions[name], name)
        elif sim.fallen:
            self.log('화면의 로봇이 넘어진 상태입니다. "화면 처음으로"를 누르세요.'); return
        sim.enqueue(name)

    def clear_queue(self):
        """Stop [Esc]: a policy walk ends in an orderly way; anything still queued is dropped."""
        self.sim.queue.clear(); self.hw.clear(); self.policy_stop()

    # ---- walking with a policy from reinforcement learning ----
    def policies(self):
        """Policy files in POLICY/, newest first."""
        return [p.name for p in sorted(POLICY_DIR.glob('*.npz'), key=lambda p: -p.stat().st_mtime)] if POLICY_DIR.is_dir() else []

    def policy_banned(self, name):
        """True for a policy file marked 'not_for_robot' (or unreadable)."""
        try:
            return bool(rl_policy.Policy.load(POLICY_DIR / name).meta.get('not_for_robot'))
        except Exception:
            return True

    def policy_range(self, name):
        """Forward speeds (m/s) the policy file was trained to walk straight at: the speed box offers nothing else."""
        try:
            meta = rl_policy.Policy.load(POLICY_DIR / name).meta; lo, hi = meta.get('forward_vx') or (.05, meta.get('vx_range', (0., .4))[1]); return round(float(lo), 2), round(float(hi), 2)
        except Exception:
            return .05, .4

    def policy_scale(self, name):
        """Action scale the policy file was trained with: the largest the size box offers."""
        try:
            return round(float(rl_policy.Policy.load(POLICY_DIR / name).meta['action_scale']), 2)
        except Exception:
            return .35

    def policy_picked(self):
        """Another policy was chosen: its own speed range, starting at the slowest."""
        lo, hi = self.policy_range(self.pol_name.get()); self.pol_spin.configure(from_=lo, to=hi); self.pol_vx.set(f'{lo:.2f}')
        self.pol_size_spin.configure(to=self.policy_scale(self.pol_name.get())); self.pol_size.set('0.10')

    def policy_cmd(self):
        return (float(self.pol_vx.get()), 0., 0.)

    def policy_speed(self):
        """The speed box was changed: a walk in progress follows."""
        self.sim.walk_cmd = np.array(self.policy_cmd())
        if self.hw.bus and (getattr(self.hw, 'pol_info', None) or {}).get('active'):
            try:
                self.hw.policy_cmd(self.policy_cmd())
            except RuntimeError as e:
                self.log(str(e))

    def policy_stop(self):
        self.sim.walk_quit = True
        if self.hw.bus:
            self.hw.policy_stop()
        self.log('강화학습 보행을 멈춥니다: 제자리에 선 뒤 기립 자세로 돌아갑니다. (급하면 Backspace 비상정지)')

    def policy_walk(self):
        hw, sim = self.hw, self.sim; name = self.pol_name.get()
        if self.var != 'I35':
            self.log('강화학습 정책은 I35 기체로 학습한 것입니다. 기체를 I35로 바꾸세요.'); return
        if not name:
            self.log('POLICY 폴더에 정책 파일이 없습니다. "가져오기"로 체크포인트(.pt)나 정책 파일(.npz)을 고르세요.'); return
        try:
            pol = rl_policy.Policy.load(POLICY_DIR / name)
        except Exception as e:
            self.mb.showerror(f'{APP} · 강화학습 보행', f'정책 파일을 읽지 못했습니다.\n\n{e}'); return
        cmd = self.policy_cmd(); sec = float(self.pol_sec.get()); meta = pol.meta; size = pol.size(float(self.pol_size.get())); self.set.update(policy=name, policy_vx=cmd[0], policy_s=int(sec), policy_scale=size); self.save_settings()
        ideal = meta.get('servo') not in ('real', 'gentle', 'slow')
        if hw.alive() and not hw.standing:
            self.log('기립 자세로 이동하는 중입니다. 도착한 뒤 누르세요.'); return
        if hw.standing and meta.get('not_for_robot'):
            self.mb.showerror(f'{APP} · 강화학습 보행', f'정책 {name} 은(는) 실제 로봇에서 쓰지 못하게 막혀 있습니다.\n\n{meta["not_for_robot"]}\n\n로봇을 연결하지 않은 상태에서는 화면에서 볼 수 있습니다.'); return
        if hw.standing:
            warn = ('\n\n※ 이 정책은 이상적인 서보(속도 한계·지연 없음)로 학습한 것입니다. 실제 서보 조건을 넣은 시뮬레이션에서는 넘어졌습니다.\n   실기에서도 넘어질 가능성이 높습니다: 실제 서보 조건(DME_THUBO_SERVO=real)으로 학습한 정책을 쓰세요.' if ideal else '')
            if not self.mb.askokcancel(f'{APP} · 강화학습 보행', f'정책 {name} (학습 {meta.get("iteration", "?")}회)\n앞으로 {cmd[0]:.2f} m/s · {sec:.0f}초 · 동작 크기 {size:.2f} (학습 값 {pol.scale0:.2f})\n\n'
                                       '로봇이 무릎을 더 굽힌 자세로 내려간 뒤(2초), IMU와 관절 값을 보며 스스로 걷습니다. 끝나면 제자리에 섰다가 기립 자세로 돌아옵니다.\n'
                                       '표 동작보다 빠르고, 넘어질 수 있습니다. 주변을 비우고 로봇을 받을 준비를 하세요.\n\n'
                                       '· 35° 넘게 기울면 토크 OFF\n· 멈춤: "정지" 또는 Esc · 급하면 Backspace(비상정지)' + warn + '\n\n시작할까요?', icon='warning' if ideal else 'question'):
                return
            try:
                hw.policy(POLICY_DIR / name, cmd, sec, size)
            except Exception as e:
                self.mb.showerror(f'{APP} · 강화학습 보행', str(e)); return
            if sim.fallen or sim.walk:
                self.reset_sim()
        elif sim.fallen:
            self.log('화면의 로봇이 넘어진 상태입니다. "화면 처음으로"를 누르세요.'); return
        if not sim.start_policy(pol, cmd, sec):
            self.log('화면의 로봇이 동작 중입니다. 끝난 뒤 누르세요.'); return
        self.log(f'강화학습 보행: {name} · {cmd[0]:.2f} m/s · {sec:.0f}초 · 동작 크기 {size:.2f}' + (' — 이상적인 서보로 학습한 정책입니다 (화면은 실제 서보에 가까운 모델).' if ideal else ''))

    def policy_import(self):
        """Take a policy file (.npz) into POLICY/, or turn a training checkpoint (.pt) into one with the MJLab Python."""
        from tkinter import filedialog
        import shutil, subprocess
        f = filedialog.askopenfilename(title='정책 파일(.npz) 또는 학습 체크포인트(model_*.pt)', filetypes=[('정책 / 체크포인트', '*.npz *.pt')], initialdir=self.set.get('policy_from') or str(HERE))
        if not f:
            return
        f = Path(f); self.set['policy_from'] = str(f.parent); self.save_settings(); POLICY_DIR.mkdir(exist_ok=True)
        if f.suffix == '.npz':
            try:
                rl_policy.Policy.load(f)
                if f.parent.resolve() != POLICY_DIR.resolve():
                    shutil.copy2(f, POLICY_DIR / f.name)
            except Exception as e:
                self.mb.showerror(f'{APP} · 정책 가져오기', f'정책 파일이 아닙니다.\n\n{e}'); return
            self.pol_name.set(f.name); self.policy_picked(); self.log(f'정책 {f.name} 을(를) 가져왔습니다.'); return
        py = Path(self.set.get('rl_python') or RL_PYTHON)
        if not py.exists():
            p = filedialog.askopenfilename(title='MJLab 환경의 python.exe (torch·mjlab이 설치된 것)', filetypes=[('python', 'python.exe')])
            if not p:
                return
            py = Path(p); self.set['rl_python'] = str(py); self.save_settings()
        real = self.mb.askyesnocancel(f'{APP} · 정책 가져오기', f'{f.name}\n\n이 체크포인트는 실제 서보 조건(DME_THUBO_SERVO=real)으로 학습한 것입니까?\n\n예: 실제 서보 조건\n아니오: 이상적인 서보 (2026-12-15 08:19 이전의 학습)')
        if real is None:
            return
        self.log(f'{f.name} 을(를) 정책 파일로 바꾸는 중… (1분쯤 걸립니다)')

        def work():
            try:
                r = subprocess.run([str(py), str(HERE / 'SOURCE' / 'export_policy.py'), str(f), '--servo', 'slow' if real and 'slow' in str(f).lower() else 'gentle' if real and 'gentle' in str(f).lower() else 'real' if real else 'ideal'], capture_output=True, text=True, encoding='utf8', errors='replace', timeout=600,
                                   env=dict(__import__('os').environ, PYTHONUTF8='1'), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                line = [l for l in r.stdout.splitlines() if l.startswith('내보냄')]
                self.msgs.append(line[-1][:160] if line else '정책으로 바꾸지 못했습니다: ' + (r.stderr.strip().splitlines() or ['알 수 없는 오류'])[-1][:200])
                if line:
                    self.new_policy = True
            except Exception as e:
                self.msgs.append(f'정책으로 바꾸지 못했습니다: {e}')
        threading.Thread(target=work, daemon=True).start()

    def reset_sim(self):
        self.sim.reset(); self.look[:] = [0, 0, .24]; self.wall = time.perf_counter(); self.simt = 0.; self.log('화면의 로봇을 처음 위치로 되돌렸습니다.')

    @staticmethod
    def lang_name():
        return lang.Raw('English' if lang.LANG == 'ko' else '한국어')          # the button names the language it switches to

    def switch_language(self):
        self.set['lang'] = lang.toggle(); self.b_lang.configure(text=self.lang_name()); self.save_settings(); self.root.focus_set()

    def save_settings(self):
        try:
            SETTINGS.write_text(json.dumps(self.set, indent=1), encoding='utf8')
        except OSError:
            pass

    def servo_text(self):
        d, v = int(self.set['servo_dead']), int(self.set['servo_speed'])
        return f'불감대 {d}칸(±{d * 360 / 4096:.2f}°) · 속도 상한 ' + (f'{v}칸/초({v * COUNT:.2f} rad/s)' if v else '없음')

    def set_servo(self, save=True):
        """Dead zone (counts) and speed limit (counts/s, 0 = none) of the servos themselves. The servos on screen take them at
        once; the real ones at the next stand (the dead zone is kept in their EEPROM, the speed limit is sent at every stand)."""
        d, v = int(self.dead.get()), int(self.vmax.get()); self.set['servo_dead'] = d; self.set['servo_speed'] = v; SERVO.update(speed=v, dead=d)
        self.local.servo_speed = v; self.local.servo_dead = d; self.remote.set_servo(v, d); self.root.focus_set()
        if save:
            self.save_settings(); self.log('서보 설정: ' + self.servo_text() + '. 화면의 서보에는 바로, 실물 서보에는 다음 "서기" 때 들어갑니다.')

    def set_scale(self, save=True):
        """Load compensation per leg: the share of the planned sag correction that is added to the position commands."""
        self.set['scale_left'] = float(self.scale_l.get()); self.set['scale_right'] = float(self.scale_r.get())
        for hw in (self.local, self.remote):
            hw.load_scale = np.r_[np.full(6, self.set['scale_left']), np.full(6, self.set['scale_right'])]
        self.root.focus_set()
        if save:
            self.save_settings()

    def set_width(self):
        """Switch every motion to the tables planned for another foot spacing."""
        mm = int(self.width.get().split()[0]); hw, sim = self.hw, self.sim; self.root.focus_set(); key = wkey(self.var)
        if mm == self.set[key]:
            return
        if sim.current or sim.queue or hw.busy or hw.jobs or (hw.alive() and not hw.standing):
            self.width.set(f'{self.set[key]} mm'); self.log('동작이 끝나고 기립 대기 상태일 때 발 간격을 바꾸세요.'); return
        self.motions = load_motions(mm, self.var); sim.use(self.motions); self.set[key] = mm; self.save_settings()
        self.look[:] = [0, 0, .24]; self.wall = time.perf_counter(); self.simt = 0.
        if hw.alive():
            hw.set_stand(sim.stand_q[7:], sim.stand_cmd); self.log(f'발 간격 {mm} mm: 로봇이 새 기립 자세로 발을 옮깁니다 (발이 바닥에서 미끄러지니 살짝 들어 주세요).')
        else:
            self.log(f'발 간격 {mm} mm 동작표로 바꿨습니다.')

    def set_variant(self):
        """Switch to the model and motion tables of the other hip links. Only while the robot is limp: the tables of one body
        put the feet about 3 cm off on the other."""
        var = next(v for v in VARIANTS if VARIANTS[v]['label'] == self.body.get()); hw, sim = self.hw, self.sim; self.root.focus_set()
        if var == self.var:
            return
        if hw.alive() or hw.torque_on or sim.current or sim.queue:
            self.body.set(VARIANTS[self.var]['label'])
            self.log('기체는 로봇의 토크가 꺼져 있고 화면 동작이 끝났을 때만 바꿀 수 있습니다.' + (' (비상정지로 토크를 끄세요.)' if hw.alive() or hw.torque_on else '')); return
        self.var = var; self.set['variant'] = var; mm = self.set[wkey(var)]; self.motions = load_motions(mm, var)
        self.sim = LiveSim(self.motions, model=VARIANTS[var]['model'], kp=VARIANTS[var].get('kp', 80.), kd=VARIANTS[var].get('kd', 1.5)); self.renderer.close(); self.renderer = mj.Renderer(self.sim.m, *self.size)
        self.width_box.configure(values=[f'{v} mm' for v in widths(var)]); self.width.set(f'{mm} mm'); self.root.title(f'{APP} · THUBO {var}')
        self.look[:] = [0, 0, .24]; self.wall = time.perf_counter(); self.simt = 0.; self.save_settings()
        self.log(f'기체를 {VARIANTS[var]["label"]}(발 간격 {mm} mm)로 바꿨습니다. 실물에 달린 고관절 부품과 같아야 합니다. 부품을 바꿔 달았다면 영점 설정을 다시 하세요.')

    def fb_gains(self):
        g = float(self.set['imu_gain']); return dict(ankle_p=0., ankle_d=.05 * g, hip_p=.25 * g, head=1. if self.set.get('imu_head', True) else 0.)

    def set_fb(self):
        """IMU trunk feedback on/off and its strength (the fall protection stays on either way)."""
        self.set['imu_fb'] = bool(self.fb_var.get()); self.set['imu_gain'] = float(self.gain.get()); self.set['imu_head'] = bool(self.head_var.get()); self.save_settings(); self.root.focus_set()
        self.local.fb_on = self.set['imu_fb']; self.local.fb.update(self.fb_gains())
        try:
            self.remote.set_fb(self.set['imu_fb'], self.fb_gains())
        except RuntimeError as e:
            self.log(str(e))

    def imu_ports(self):
        return [rvc.NONE] + [p for p in sb.list_ports() if p != sb.SIM_PORT]

    def toggle_imu(self):
        """Open or close the BNO085 (UART-RVC) on its own COM port. Only while the robot is not being driven."""
        self.root.focus_set()
        if self.local.alive():
            self.mb.showwarning(APP, '기립·동작 전송 중에는 IMU를 연결하거나 끊을 수 없습니다.\n먼저 비상정지로 토크를 끄세요 (로봇을 잡은 상태에서).'); return
        if self.imu:
            self.local.imu = None; self.imu.close(); self.imu = None; self.log('IMU 연결을 끊었습니다: 오픈루프로 동작합니다.'); return
        port = self.imu_port.get()
        if port == rvc.NONE:
            self.mb.showinfo(f'{APP} · IMU', 'IMU용 USB-시리얼 어댑터의 포트를 고르세요.\n\nBNO085: PS0(P0) → 3.3 V, 센서 TX → 어댑터 RX, 3.3 V, GND (115200 bps, UART-RVC 모드)\n'
                                           '서보 보드(URT-2)와는 다른 포트입니다.'); return
        if self.local.bus and port == self.local.port:
            self.mb.showwarning(f'{APP} · IMU', f'{port}는 서보 보드가 쓰는 포트입니다. IMU용 어댑터의 포트를 고르세요.'); return
        try:
            self.imu = rvc.open_port(port, rvc.load_mount(), self.msgs.append)
        except Exception as e:
            self.mb.showerror(f'{APP} · IMU 연결 실패', str(e)); return
        self.local.imu = self.imu; self.set['imu_port'] = port; self.save_settings()
        self.log(f'IMU 연결됨 ({port}, 초당 {self.imu.rates(.3):.0f}회). ' + ('로봇을 손으로 기울여 아래 IMU 각도가 맞는지 확인하세요.' if self.imu.mount else '"장착 보정"을 해야 자세 보정과 넘어짐 보호가 켜집니다.'))

    def imu_mount_local(self):
        """Three poses tell how the BNO085 sits in the pelvis: level, leaning forward, leaning right."""
        if not self.imu:
            self.mb.showinfo(APP, 'IMU를 먼저 연결하세요 (IMU 포트를 고르고 "IMU 연결").'); return
        if self.local.alive() or self.local.torque_on:
            self.mb.showwarning(APP, '토크가 꺼진 상태에서 합니다.\n로봇을 잡고 비상정지를 누른 뒤 다시 하세요.'); return
        steps = ['로봇(골반)을 똑바로 세워 수평으로 잡으세요.', '그대로 몸통을 앞으로 20~40° 숙여서 잡으세요 (옆으로 기울지 않게).',
                 '다시 세운 뒤, 로봇의 오른쪽으로 20~40° 기울여 잡으세요 (로봇의 오른쪽 어깨가 내려가게).']
        try:
            for k, text in enumerate(steps, 1):
                if not self.mb.askokcancel(f'{APP} · IMU 장착 보정 {k}/3', text + '\n\n확인을 누르면 0.5초 동안 기록합니다. 그동안 움직이지 마세요.'):
                    return
                msg = self.imu.mount_step(k)
            self.log(msg + ' 로봇을 기울여 아래 IMU 각도(앞으로 숙이면 앞뒤 +, 오른쪽으로 기울면 좌우 +)를 확인하세요.')
        except Exception as e:
            self.mb.showerror(f'{APP} · IMU 장착 보정', str(e))

    def imu_mount(self):
        """PC-connected IMU: three poses here. Orange Pi: two poses tell the Pi how the BNO085 sits in the pelvis."""
        r = self.remote; self.root.focus_set()
        if not r.bus:
            return self.imu_mount_local()
        if r.standing:                                           # standing on the floor: the robot finds the direction itself
            if r.busy or r.jobs:
                self.mb.showinfo(APP, '동작이 끝나고 가만히 서 있을 때 누르세요.'); return
            if self.mb.askokcancel(f'{APP} · IMU 방향 자동 맞춤', '로봇이 바닥에 서 있는 상태에서 몸통을 앞으로 8° 숙였다가 돌아옵니다 (약 4초).\n\n로봇에서 손을 뗐습니까? (매달린 상태에서는 맞출 수 없습니다.)'):
                try:
                    r.imu_auto()
                except Exception as e:
                    self.mb.showerror(f'{APP} · IMU 방향 자동 맞춤', str(e))
            return
        if r.alive() or r.torque_on:
            self.mb.showwarning(APP, '서 있는 상태(기립 대기)에서 누르면 자동으로 맞춥니다.\n손으로 두 자세를 잡아 맞추려면 비상정지로 토크를 끈 뒤 다시 누르세요.'); return
        if not self.mb.askokcancel(f'{APP} · IMU 장착 보정 1/2', '로봇(골반)을 똑바로 세워 수평으로 잡으세요.\n\n확인을 누르면 0.5초 동안 기록합니다.'):
            return
        try:
            r.imu_mount(1)
            if not self.mb.askokcancel(f'{APP} · IMU 장착 보정 2/2', '그대로 몸통을 앞으로 20~40° 숙여서 잡으세요 (옆으로 기울지 않게).\n\n확인을 누르면 0.5초 동안 기록하고 저장합니다.'):
                return
            self.log(r.imu_mount(2) + ' 로봇을 기울여 아래 IMU 각도(앞으로 숙이면 앞뒤 +, 오른쪽으로 기울면 좌우 +)를 확인하세요.'); r.info['mount'] = True
        except Exception as e:
            self.mb.showerror(f'{APP} · IMU 장착 보정', str(e))

    def imu_zero(self, one_press=False):
        """Trunk zero. one_press: the IMU measures the standing lean, the trunk moves until it reads level, and that pose is
        saved as the zeros - nothing else to press. Otherwise the window opens for leaning by hand buttons."""
        hw = self.hw; self.root.focus_set(); title = f'{APP} · IMU 자동 영점' if one_press else f'{APP} · IMU 몸통 영점'
        if self.trunk_win:
            self.trunk_win.win.lift()
            if one_press and self.trunk_win.auto is None:
                self.trunk_win.one_press = True; self.trunk_win.start_auto()
            return
        if not hw.bus or not hw.standing or hw.busy or hw.jobs:
            self.mb.showinfo(title, '로봇을 평평한 바닥에 세우고("서기") 가만히 서 있을 때 누르세요.'); return
        if one_press and not self.mb.askokcancel(title, 'IMU로 몸통 기울기를 재고, 몸통이 똑바로 설 때까지 움직인 뒤, 그 자세를 영점으로 저장합니다 (약 10~20초).\n\n'
                                                        '· 로봇이 평평한 바닥에 두 발로 서 있고 손을 뗀 상태여야 합니다.\n· IMU 보드가 골반에 평평하게 붙어 있어야 합니다.\n· 5° 넘게 움직였을 때는 저장하기 전에 한 번 묻습니다.\n'
                                                        f'· 이전 영점은 {CAL_BACKUP.name}에 남습니다.\n\n시작할까요?'):
            return
        self.trunk_win = TrunkWindow(self, one_press)

    def ask_addr(self):
        return self.sd.askstring(f'{APP} · Orange Pi', 'Orange Pi의 주소 (예: 192.168.0.50 또는 orangepi5.local)\nOrange Pi에서 thubo_pi.py가 실행 중이어야 합니다.', initialvalue=self.set.get('pi_addr', ''), parent=self.root)

    def toggle_conn(self):
        hw = self.hw
        if hw.bus:
            if hw is self.remote:
                if not hw.torque_on or self.mb.askokcancel(APP, '연결만 끊습니다. Orange Pi의 로봇은 지금 상태(기립·토크 ON)를 그대로 유지합니다.\n(힘을 빼려면 먼저 비상정지를 누르세요.)\n\n연결을 끊을까요?'):
                    hw.close(); self.log('Orange Pi와의 연결을 끊었습니다.')
                return
            if hw.torque_on and not self.mb.askokcancel(APP, '토크가 켜진 채로 연결을 끊으면 서보는 마지막 자세를 계속 유지합니다.\n(힘을 빼려면 먼저 비상정지를 누르세요.)\n\n연결을 끊을까요?'):
                return
            hw.close(); self.log('연결을 끊었습니다.'); return
        port = self.port.get(); pi = port == pc.PI_PORT; chosen = port
        if pi:
            if self.cal_win:
                self.mb.showwarning(APP, '영점 설정 창을 먼저 닫으세요.'); return
            self.log('Orange Pi를 찾는 중…'); self.root.update_idletasks()
            port = pc.locate(self.set.get('pi_addr', ''), self.set.get('pi_mac', '')) or self.ask_addr()      # saved address, else the same board at a new address, else ask
            if not port:
                self.log('Orange Pi를 찾지 못했습니다.'); return
            port = port.strip(); self.log(f'Orange Pi {port}에 연결하는 중…'); self.root.update_idletasks()
        self.hw = hw = self.remote if pi else self.local
        try:
            found, volt = hw.connect(port); cal = load_cal(); self.set['port'] = chosen
            if pi:
                self.set['pi_addr'] = port; self.set['pi_mac'] = hw.mac or self.set.get('pi_mac', '')
            self.save_settings(); miss = [i for i in (cal['joints'][n]['id'] for n in w.NAMES) if i not in found]
            head = f'연결됨: 서보 {len(found)}개 응답 (ID {id_text(found)}), {volt:.1f} V. '
            if pi:
                i = hw.info; head = 'Orange Pi ' + head + ('IMU 없음(오픈루프). ' if not i.get('imu') else 'IMU 값 수신 중(첫 동작 직전에 자동으로 방향을 맞춤). ' if not i.get('mount') else 'IMU 사용. ')
            if pi and not found:
                i = hw.info; self.log('Orange Pi 연결됨. ' + ('IMU 없음. ' if not i.get('imu') else 'IMU 값 수신 중. ' if not i.get('mount') else 'IMU 사용. ')
                                      + '서보 보드(URT-2)가 Orange Pi의 USB에 보이지 않습니다: 꽂고 서보 전원을 넣은 뒤 "서기"를 누르면 다시 찾습니다.')
            elif not cal.get('calibrated'):
                self.log(head + '서기 전에 "영점 설정 / 보정"에서 ID·방향·영점을 확인하고 저장하세요.')
            elif miss:
                self.log(head + f'저장된 보정표의 ID {miss}이(가) 응답하지 않습니다. "영점 설정 / 보정"에서 ID를 확인하세요.')
            else:
                self.log(head + '"서기"를 누르면 토크가 켜집니다.')
        except Exception as e:
            self.mb.showerror(f'{APP} · 연결 실패', str(e))
            if pi and not hw.bus and self.set.get('pi_addr') == port and not pc.port_open(port.partition(':')[0], 22):
                self.set['pi_addr'] = ''; self.save_settings()          # the board moved: look for it again next time

    def stand(self):
        hw = self.hw
        if not hw.bus or hw.alive():
            return
        if self.cal_win:
            self.mb.showwarning(APP, '영점 설정 창을 먼저 닫으세요.'); return
        cal = load_cal()
        if not cal.get('calibrated'):
            self.mb.showerror(f'{APP} · 서기', '아직 영점 설정 전입니다.\n"영점 설정 / 보정" 창에서 ID·방향·영점을 확인하고 저장하세요.'); return
        label = VARIANTS[self.var]['label']; saved = cal.get('variant'); warn = ''
        if saved and saved != self.var:
            warn = f'\n\n※ 저장된 영점은 {VARIANTS.get(saved, dict(label=saved))["label"]} 상태에서 잡은 것입니다. 고관절 부품을 바꿔 달았다면 영점 설정을 먼저 다시 하세요.'
        elif not saved and self.var != 'I30':
            warn = '\n\n※ 저장된 영점에 기체 표시가 없습니다(이전 버전에서 저장). 고관절 부품을 바꿔 단 뒤라면 영점 설정을 먼저 다시 하세요.'
        if hw is self.remote:
            i = hw.imu
            warn += '\n\nIMU (Orange Pi): ' + ('없음 → 오픈루프 (자세 보정·넘어짐 보호 없음)' if not i else
                                               '값 수신 중 · 첫 동작 직전에 자동으로 방향을 맞춥니다 (몸통을 앞으로 8° 숙였다 돌아옴, 약 4초).\n   로봇이 바닥에 서 있고 손을 뗀 상태여야 맞춰지고, 매달린 상태면 오픈루프로 움직입니다.' if not i.get('mount') and i.get('auto') else
                                               '장착 보정 전 → 오픈루프 (자세 보정·넘어짐 보호 없음)' if not i.get('mount') else
                                               '데이터 끊김 → 오픈루프' if not i.get('ok') else f'사용 · 자세 보정 {"ON, 세기 " + self.gain.get() if hw.fb_on else "OFF"} · 35° 넘게 기울면 토크 OFF')
        if hw is self.local:
            s = self.imu.sample() if self.imu else None
            warn += '\n\nIMU: ' + ('연결 안 됨 → 오픈루프 (자세 보정·넘어짐 보호 없음)' if not self.imu else '장착 보정 전 → 오픈루프 (자세 보정·넘어짐 보호 없음)' if not self.imu.mount else
                                   '데이터 끊김 → 오픈루프' if not (s and s['ok']) else f'사용 · 자세 보정 {"ON" if self.local.fb_on else "OFF"} · 35° 넘게 기울면 토크 OFF')
        if not self.mb.askokcancel(f'{APP} · 서기', f'기체: {label} · 발 간격 {self.set[wkey(self.var)]} mm 동작표\n(실물에 달린 고관절 부품과 다르면 발 위치가 약 3 cm 어긋납니다.){warn}\n\n'
                                   '서보 12개의 토크를 켜고 3초에 걸쳐 기립 자세(무릎을 굽힌 자세)로 움직입니다.\n' f'서보 설정: {self.servo_text()} (불감대가 다른 서보에는 새 값을 저장합니다.)' '\n\n로봇을 매달았거나 손으로 잡고 있습니까?'):
            return
        try:
            self.reset_sim(); self.set_scale(save=False); hw.stand(self.sim.stand_q[7:], self.sim.stand_cmd); self.log('실기: 토크 ON, 기립 자세로 이동 중… (도착하면 IMU 자동 영점 → RL 보행 시작)')
        except Exception as e:
            self.mb.showerror(f'{APP} · 서기 실패', str(e))

    def emergency(self):
        was = self.hw.bus is not None
        try:
            self.hw.emergency()
        except Exception as e:
            self.log(f'비상정지 중 통신 오류: {e} — 전원을 직접 차단하세요.'); return
        if self.cal_win:
            self.cal_win.goal.clear()
        self.sim.queue.clear(); self.log('비상정지: 모든 서보의 토크를 껐습니다.' if was else '비상정지: 실기에 연결되어 있지 않습니다.')

    def open_cal(self):
        if self.hw.alive():
            self.mb.showwarning(APP, '기립·동작 전송 중에는 보정할 수 없습니다.\n먼저 비상정지로 토크를 끄세요 (로봇을 잡은 상태에서).'); return
        if self.cal_win:
            self.cal_win.win.lift(); return
        if self.remote.bus:                                      # connected through the Orange Pi: the window works on the Pi's servo bus
            self.hw = self.remote; self.cal_win = CalWindow(self); return
        if self.port.get() == pc.PI_PORT:
            self.mb.showinfo(APP, 'Orange Pi에 꽂힌 서보 보드로 영점을 잡으려면 먼저 "연결"을 누르세요.\n(서보 보드를 이 PC에 꽂았다면 포트에서 COM 포트를 고르세요.)'); return
        self.hw = self.local; self.cal_win = CalWindow(self)

    def drag(self, e):
        if self.dragp:
            self.cam.azimuth -= .4 * (e.x - self.dragp[0]); self.cam.elevation = float(np.clip(self.cam.elevation - .3 * (e.y - self.dragp[1]), -80, 10))
        self.dragp = (e.x, e.y)

    def tick(self):
        sim, hw, L = self.sim, self.hw, self.labels
        target = time.perf_counter() - self.wall; n = 0
        while self.simt < target and n < 8:
            sim.step(); self.simt += .01; n += 1
        if n == 8:
            self.wall = time.perf_counter() - self.simt
        d = sim.d; self.look[:] += .1 * (np.array([d.qpos[0], d.qpos[1], .24]) - self.look); self.cam.lookat[:] = self.look
        self.renderer.update_scene(d, self.cam); self.photo = self.ImageTk.PhotoImage(self.Image.fromarray(self.renderer.render())); self.view.configure(image=self.photo)
        L['동작'].configure(text='넘어짐' if sim.fallen else '강화학습 보행' if sim.walk else (self.names[sim.current] if sim.current else '기립 대기'), foreground='#ff7a7a' if sim.fallen else '#8fe39a')
        L['위치'].configure(text=f'앞 {d.qpos[0]:+.2f} m · 왼쪽 {d.qpos[1]:+.2f} m · {sim.yaw_deg():+.0f}°'); L['기울기'].configure(text=f'{sim.tilt:.1f}° · {d.time:.1f} s')
        while self.msgs:
            self.log(self.msgs.pop(0))
        if getattr(self, 'new_policy', False):               # a checkpoint was just converted: show it in the box
            self.new_policy = False; have = self.policies(); self.pol_box.configure(values=have); self.pol_name.set(have[0] if have else ''); self.policy_picked()
        st = hw.state(); health = hw.health() or (self.local.imu_text().strip() if hw is self.local else '')
        pi = bool(self.remote.bus) or (not self.local.bus and self.port.get() == pc.PI_PORT); i = self.remote.imu if self.remote.bus else None
        key = (st, health, bool(self.imu), pi, None if i is None else (i.get('ok'), i.get('mount')))
        if key != self.shown:
            self.shown = key; live = hw.standing or hw.busy
            if pi:                                           # the IMU sits on the Orange Pi: nothing to choose or connect here
                self.l_imu.configure(text='IMU'); self.imu_box.configure(textvariable=self.pi_imu, state='disabled')
                self.b_imu.configure(state='disabled', text='연결하면 자동' if not self.remote.bus else 'IMU 없음' if i is None else '사용 중' if i.get('ok') else '값 수신 중' if not i.get('mount') else '데이터 끊김')
            else:
                self.l_imu.configure(text='PC IMU'); self.imu_box.configure(textvariable=self.imu_port, state='readonly'); self.b_imu.configure(state='normal', text='IMU 해제' if self.imu else 'IMU 연결')
            self.l_state.configure(text=st, foreground='#ff9f43' if live or hw.alive() else ('#8fe39a' if hw.bus else '#9fb3c8')); self.l_health.configure(text=health)
            self.b_conn.configure(text='연결 해제' if hw.bus else '연결'); self.b_stand.configure(state='normal' if hw.bus and not hw.alive() else 'disabled')
        self.root.after(15, self.tick)

    def quit(self):
        hw = self.hw
        if hw.bus and hw.torque_on:
            a = self.mb.askyesnocancel(APP, '로봇의 토크가 켜져 있습니다.\n\n예: 토크를 끄고 종료 (로봇이 힘을 잃습니다 — 잡고 있어야 함)\n아니오: 마지막 자세를 유지한 채 종료\n취소: 계속 사용')
            if a is None:
                return
            if a:
                hw.emergency()
        self.local.close(); self.remote.close()
        if self.imu:
            self.imu.close()
        self.root.destroy()


def selftest():
    def chain(var, mm):
        """All six motions back to back in the screen simulation of one body and foot spacing."""
        motions = load_motions(mm, var); sim = LiveSim(motions, model=VARIANTS[var]['model'], kp=VARIANTS[var].get('kp', 80.), kd=VARIANTS[var].get('kd', 1.5)); rows = []
        for name, label, _ in MOTIONS:
            sim.enqueue(name)
        x0 = sim.d.qpos[:2].copy(); worst = 0.
        while (sim.queue or sim.current) and not sim.fallen:
            before = sim.current; sim.step(); worst = max(worst, sim.tilt)
            if before and sim.current is None:
                rows.append((before, round(float(sim.d.time), 1), np.round(sim.d.qpos[:2] - x0, 3).tolist(), round(sim.yaw_deg(), 1), round(worst, 2))); worst = 0.
        for _ in range(200):
            sim.step()
        print(f'--- {var} {mm} mm: mass {mj.mj_getTotalmass(sim.m):.3f} kg')
        for r in rows:
            print(r)
        print('fallen', sim.fallen, 'final tilt', round(sim.tilt, 2))
        return motions, sim, rows
    ok_other = True
    for var in variants():
        for mm in widths(var):
            if (var, mm) != ('I30', BASE_WIDTH):
                _, s, r = chain(var, mm); ok_other = ok_other and not s.fallen and len(r) == len(MOTIONS)
    print('bodies:', variants(), '| every other body and foot spacing completes all six motions:', ok_other)
    motions, sim, rows = chain('I30', BASE_WIDTH)
    import tempfile, shutil
    global CAL_PATH
    real = CAL_PATH; tmp = Path(tempfile.mkdtemp()) / 'calibration.json'; cal = json.loads(real.read_text(encoding='utf-8-sig')); cal['calibrated'] = True
    for i, n in enumerate(w.NAMES):                              # a deliberately awkward calibration: shuffled ids, mixed directions, offset zeros
        cal['joints'][n] = dict(id=12 - i, direction=-1 if i % 3 == 0 else 1, zero_count=2048 + 11 * i - 60)
    tmp.write_text(json.dumps(cal), encoding='utf8'); CAL_PATH = tmp
    try:
        msgs = []; hw = Hardware(msgs.append, tmp.parent); hw.log_sim = True; found, volt = hw.connect(sb.SIM_PORT); hw.load_scale = 1.0; fake = hw.bus.s
        plain = not hw.bus.echo; fake.echo = True; ok_echo = plain and hw.bus.detect_echo(); print('echoing adapter detected and handled:', ok_echo)
        hw.stand(sim.stand_q[7:], sim.stand_cmd, ramp_s=0.3); t0 = time.perf_counter()
        while not hw.standing and time.perf_counter() - t0 < 3:      # the first stand also writes the dead zone into the servos
            time.sleep(.05)
        time.sleep(.3); speeds = [[int.from_bytes(fake.mem[i][sb.SPEED:sb.SPEED + 2], 'little') for i in hw.ids]]
        stand_ok = hw.standing and np.array_equal(hw.last, hw.counts(sim.stand_cmd))
        mo = motions['turn_left']; goals = []; orig = fake._store
        fake._store = lambda sid, addr, data: (goals.append((sid, int.from_bytes(data[:2], 'little'))) if addr == sb.GOAL else speeds.append(int.from_bytes(data[:2], 'little')) if addr == sb.SPEED else None, orig(sid, addr, data))[1]
        t0 = time.perf_counter(); hw.push(mo, 'turn_left'); time.sleep(.3)
        while hw.busy or hw.jobs:
            time.sleep(.05)
        took = time.perf_counter() - t0; fake._store = orig; fast = max(speeds[1:], default=0); speeds.append([int.from_bytes(fake.mem[i][sb.SPEED:sb.SPEED + 2], 'little') for i in hw.ids])
        need = 100 * np.abs(np.diff(hw.counts(mo['qcmd']), axis=0)).max(); dz = [tuple(fake.mem[i][sb.DEAD:sb.DEAD + 2]) for i in hw.ids]
        ok_servo = (set(speeds[0]) == {rc.SERVO_SPEED} and set(speeds[-1]) == {rc.SERVO_SPEED} and (fast >= need or need <= rc.SERVO_SPEED) and set(dz) == {(rc.SERVO_DEAD, rc.SERVO_DEAD)} and all(fake.mem[i][sb.LOCK] == 1 for i in hw.ids)
                    and not hw.bus.set_dead_zone(hw.ids[0], rc.SERVO_DEAD))
        print('servo settings:', ok_servo, f'| speed limit {speeds[0][0]} counts/s while standing, {fast} during the table (its fastest command {need:.0f}), {speeds[-1][0]} after | dead zone {dz[0]} in every servo, EEPROM locked again, not written twice')
        sent = np.array([c for _, c in goals[:12 * len(mo['t'])]]).reshape(-1, 12); want = hw.counts(mo['qcmd'])
        ok_hw = stand_ok and sent.shape == want.shape and bool(np.array_equal(sent, want)) and [s for s, _ in goals[:12]] == hw.ids and all(fake.mem[i][sb.TORQUE] == 1 for i in hw.ids)
        print('hardware path on virtual bus:', 'ok' if ok_hw else 'MISMATCH', f'| {len(sent)} commands x 12 servos identical to the table | volt {volt} | {took:.2f} s for a {float(mo["t"][-1]):.1f} s table',
              f'| largest step {int(np.abs(np.diff(sent, axis=0)).max())} counts | comm errors {hw.bus.errors} | msgs {msgs}')
        hw.load_scale = 0.0; time.sleep(.3); ok_scale = np.array_equal(hw.last, hw.counts(sim.stand_q[7:])); print('stand pose follows load-compensation setting:', ok_scale)
        wide = load_motions(max(widths())); hw.set_stand(wide['walk_forward']['qref'][0, 7:], wide['walk_forward']['qcmd'][0]); time.sleep(.5)
        ok_scale = ok_scale and np.array_equal(hw.last, hw.counts(wide['walk_forward']['qref'][0, 7:])); print(f'stand pose follows foot spacing ({max(widths())} mm):', ok_scale)
        log = sorted(tmp.parent.glob('run_*.csv')); lines = log[0].read_text(encoding='utf8').splitlines() if log else []
        ok_log = len(lines) > 800 and lines[0].startswith('time_s,phase,joint') and sum('turn_left' in l for l in lines) == len(mo['t']) and hw.tel['peak_err'].max() == 0
        print('telemetry log:', ok_log, f'| {len(lines) - 1} samples, turn_left {sum("turn_left" in l for l in lines)} | sample: {lines[-1] if lines else None}'); ok_scale = ok_scale and ok_log
        hw.emergency(); ok_off = all(fake.mem[i][sb.TORQUE] == 0 for i in range(1, 13)) and not hw.alive(); print('emergency torque off:', ok_off)
        hw.bus.set_id(12, 40); ok_id = hw.bus.ping(40) and not hw.bus.ping(12); hw.bus.set_id(40, 12); print('id change 12 -> 40 -> 12:', ok_id and hw.bus.ping(12))
        fake.mem[7][sb.PRESENT:sb.PRESENT + 2] = (4010).to_bytes(2, 'little'); cen = hw.bus.center(7); ok_cen = cen == (4010, 2048) and hw.bus.position(7) == 2048 and fake.mem[7][sb.TORQUE] == 0
        print('middle position calibration 4010 -> 2048:', ok_cen); hw.close(); ok_id = ok_id and ok_cen
    finally:
        CAL_PATH = real; shutil.rmtree(tmp.parent)
    lang.load(); missing, unused, wrong = lang.check(); table = json.loads(lang.TABLE_FILE.read_text(encoding='utf8')); before = lang.LANG          # English: every Korean text of the code has one,
    samples = list(table['text']) + [k.format(*range(1, 9)) for k in table['format']]; samples += [a + b for a, b in zip(samples[122:140], samples[226:244])]      # with the same values in it, and texts joined from pieces too
    lang.LANG = 'en'; left = [k for k in samples if lang.HANGUL.search(lang.tr(k).replace('한국어', ''))]; said = lang.tr(samples[-1]); lang.LANG = before
    ok_lang = not missing and not wrong and not left and lang.tr('연결') == '연결'; print('English texts:', ok_lang, f'| {len(samples)} texts, {len(missing)} missing, {len(wrong)} with other values, {len(left)} left in Korean {left[:3]} | {said}')
    return 0 if (not sim.fallen and len(rows) == len(MOTIONS) and ok_other and ok_echo and ok_hw and ok_servo and ok_scale and ok_off and ok_id and ok_lang) else 1


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        sys.exit(selftest())
    try:
        app = App()
        if '--cal' in sys.argv:
            app.open_cal()
        app.root.mainloop()
    except Exception:
        (HERE / f'{APP}_error.log').write_text(traceback.format_exc(), encoding='utf8')
        try:
            import tkinter.messagebox as mb
            mb.showerror(APP, traceback.format_exc()[-1500:])
        except Exception:
            pass
