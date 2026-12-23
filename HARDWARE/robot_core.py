"""Robot-side core shared by logikTHubo (PC, USB adapter) and thubo_pi (Orange Pi): calibration, 100 Hz position
streaming to 12 STS3250 servos, telemetry, and - when an IMU is attached - trunk feedback and fall protection.

Needs only numpy and pyserial (no MuJoCo), and stays within Python 3.9 syntax so it runs on the Orange Pi images.
"""
import json, os, threading, time
from pathlib import Path
import numpy as np
import servo_bus as sb
import rl_policy

JN = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
NAMES = [f'{s}_{j}' for s in ('left', 'right') for j in JN]
YAW, HR, HP, KN, AP, AR = range(6)
MAX_STEP = 60            # largest change of one 10 ms command, counts (5.3 deg); the motion tables stay below 33
QUEUE_MAX = 12
SERVO_SPEED = 1200       # counts/s (1.84 rad/s): the fastest a servo itself moves towards its goal (goal speed, address 46). A learned walk
                         # asks for 1.2 rad/s at most; a servo that has fallen behind (a jump in the targets, a joint that was held) catches up no faster than this
SERVO_DEAD = 2           # counts (0.18 deg): dead zone written into every servo (addresses 26 / 27). Inside it the servo does not correct: it stops hunting around its goal
TABLE_SPEED = 1.25       # a motion table needs faster joints (up to 4100 counts/s): while it plays, the limit is this much above the table's fastest command
CREEP = 4 * 2 * np.pi / 4096          # the standing pose follows a changed setting by at most 4 counts per 10 ms
TILT_TICKS = 5
N_BACK = 100                  # 10 ms periods of the glide back to the stand pose after a broken-off policy walk
N_DOWN = 30                   # 10 ms periods to bring both feet down (policy's default pose) when a walk is broken off mid-step, and to wait there
NOD = np.deg2rad(5.)          # forward lean of the trunk used to find the IMU mounting (8 deg until 2026-12-16: the real robot, heavier on top than the model, sometimes fell forward)
NOD_RAMP = 200                # 10 ms periods of the lean and of the way back
NOD_SHAKE, NOD_BACK = 1.5, 2.5  # deg: the standing robot sways a little by itself; more than this (rms about the mean / difference after coming back) and the result is refused
TRIM_SHAKE, TRIM_N = 1.0, 200   # deg rms, and how many 10 ms readings the zero trim averages: a real robot is never as still as 0.5 deg at every single reading
POL_TILT, POL_TILT_N = np.deg2rad(18.), 5   # a learned walk ends, crouching down on both feet, when the trunk leans more than this for so many 20 ms steps: before the fall, not after it (sound walks lean 4-9 deg)
STALE_TILT = np.deg2rad(10.)  # standing still but the IMU says more than this: the saved mounting is not the sensor's any more
HEAD_MAX = np.deg2rad(8.)     # largest hip-yaw correction of the heading hold
HEAD_SWING, HEAD_STANCE = np.deg2rad(60.) * .01, np.deg2rad(20.) * .01      # how fast it may change per 10 ms: foot in the air / foot carrying the robot
HEAD_LOST = np.deg2rad(20.)   # heading this far from the plan: the robot hangs in the air or slips badly, the hold lets go for the rest of the motion
HEAD_IDLE = 300               # standing still this many 10 ms periods: the next motion starts from the heading the robot has then
POL_CMD = np.array([[-.1, -.2, -.6], [.4, .2, .6]])      # limits of the policy command: forward m/s, to the left m/s, turn rad/s
POL_TMAX = 60.                # s: longest walk of one press
POL_MISS = 5                  # a servo silent for this many 20 ms periods in a row ends the walk; so does the IMU
POL_VOLT_START = 11.1         # V at rest below which a policy walk does not start: the robot's 3-cell lithium pack (12.6 V full) at 10.6 V fell to 5.9 V while walking
POL_VOLT, POL_VOLT_N = 9.0, 10  # V: this many servo readings in a row below it end the walk (2026-12-15: the supply fell from 10.6 to 5.9 V)
POL_SHAKE = 2.0               # rad/s: trunk roll/pitch rate (rms over 0.5 s) above which the walk ends; a sound walk stays below 1, the buzzing one had 3-4
POL_TILT_START = 5.            # deg: with the standing robot's IMU reading more lean than this a policy walk does not start (2026-12-15 evening: it read 8-12 deg
                              # standing - a board that had moved, or zeros far off - and the policy, trained for 3 deg of mounting error, threw the robot forward)
POL_RATE = 2.0                # rad/s: a policy walks the real robot only if its joint targets are limited to this speed or less ('target_rate' in its file).
                              # Without the limit the legs ran at the servos' top speed (6 rad/s), the steps crossed and a hip part broke (2026-12-15)
POL_WN = 12.                  # rad/s: and only if its targets pass a second-order low-pass of this or less ('target_wn'): the policies of the slow stage without it
                              # reversed their targets in 29 % of the steps (1 deg rms above 3 Hz at every joint) - the robot would have buzzed
POL_JUMP = np.deg2rad(8.)     # mean change of a joint target per 20 ms (over 0.5 s) above which the walk ends; sound 4 deg, buzzing 13 deg
STAND_S, STAND_TILT, STAND_TICKS = 6.0, np.deg2rad(25.), 10   # 'IMU stand' from a slack robot: seconds of the rise; trunk beyond this lean for so many 10 ms periods = torque off
TRIM_MAX = 25.                # deg: a lean beyond this is not trimmed by the IMU (sensor not flat on the pelvis, or the zero is far off)
CAL_PATH = Path(__file__).with_name('calibration.json')


PI_FILES = ['thubo_pi.py', 'HARDWARE/servo_bus.py', 'HARDWARE/robot_core.py', 'HARDWARE/bno085.py', 'HARDWARE/bno085_uart.py', 'HARDWARE/rl_policy.py']


PI_FILES.extend('HZW/' + name + '.py' for name in ('__init__','parameters','controller','guard','clearance','robot','profile'))


PI_FILES.append('POLICY/hzw_i35_cem.npz')


def code_hash(root):
    """Fingerprint of the robot-side program files under `root` (line endings ignored): the PC and the Orange Pi must agree."""
    import hashlib
    h = hashlib.sha1()
    for name in PI_FILES:
        try:
            h.update(Path(root, name).read_bytes().replace(b'\r\n', b'\n'))
        except OSError:
            h.update(b'missing ' + name.encode())
    return h.hexdigest()[:12]


def load_cal(path=None):
    return json.loads(Path(path or CAL_PATH).read_text(encoding='utf-8-sig'))


def state_text(bus, busy, standing, alive, torque_on, fell=False):
    if not bus:
        return '미연결 · 화면 시뮬레이션만'
    if busy:
        return '동작 전송 중'
    if standing:
        return '기립 대기 · 토크 ON'
    if alive:
        return '기립 자세로 이동 중'
    if fell:
        return '넘어짐 감지 · 토크 OFF'
    return '연결됨 · 토크 ON (전송 멈춤)' if torque_on else '연결됨 · 토크 OFF'


class Hardware:
    """100 Hz position streaming to 12 STS3250 servos from a timing thread.
    Without an IMU the robot is driven open loop. With `imu` set (an object whose sample() returns roll, pitch, tilt,
    gx, gy, ok) the trunk feedback of thubo_walk.simulate is added to every command and a fall switches the torque off."""
    def __init__(self, log, log_dir=None, cal=load_cal):
        self.log = log; self.cal = cal; self.bus = None; self.thread = None; self.stop = threading.Event(); self.jobs = []; self.lock = threading.Lock()
        self.standing = False; self.busy = False; self.torque_on = False; self.load_scale = np.full(12, .5)
        self.ids = list(range(1, 13)); self.last = None; self.port = None; self.first = ''; self.tel = None
        self.log_dir = log_dir; self.log_sim = False; self.csv = None; self.rows = []; self.tick = 0; self.t_start = 0.
        self.blind_told = False; self.pol_cmd = np.zeros(3); self.pol_quit = False; self.pol_info = None; self.sync_ok = None
        self.recovered_imu = None; self.imu = None; self.imu_stand = False; self.fb_on = True; self.fb = dict(ankle_p=0., ankle_d=.05, hip_p=.25, max_offset=.12, head=1.)      # gains of thubo_walk.Feedback; head = heading hold on (1) / off (0)
        self.head_ref = None; self.yoff = np.zeros(2); self.head_err = None; self.head_lost = False; self.trim_req = None; self.trim_res = None; self.zero_goal = None; self.shift = np.zeros(12)
        self.tilt_limit = np.deg2rad(35.); self.att = None; self.tilted = 0; self.fell = False; self.peak_tilt = 0.
        self.part = None; self.keep_lock = threading.Lock(); threading.Thread(target=self.keeper, daemon=True).start()
        self.servo_speed = SERVO_SPEED; self.servo_dead = SERVO_DEAD      # None / 0 = leave the servos as they are / no limit
        self.hzw_live = 0.; self.hzw_active = False; self.hzw_speed = .10
        self.auto_mount = True; self.want_mount = False; self.nod_now = False      # find the IMU mounting by a small forward lean (nod): before the first motion, or at once on request

    def keeper(self):
        """Once a second: what the walk in progress has recorded so far goes into policy_<time>.part (float32 rows of 60: time,
        47 observations, 12 targets), and the system is told to write everything to the card now. The Orange Pi mounts its card
        with commit=600: when the power went during the walk of 2026-12-15 evening, the walk's log and two files saved minutes
        earlier (zeros, IMU mounting) were lost. After a walk that ended properly the .part file is replaced by the .npz."""
        while True:
            time.sleep(1.)
            with self.keep_lock:
                part = self.part
                if part and len(part['rec']) > part['n']:
                    rows = part['rec'][part['n']:]
                    try:
                        with open(part['path'], 'ab') as fh:
                            fh.write(np.asarray(rows, np.float32).tobytes())
                        part['n'] += len(rows)
                    except (OSError, ValueError):
                        pass
            if self.bus and self.port != sb.SIM_PORT and hasattr(os, 'sync'):
                os.sync()

    def health(self):
        """Lines for the panel: supply/temperature, left vs right peak load and tracking error of the last motion, IMU."""
        if not self.bus:
            return ''
        t = self.tel
        if t is None:
            return self.first + self.imu_text()
        L, R = slice(0, 6), slice(6, 12)
        return (f'전압 최저 {t["volt"].min():.1f} V · 최고 온도 {t["temp"].max():.0f} °C · 통신 오류 {self.bus.errors}\n'
                f'최대 부하 좌 {100 * t["peak_load"][L].max():.0f}% / 우 {100 * t["peak_load"][R].max():.0f}% · 추종 오차 좌 {t["peak_err"][L].max():.1f}° / 우 {t["peak_err"][R].max():.1f}°'
                + self.imu_text())

    def imu_text(self):
        if self.imu is None:
            return ''
        s = self.att if self.alive() else self.imu.sample()
        if s is None:
            return '\nIMU: 데이터 없음'
        if not s['ok']:
            if getattr(self.imu, 'mount', True):
                return '\nIMU: 데이터 끊김 (보정 꺼짐)'
            return '\nIMU: 값 수신 중 · ' + ('첫 동작 직전에 자동으로 방향을 맞춥니다' if self.can_nod() else '장착 보정 전 (보정·보호 꺼짐)')
        head = '' if self.head_err is None else f' · 방향 오차 {np.rad2deg(self.head_err):+.1f}°'
        return f'\nIMU 앞뒤 {np.rad2deg(s["pitch"]):+.1f}° · 좌우 {np.rad2deg(s["roll"]):+.1f}° · 최대 {np.rad2deg(self.peak_tilt):.1f}°{head} · 보정 {"ON" if self.fb_on else "OFF"}'

    def alive(self):
        return bool(self.thread and self.thread.is_alive())

    def can_nod(self):
        return bool(self.auto_mount and self.imu is not None and getattr(self.imu, 'auto', False) and hasattr(self.imu, 'set_mount'))

    def nod(self, base):
        """Find how the IMU sits in the pelvis without the user. Standing still gives 'up' = pelvis +Z; then both hips lean the
        trunk forward by NOD and back, and the way 'up' moved gives pelvis +Y (same rule as bno085.mount_from_poses).
        Runs inside the streaming thread. Refuses the result unless the trunk really leaned about NOD and came back
        (hanging or hand-held robot, feet slipping): the IMU then stays unused. Returns True when the mounting was set."""
        imu = self.imu; lean = np.zeros(12); lean[[HP, 6 + HP]] = -NOD; self.pace = time.perf_counter()      # hip pitch + swings the leg back = trunk back, so lean with -
        hold = lambda q, n, collect=False: self.hold(q, n, 'imu_mount', collect); mean = self.mean_up
        ramp = lambda a, b, n=NOD_RAMP: self.glide(base + a * lean, base + b * lean, n, 'imu_mount')
        ang = lambda a, b: float(np.rad2deg(np.arccos(np.clip(a @ b, -1, 1))))
        try:
            self.log('IMU 방향을 자동으로 맞춥니다: 몸통을 앞으로 조금 숙였다가 돌아옵니다 (약 6초).')
            u0, s0 = mean(hold(base, 40, True)); ramp(0, 1); hold(base + lean, 50); u1, s1 = mean(hold(base + lean, 40, True)); ramp(1, 0); hold(base, 50); u2, s2 = mean(hold(base, 40, True))
            a, back, want = ang(u0, u1), ang(u0, u2), float(np.rad2deg(NOD))
            if max(s0, s1, s2) > NOD_SHAKE or back > NOD_BACK:
                raise ValueError(f'로봇이 가만히 있지 않았습니다 (흔들림 {max(s0, s1, s2):.1f}°, 돌아온 뒤 차이 {back:.1f}°)')
            if not .5 * want <= a <= 1.5 * want:
                raise ValueError(f'몸통이 {a:.1f}° 움직였습니다 (기대 {want:.0f}°)')
            y = np.cross(u1, u0); y /= np.linalg.norm(y); x = np.cross(y, u0); imu.set_mount([x, y, u0], a)
            self.tilted = 0; self.peak_tilt = 0.; self.log(f'IMU 방향을 맞췄습니다 (몸통 숙임 {a:.1f}°). 이제 자세 보정과 넘어짐 보호를 씁니다.'); return True
        except InterruptedError:
            return False
        except (ValueError, IOError) as e:
            self.log(f'IMU 방향 자동 맞춤 실패: {e}. 로봇이 바닥에 서 있고 손을 뗀 상태여야 합니다. 이번에는 IMU 없이(오픈루프) 움직이고, 다음 동작 전에 다시 시도합니다.'); return False

    def hold(self, q, n, tag, collect=False):
        """Stream the pose q for n periods (streaming thread only); with collect, return the 'up' directions the IMU saw."""
        ups = []
        for _ in range(n):
            if self.stop.is_set():
                raise InterruptedError
            self.send(self.counts(q)); self.sample(tag)
            if collect:
                u = self.imu.up(); ups.append(u) if u else None
            self.pace = max(self.pace + .01, time.perf_counter() - .02); time.sleep(max(self.pace - time.perf_counter(), 0))
        return np.array(ups)

    def glide(self, q0, q1, n, tag):
        for k in range(1, n + 1):
            s = k / n; self.hold(q0 + (3 * s * s - 2 * s ** 3) * (q1 - q0), 1, tag)

    @staticmethod
    def mean_up(ups):
        """(mean direction, rms deviation from it in deg) of the collected 'up' directions. (The largest single deviation,
        used until 2026-12-16, refused a robot that only swayed as every standing robot does.)"""
        if len(ups) < 10:
            raise IOError('IMU 데이터가 오지 않습니다')
        u = ups.mean(0); u /= np.linalg.norm(u); return u, float(np.rad2deg(np.sqrt(np.mean(np.arccos(np.clip(ups @ u / np.linalg.norm(ups, axis=1), -1, 1)) ** 2))))

    def trim(self, base):
        """How far the pelvis leans while the robot stands, for the zero trim. Standing alone cannot tell a leaning pelvis from
        a tilted sensor, so this takes the sensor board to be fixed flat on the pelvis (one board axis along pelvis up, turned
        any way about it): the board axis nearest to 'up' is then the true vertical of the pelvis, and what 'up' misses it by
        is the lean. The mounting is set accordingly, so the IMU reports the true lean from now on; the result waits in
        trim_res for the control program, which turns it into zero corrections. Streaming thread only."""
        imu = self.imu; self.pace = time.perf_counter(); deg = lambda v: float(np.rad2deg(v))
        try:
            self.hold(base, 80, 'imu_trim'); u0, shake = self.mean_up(self.hold(base, TRIM_N, 'imu_trim', True)); M = np.array(imu.mount, float)      # plain stand pose, feedback off, settled
            if shake > TRIM_SHAKE:
                raise ValueError(f'로봇이 가만히 있지 않았습니다 (흔들림 {shake:.1f}°)')
            k = int(np.argmax(np.abs(u0))); z = np.zeros(3); z[k] = np.sign(u0[k]); x = M[0] - (M[0] @ z) * z; x /= np.linalg.norm(x); N = np.array([x, np.cross(z, x), z])
            up = N @ u0; pitch, roll, lean = float(np.arcsin(np.clip(-up[0], -1, 1))), float(np.arctan2(up[1], up[2])), deg(np.arccos(np.clip(up[2], -1, 1)))
            if lean > TRIM_MAX:
                raise ValueError(f'IMU가 본 기울기가 {lean:.1f}° 입니다 ({TRIM_MAX:.0f}° 초과): 센서 보드가 골반에 평평하게 붙어 있지 않거나 영점이 크게 틀렸습니다')
            imu.set_mount(N.tolist(), lean); self.tilted = 0; self.peak_tilt = 0.
            self.trim_res = dict(ok=True, pitch=deg(pitch), roll=deg(roll), shake=shake, t=time.time())
            self.log(f'IMU 측정: 서 있을 때 몸통이 앞뒤 {deg(pitch):+.1f}°(＋ 앞), 좌우 {deg(roll):+.1f}°(＋ 오른쪽) 기울어 있습니다 (센서 보드가 골반에 평평하게 붙어 있다고 본 값).')
        except InterruptedError:
            self.trim_res = dict(ok=False, text='중단되었습니다.', t=time.time())
        except (ValueError, IOError) as e:
            self.trim_res = dict(ok=False, text=str(e), t=time.time()); self.log(f'IMU 몸통 기울기 측정 실패: {e}.')

    def imu_trim(self):
        """Ask the streaming thread to measure the standing lean of the pelvis (see trim); the answer appears in trim_res."""
        if not self.can_nod():
            raise RuntimeError('Orange Pi에 연결된 IMU(BNO085)가 있어야 합니다.')
        if not self.standing or self.busy or self.jobs:
            raise RuntimeError('로봇이 바닥에 서서 가만히 있을 때(기립 대기) 누르세요.')
        self.trim_res = None; self.trim_req = True

    def set_shift(self, counts, saved=False):
        """Trunk jog of the zero window: stand with the zeros of the calibration file moved by `counts` (12 numbers), gliding
        there one count per 10 ms. Nothing is written; the next stand starts from the file again. (saved: the control
        program has just written the file - it is read again here either way.)"""
        self.shift = np.asarray(counts, float)
        if self.alive():
            cal = self.cal(); self.zero_goal = np.array([cal['joints'][n]['zero_count'] for n in NAMES], float) + self.shift

    def rezero(self):
        """The calibration was changed while the robot stands: glide to the new zeros."""
        self.set_shift(self.shift)

    def heading(self, s, wl, plan):
        """Hip-yaw offsets (left, right) that keep the walking direction. plan = heading the motion table wants now, relative
        to the start of the motion (None while standing). A foot in the air is turned so that it lands pointing along the
        planned direction, whatever the pelvis does; once it carries the robot alone, its offset goes back to zero, which
        turns the pelvis onto the planned direction. Nothing changes while both feet are on the floor."""
        y = s.get('yaw') if s and s['ok'] else None
        if y is None or not self.fb_on or not self.fb.get('head') or self.head_lost:
            self.yoff -= np.clip(self.yoff, -HEAD_STANCE / 4, HEAD_STANCE / 4); self.head_ref = None; self.head_err = None; return self.yoff
        if plan is None:
            return self.yoff
        if self.head_ref is None:
            self.head_ref = y
        e = (y - self.head_ref - plan + np.pi) % (2 * np.pi) - np.pi; self.head_err = e
        if abs(e) > HEAD_LOST:
            self.head_lost = True; self.log(f'실기: 방향이 계획과 {np.rad2deg(abs(e)):.0f}° 어긋나 이번 동작에서는 방향 유지를 풉니다 (매달린 상태이거나 발이 크게 미끄러짐).'); return self.yoff
        for leg, wt in enumerate((wl, 1 - wl)):
            if wt < .1:
                self.yoff[leg] += np.clip(np.clip(-e, -HEAD_MAX, HEAD_MAX) - self.yoff[leg], -HEAD_SWING, HEAD_SWING)
            elif wt > .9:
                self.yoff[leg] -= np.clip(self.yoff[leg], -HEAD_STANCE, HEAD_STANCE)
        return self.yoff

    def state(self):
        return state_text(self.bus, self.busy, self.standing, self.alive(), self.torque_on, self.fell)

    def open(self, port):
        self.close(); self.bus = sb.Bus(port); self.port = port; return self.bus

    def close(self):
        self.halt()
        if self.bus:
            try:
                self.bus.close()
            except Exception:
                pass
        self.bus = None; self.torque_on = False; self.tel = None

    def check(self):
        """Load the saved calibration and make sure all 12 servos answer. Returns the bus voltage."""
        cal = self.cal()
        if not cal.get('calibrated'):
            raise RuntimeError('아직 영점 설정 전입니다.\n"영점 설정 / 보정" 창에서 ID·방향·영점을 확인하고 저장하세요.')
        self.ids = [cal['joints'][n]['id'] for n in NAMES]
        self.sign = np.array([cal['joints'][n]['direction'] for n in NAMES], float); self.zero = np.array([cal['joints'][n]['zero_count'] for n in NAMES], float)
        lim = [cal['limits_deg'][n.split('_', 1)[1]] for n in NAMES]; self.lo = np.deg2rad([l[0] for l in lim]); self.hi = np.deg2rad([l[1] for l in lim])
        missing = [i for i in self.ids if not self.bus.ping(i)]
        if missing:
            raise RuntimeError(f'응답하지 않는 서보 ID: {missing}\n전원·배선·ID·통신속도(1 Mbps)를 확인하세요.')
        st = [self.bus.status(i) for i in self.ids]; volt = min(s[0] for s in st)
        self.tel = dict(volt=np.array([s[0] for s in st]), temp=np.array([s[1] for s in st], float), load=np.array([s[2] for s in st]), err=np.zeros(12),
                        peak_load=np.zeros(12), peak_err=np.zeros(12))
        if volt < 9.5:
            raise RuntimeError(f'서보 전압이 {volt:.1f} V 입니다. 전원을 확인하세요.')
        return volt

    def connect(self, port):
        """Open the port and see which servos answer (read only; needs no calibration). Returns (ids, volts)."""
        try:
            self.open(port)
        except Exception as e:
            raise RuntimeError(f'{port} 포트를 열 수 없습니다.\n다른 프로그램(FEETECH FD, 시리얼 모니터 등)이 쓰고 있는지 확인하세요.\n\n{e}')
        try:
            found = [i for i in range(1, 31) if self.bus.ping(i)]
            if not found:
                raise RuntimeError(f'{port} 포트는 열렸지만 응답하는 서보가 없습니다 (ID 1~30, 1 Mbps).\n서보 전원(12 V)과 신호선 연결을 확인하세요.')
            st = [self.bus.status(i) for i in found]; volt = min(s[0] for s in st); self.fell = False
            self.first = f'전압 {volt:.1f} V · 최고 온도 {max(s[1] for s in st)} °C · 응답 서보 {len(found)}개'
            return found, volt
        except Exception:
            self.close(); raise

    def counts(self, q):
        return np.clip(np.round(self.zero + self.sign * np.clip(q, self.lo, self.hi) * 4096 / (2 * np.pi)), 0, 4095)

    def hold_q(self):
        return self.stand_ref + self.load_scale * (self.stand_cmd - self.stand_ref)

    def hold_counts(self):
        return self.counts(self.hold_q())

    def stand(self, stand_ref, stand_cmd, ramp_s=3.0, imu=False):
        """Torque on and move smoothly from the present pose to the standing pose, then wait for motions. With imu the robot
        rises by itself from a slack pose: slowly, the trunk kept upright by the IMU all the way, torque off if it tips over."""
        if self.alive():
            raise RuntimeError('이미 전송 중입니다.')
        if imu:
            a = self.imu.sample() if self.imu is not None else None
            if a is None or not a['ok']:
                raise RuntimeError('IMU 값이 없거나 IMU 방향을 아직 맞추지 않았습니다.\n"서기"로 한 번 세워 IMU 방향을 맞춘 뒤에 IMU 기립을 쓸 수 있습니다.')
            if a['tilt'] > STAND_TILT:
                raise RuntimeError(f'몸통이 이미 {np.rad2deg(a["tilt"]):.0f}° 기울어 있습니다 ({np.rad2deg(STAND_TILT):.0f}° 초과).\n몸통을 세운 상태(쪼그려 앉았거나 매달린 상태)에서만 일어섭니다.')
            ramp_s = max(ramp_s, STAND_S)
        self.imu_stand = bool(imu)
        self.check(); self.stand_ref = np.asarray(stand_ref, float); self.stand_cmd = np.asarray(stand_cmd, float)
        now = np.array([self.bus.position(i) for i in self.ids], float)
        if np.abs(now - self.hold_counts()).max() > 1200:
            raise RuntimeError('현재 자세가 기립 자세와 105° 넘게 다른 관절이 있습니다.\n영점 설정을 확인하거나 로봇을 선 자세 근처에 두세요.')
        self.shift = np.zeros(12); self.stop.clear(); self.clear(); self.fell = False; self.tilted = 0; self.peak_tilt = 0.; self.head_ref = None; self.head_err = None; self.yoff[:] = 0; self.trim_req = None; self.zero_goal = None
        self.thread = threading.Thread(target=self.run, args=(now, ramp_s), daemon=True); self.thread.start()

    def set_stand(self, stand_ref, stand_cmd):
        self.stand_ref = np.asarray(stand_ref, float); self.stand_cmd = np.asarray(stand_cmd, float)

    def push(self, motion, name='motion'):
        with self.lock:
            if len(self.jobs) < QUEUE_MAX:
                self.jobs.append((name, motion))

    # ---- walking with a learned policy (rl_policy) ----
    def hzw(self, cycles, mode="imu", speed=.10, identity=None):
        from HZW import robot
        speed = robot.velocity(speed)
        if mode == "cem" and identity != robot.PROFILE.identity:
            raise ValueError("Selected HZW weights do not match the Orange Pi")
        if mode not in ("imu","cem") or type(cycles) is not int or cycles not in robot.CYCLES:
            raise ValueError("Unsupported HZW cycle count")
        why = self.can_policy(self.hzw_imu())
        if why:
            raise RuntimeError(why)
        robot.check(self)
        with self.lock:
            if self.hzw_active or self.jobs or self.busy or self.stop.is_set():
                raise RuntimeError("HZW requires idle standing")
            self.hzw_live = time.monotonic()
            self.hzw_speed = speed
            self.hzw_active = True
            self.pol_quit = False
            self.jobs.append(('hzw', dict(cycles=cycles, mode=mode)))

    def hzw_imu(self):
        return self.recovered_imu if self.recovered_imu is not None else self.imu

    def can_policy(self, sensor=None):
        """'' when a policy walk can start now, else the reason."""
        imu = self.imu if sensor is None else sensor
        s = imu.sample() if imu is not None else None
        if imu is None or (s is not None and ('yaw' not in s or 'gz' not in s)):
            return '강화학습 보행에는 자이로와 방향까지 주는 IMU가 필요합니다: Orange Pi에 연결된 BNO085로만 할 수 있습니다.'
        if s is None or s.get('age', 0.) > .1:
            return 'IMU 데이터가 오지 않습니다 (센서가 재시작했거나 배선이 빠졌습니다). 자동으로 다시 켜는 중입니다: 잠시 뒤 상태 줄에 IMU 각도가 다시 보이면 누르세요. 계속 안 오면 센서 전원(VIN)·GND 선을 확인하세요.'
        if not s['ok']:
            return 'IMU 방향이 아직 맞춰지지 않았습니다: 로봇을 바닥에 세우고 손을 뗀 뒤 "IMU 자동 영점"을 먼저 누르세요.'
        if not self.standing or self.busy or self.jobs:
            return '로봇이 바닥에 서서 가만히 있을 때(기립 대기) 누르세요.'
        if np.rad2deg(s.get('tilt', 0.)) > POL_TILT_START:
            return (f'서 있는데 IMU는 몸통이 {np.rad2deg(s["tilt"]):.1f}° 기울었다고 읽습니다 ({POL_TILT_START:.0f}° 초과). 눈으로 봐서 몸통이 똑바르면 IMU 보드가 움직인 것입니다: '
                    '보드를 골반에 단단히 고정하고 "장착 보정"을 다시 하세요. 실제로 기울어 있으면 영점을 다시 잡으세요. 이 상태로 걸으면 정책이 넘어지는 중이라고 보고 크게 움직입니다.')
        if self.tel is None or not np.isfinite(self.tel['volt']).all():
            return "Servo voltage telemetry unavailable"
        v = float(np.min(self.tel['volt']))
        if v < POL_VOLT:
            return f"Servo supply below running limit ({v:.1f} V)"
        if v < POL_VOLT_START:
            return f'배터리 전압이 {v:.1f} V 입니다. 3셀 리튬 배터리는 완충 12.6 V이고, {POL_VOLT_START} V 아래에서는 걷는 동안 전압이 무너져 서보가 힘을 잃습니다. 충전한 뒤 누르세요.'
        return ''

    def policy(self, pol, cmd, seconds, scale=None):
        """Walk with the policy `pol` (rl_policy.Policy, or a policy file / its bytes): cmd = (forward m/s, left m/s, turn rad/s) for `seconds`."""
        why = self.can_policy()
        if why:
            raise RuntimeError(why)
        pol = pol if isinstance(pol, rl_policy.Policy) else rl_policy.Policy.load(pol)
        if pol.meta.get('not_for_robot') and self.port != sb.SIM_PORT:
            raise RuntimeError('이 정책은 실제 로봇에서 쓰지 못하게 막혀 있습니다: ' + str(pol.meta['not_for_robot']))
        if not 0 < float(pol.meta.get('target_rate') or 0) <= POL_RATE and self.port != sb.SIM_PORT:
            raise RuntimeError(f'이 정책에는 관절 속도 상한이 없습니다 (실제 로봇은 초당 {np.rad2deg(POL_RATE):.0f}° 이하로 제한된 정책만 걷습니다).')
        if not 0 < float(pol.meta.get('target_wn') or 0) <= POL_WN and self.port != sb.SIM_PORT:
            raise RuntimeError('이 정책에는 떨림을 막는 목표 필터가 없습니다 (실제 로봇은 관절 목표에 2차 저역 필터를 넣어 학습한 정책만 걷습니다).')
        self.policy_cmd(cmd); self.pol_quit = False
        with self.lock:
            self.jobs.append(('policy', dict(policy=pol, seconds=float(np.clip(seconds, 1., POL_TMAX)), scale=scale)))   # scale: a smaller action scale than the trained one (Policy.size)

    def policy_cmd(self, cmd):
        self.pol_cmd = np.clip(np.asarray(cmd, float), POL_CMD[0], POL_CMD[1])

    def policy_stop(self):
        """End the walk in an orderly way: the policy stands on the spot, then the robot returns to the stand pose."""
        self.pol_quit = True

    def joints(self, last):
        """Angles of all 12 joints now (rad, model signs): one SYNC READ; a servo that did not answer is asked once more
        on its own and keeps its last value if it stays silent."""
        K = 2 * np.pi / 4096; q = last.copy(); raw = self.bus.sync_read(self.ids, sb.PRESENT, 2, wait=.008) if self.sync_ok is not False else [None] * 12
        if self.sync_ok is None:                             # first look: do these servos know SYNC READ at all?
            self.sync_ok = sum(d is not None for d in raw) >= 6
            if not self.sync_ok:
                self.bus.errors -= 12; self.log('서보가 동시 읽기(SYNC READ)에 답하지 않아 하나씩 읽습니다: 주기가 늦어질 수 있습니다.')
        for i, d in enumerate(raw):
            if d is None:
                try:
                    d = self.bus.read(self.ids[i], sb.PRESENT, 2)
                except IOError:
                    self.miss[i] += 1; continue
            v = int.from_bytes(d, 'little'); v = -(v & 0x7FFF) if v & 0x8000 else v; q[i] = self.sign[i] * (v - self.zero[i]) * K; self.miss[i] = 0
        if self.miss.max() > POL_MISS:
            raise IOError(f'{NAMES[int(self.miss.argmax())]} 서보가 응답하지 않습니다')
        return q

    def run_policy(self, job, base):
        """A walk with a learned policy, inside the streaming thread (see rl_policy.Walk for its phases). Every 20 ms all
        joint angles and the IMU go into the policy and its joint targets go out; in between the same targets are sent
        again. A trunk beyond the tilt limit switches the torque off as in a table motion; a silent IMU or servo ends the
        walk and the robot glides back to the stand pose. Returns the pose the robot holds afterwards (None after a fall)."""
        pol = job['policy']; scale = pol.size(job.get('scale')); walk = rl_policy.Walk(pol, base, self.hold_q(), job['seconds']); stamp = time.strftime('%Y%m%d_%H%M%S')
        with self.keep_lock:
            self.part = dict(path=self.csv.with_name(f'policy_{stamp}.part'), rec=walk.rec, n=0) if self.csv else None
        self.miss = np.zeros(12, int); blind = 0; late = 0; state = dict(q=np.asarray(base, float), s=None); text = '끝'; low = 0; lean = 0; shake = []; jumps = []; n_rec = 0; prev = None
        self.tel['peak_load'][:] = 0; self.tel['peak_err'][:] = 0; self.peak_tilt = 0.; self.tilted = 0; self.pace = time.perf_counter(); info = self.pol_info = dict(active=True, phase='in', t=0., late=0, text='')

        def sense():
            state['q'] = self.joints(state['q']); s = state['s']
            return state['q'], np.array([s['gx'], s['gy'], s['gz']]), rl_policy.gravity(s['roll'], s['pitch']), s['yaw']
        try:
            while not walk.done:
                if self.stop.is_set():
                    raise InterruptedError
                s = self.imu.sample() if self.imu is not None else None
                if s is not None and s['ok']:
                    state['s'] = self.att = s; blind = 0; self.tilted = self.tilted + 1 if s['tilt'] > self.tilt_limit else 0; self.peak_tilt = max(self.peak_tilt, s['tilt'])
                else:
                    blind += 1
                    if blind > 2 * POL_MISS or state['s'] is None:
                        raise IOError('IMU 데이터가 끊겼습니다')
                if self.tilted >= TILT_TICKS:
                    self.fall(); text = '넘어짐 감지 · 토크 OFF'; return None
                target = walk.tick(sense, self.pol_cmd, self.pol_quit); self.send(self.counts(target)); self.sample('policy_' + walk.phase)
                # three guards against a walk that hurts the robot: supply collapsing, trunk buzzing, targets jumping
                v = float(self.tel['volt'][(self.tick - 1) % 12]); low = low + 1 if v < POL_VOLT else 0
                if low >= POL_VOLT_N:
                    raise IOError(f'서보 전압이 {v:.1f} V까지 떨어졌습니다 (전원이 전류를 못 댑니다: 배터리 충전 상태·전원 용량·전원선 굵기 확인)')
                if walk.phase == 'walk' and len(walk.rec) > n_rec:
                    n_rec = len(walk.rec); lean = lean + 1 if s is not None and s['ok'] and s['tilt'] > POL_TILT else 0
                    if lean >= POL_TILT_N:
                        raise IOError(f'몸통이 {np.rad2deg(s["tilt"]):.0f}° 기울었습니다 ({np.rad2deg(POL_TILT):.0f}° 초과): 넘어지기 전에 걸음을 멈춥니다')
                    shake = (shake + [s['gx'] ** 2 + s['gy'] ** 2] if s is not None and s['ok'] else shake)[-25:]
                    jumps = (jumps + [float(np.abs(target - prev).mean())] if prev is not None else jumps)[-25:]; prev = np.array(target)
                    if len(shake) == 25 and np.sqrt(np.mean(shake) / 2) > POL_SHAKE:
                        raise IOError(f'몸통이 심하게 떨립니다 (초당 {np.rad2deg(np.sqrt(np.mean(shake) / 2)):.0f}°): 이 정책은 실제 로봇에 맞지 않습니다')
                    if len(jumps) == 25 and np.mean(jumps) > POL_JUMP:
                        raise IOError(f'정책의 관절 목표가 한 주기에 평균 {np.rad2deg(np.mean(jumps)):.0f}°씩 튑니다: 이 정책은 실제 로봇에 맞지 않습니다')
                info.update(phase=walk.phase, t=walk.time, late=late)
                if self.pace + .015 < time.perf_counter():
                    late += 1
                self.pace = max(self.pace + .01, time.perf_counter() - .02); time.sleep(max(self.pace - time.perf_counter(), 0))
        except InterruptedError:
            text = '중단'
        except IOError as e:
            text = f'중단 ({e})'; self.log(f'강화학습 보행을 멈춥니다: {e}. 기립 자세로 돌아갑니다.')
            try:
                self.pace = time.perf_counter()
                if walk.phase == 'walk':                     # broken off in the middle of a step: first both feet down in the policy's crouch, then up
                    self.glide(walk.target, pol.q0, N_DOWN, 'policy_out'); self.glide(pol.q0, pol.q0, N_DOWN, 'policy_out'); self.glide(pol.q0, self.hold_q(), N_BACK, 'policy_out')
                else:
                    self.glide(walk.target, self.hold_q(), N_BACK, 'policy_out')
            except (InterruptedError, IOError):
                pass
        finally:
            self.flush(); self.head_ref = None; rec = np.array(walk.rec)
            with self.keep_lock:
                part, self.part = self.part, None
            if self.csv and len(rec):
                try:
                    np.savez_compressed(self.csv.with_name(f'policy_{stamp}.npz'), t=rec[:, 0], obs=rec[:, 1:48], target=rec[:, 48:], iteration=pol.meta.get('iteration', -1), scale=scale, cmd=np.asarray(self.pol_cmd, float))
                    part and part['path'].unlink(missing_ok=True)
                except OSError:
                    pass
            text = f'강화학습 보행 {text}: 동작 크기 {scale:.2f}, {walk.time:.1f}초, 최대 기울기 {np.rad2deg(self.peak_tilt):.1f}°' + (f', 늦은 주기 {late}개' if late else ''); self.pol_info = dict(active=False, phase='', t=walk.time, late=late, text=text); self.log('실기: ' + text)
        return self.hold_q().copy()

    def feedback(self, wl, plan=None):
        """Joint offsets (rad) from the trunk attitude: gyro damping at the stance ankles, tilt correction at the hips
        (same law and signs as thubo_walk.simulate), and the heading hold at the hip yaws. wl = share of the weight on
        the left foot, plan = planned heading (see heading). Zero without a usable IMU."""
        off = np.zeros(12); s = self.imu.sample() if self.imu is not None else None; self.att = s
        off[[YAW, 6 + YAW]] = self.heading(s, wl, plan)
        if s is None or not s['ok']:
            self.tilted = 0; return off
        self.tilted = self.tilted + 1 if s['tilt'] > self.tilt_limit else 0; self.peak_tilt = max(self.peak_tilt, s['tilt'])
        if not self.fb_on:
            return off
        f = self.fb; m = f['max_offset']
        for leg, wt in enumerate((wl, 1 - wl)):
            o = 6 * leg
            off[o + AP] = np.clip(wt * (f['ankle_p'] * s['pitch'] + f['ankle_d'] * s['gy']), -m, m); off[o + AR] = np.clip(wt * (f['ankle_p'] * s['roll'] + f['ankle_d'] * s['gx']), -m, m)
            off[o + HP] = np.clip(f['hip_p'] * s['pitch'], -m, m); off[o + HR] = np.clip(f['hip_p'] * s['roll'], -m, m)
        return off

    def fall(self):
        """Called from the streaming thread when the trunk stayed beyond the tilt limit: servos off, so they do not fight the floor."""
        self.fell = True; self.stop.set(); self.clear()
        try:
            self.bus.torque_off_all(); self.bus.torque(self.ids, False)
        finally:
            self.torque_on = False
        self.log(f'실기: 기울기 {np.rad2deg(self.att["tilt"]):.0f}° — 넘어짐으로 판단해 모든 서보의 토크를 껐습니다.')

    def sample(self, tag, keep=True):
        """Read one servo per command period (position, load, voltage, temperature): 12 servos take 0.12 s."""
        i = self.tick % 12; self.tick += 1
        try:
            d = self.bus.read(self.ids[i], sb.PRESENT, 15)          # 56 position .. 60 load, 62 volt, 63 temperature .. 69 current
        except IOError:
            return
        cur = int.from_bytes(d[13:15], 'little'); cur = (-(cur & 0x7FFF) if cur & 0x8000 else cur) * 6.5
        pos = int.from_bytes(d[:2], 'little'); pos = -(pos & 0x7FFF) if pos & 0x8000 else pos
        load = int.from_bytes(d[4:6], 'little'); load = (-(load & 0x3FF) if load & 0x400 else load & 0x3FF) / 1000
        t = self.tel; err = float((self.last[i] - pos) * self.sign[i] * 360 / 4096)
        t['volt'][i] = d[6] / 10; t['temp'][i] = d[7]; t['load'][i] = load; t['err'][i] = err
        t['peak_load'][i] = max(t['peak_load'][i], abs(load)); t['peak_err'][i] = max(t['peak_err'][i], abs(err))
        if keep and self.csv:
            a = self.att; att = (f'{np.rad2deg(a["roll"]):.2f}', f'{np.rad2deg(a["pitch"]):.2f}') if a and a['ok'] else ('', '')
            self.rows.append((f'{time.perf_counter() - self.t_start:.3f}', tag, NAMES[i], int(self.last[i]), pos, f'{err:.2f}', load, f'{cur:.0f}', d[6] / 10, d[7]) + att)

    def flush(self):
        if self.csv and self.rows:
            new = not self.csv.exists()
            with open(self.csv, 'a', encoding='utf8') as fh:
                if new:
                    fh.write('time_s,phase,joint,goal_count,present_count,error_deg,load,current_mA,volt,temp_C,imu_roll_deg,imu_pitch_deg\n')
                fh.writelines(','.join(map(str, r)) + '\n' for r in self.rows)
        self.rows = []

    def clear(self):
        with self.lock:
            if any(j[0]=='hzw' for j in self.jobs):
                self.hzw_active = False
            self.jobs.clear()

    def servo_setup(self):
        """Before the torque comes on: the dead zone goes into the servos that have another one (EEPROM, so only then)."""
        if self.servo_dead is None:
            return
        new, bad = [], []
        for i in self.ids:
            try:
                if self.bus.set_dead_zone(i, self.servo_dead):
                    new.append(i)
            except (IOError, ValueError) as e:
                bad.append(i); why = e
        if new:
            self.log(f'서보 불감대를 {int(self.servo_dead)}칸(±{int(self.servo_dead) * 360 / 4096:.2f}°)으로 저장했습니다: ID {", ".join(map(str, new))} (서보의 EEPROM에 남습니다).')
        if bad:
            self.log(f'서보 불감대를 쓰지 못했습니다: ID {", ".join(map(str, bad))} ({why}). 이 서보들은 이전 값으로 움직입니다.')

    def send(self, target, step=MAX_STEP):
        self.last = self.last + np.clip(target - self.last, -step, step); self.bus.sync_goal(self.ids, self.last)

    def run(self, now, ramp_s):
        bus = self.bus; slow = getattr(bus.s, 'timeout', None); self.t_start = time.perf_counter(); self.rows = []; self.csv = None
        if self.log_dir and (self.port != sb.SIM_PORT or self.log_sim):
            Path(self.log_dir).mkdir(exist_ok=True); self.csv = Path(self.log_dir) / f'run_{time.strftime("%Y%m%d_%H%M%S")}.csv'
        try:
            self.servo_setup(); limit = int(self.servo_speed or 0)
            if slow is not None:
                bus.s.timeout = 0.005                                # a lost reply may not hold the 10 ms command stream for long
            bus.prepare(self.ids, limit); self.last = now.copy(); bus.sync_goal(self.ids, now); bus.torque(self.ids, True); self.torque_on = True
            n = max(int(ramp_s * 100), 1); t0 = time.perf_counter(); tip = 0
            for k in range(1, n + 1):
                if self.stop.is_set():
                    return
                s = k / n; s = 3 * s * s - 2 * s ** 3; goal = self.hold_counts()
                if self.imu_stand:                           # rising alone: the IMU keeps the trunk upright (more and more as the legs take the load) and watches for tipping
                    goal = self.counts(self.hold_q() + s * self.feedback(.5)); a = self.att
                    tip = tip + 1 if a is not None and a['ok'] and a['tilt'] > STAND_TILT else 0
                    if tip >= STAND_TICKS or self.tilted >= TILT_TICKS:
                        self.log(f'실기: IMU 기립 중 몸통이 {np.rad2deg(a["tilt"]):.0f}° 기울어 토크를 껐습니다.'); self.fall(); return
                self.last = np.round(now + s * (goal - now)); bus.sync_goal(self.ids, self.last)
                time.sleep(max(t0 + k * .01 - time.perf_counter(), 0))
            self.standing = True; self.log('실기: 기립 자세에 도달했습니다. 기본 걸음 또는 RL 보행을 시작할 수 있습니다.')
            idle = 0; base = self.hold_q().copy(); t0 = time.perf_counter()
            if self.can_nod():                               # one quiet second on the stand pose before the IMU is trusted
                for k in range(1, 101):
                    if self.stop.is_set():
                        return
                    self.sample('stand', keep=False); time.sleep(max(t0 + k * .01 - time.perf_counter(), 0))
                a = self.imu.sample()
                if self.imu.mount and a and a['ok'] and a['tilt'] > STALE_TILT and max(abs(a['gx']), abs(a['gy']), abs(a['gz'])) < .05:
                    self.log(f'가만히 서 있는데 IMU가 {np.rad2deg(a["tilt"]):.0f}° 기울었다고 합니다: 저장된 센서 방향이 맞지 않아 다시 맞춥니다.'); self.imu.mount = None
                self.want_mount = not self.imu.mount; self.nod_now = False; t0 = time.perf_counter()
            while not self.stop.is_set():
                with self.lock:
                    job = self.jobs.pop(0) if self.jobs else None
                if job is None:
                    self.busy = False; idle += 1
                    if self.nod_now and self.can_nod():           # asked for from the panel while standing still
                        self.nod_now = False; self.busy = True; self.want_mount = not self.nod(base); self.busy = False; idle = 0; t0 = time.perf_counter(); continue
                    if self.trim_req is not None:                # zero trim by the IMU, asked for from the panel
                        self.trim_req = None; self.busy = True
                        if (not self.want_mount or self.nod(base)) and not self.stop.is_set() and self.imu.mount:
                            self.want_mount = False; self.trim(base)
                        else:
                            self.trim_res = dict(ok=False, text='IMU 방향을 먼저 맞추지 못했습니다 (로봇이 바닥에 서 있고 손을 뗀 상태여야 합니다).', t=time.time())
                        self.busy = False; idle = 0; t0 = time.perf_counter(); continue
                    if self.zero_goal is not None:               # new zeros from the control program: glide there
                        self.zero = self.zero + np.clip(self.zero_goal - self.zero, -1, 1); self.zero_goal = None if np.array_equal(self.zero, self.zero_goal) else self.zero_goal
                    if idle == HEAD_IDLE:
                        self.head_ref = None                     # a pause: the next motion keeps the direction the robot has then
                    base = base + np.clip(self.hold_q() - base, -CREEP, CREEP)     # load compensation or foot spacing changed: creep to the new stand pose
                    target = self.counts(base + self.feedback(.5))
                    if self.tilted >= TILT_TICKS:
                        self.fall(); return
                    if not np.array_equal(target, self.last):
                        self.send(target)
                    self.sample('stand', keep=idle % 10 == 0)
                    if idle % 100 == 0:
                        self.flush()
                    t0 = max(t0 + .01, time.perf_counter() - .02); time.sleep(max(t0 - time.perf_counter(), 0)); continue
                self.busy = True
                if job[0] == 'hzw':
                    from HZW import robot
                    base = robot.stream(self, job[1])
                    if base is None:
                        return
                    t0 = time.perf_counter(); idle = 0; continue
                if job[0] == 'policy':                           # a learned policy instead of a table
                    base = self.run_policy(job[1], base)
                    if base is None:
                        return
                    t0 = time.perf_counter(); idle = 0; continue
                if self.want_mount and self.can_nod():           # first motion: the robot stands free on the floor now, so this is the moment to find the IMU direction
                    self.want_mount = not self.nod(base)
                    if self.stop.is_set():
                        break
                name, job = job; table = job['qref'][:, 7:] + self.load_scale * (job['qcmd'] - job['qref'][:, 7:]); wl = job['wl']; late = 0
                a = self.imu.sample() if self.imu is not None else None; blind = self.fb_on and not (a and a['ok'])
                if blind and not self.blind_told:              # the user wants to walk by the IMU: say so when there is none to walk by
                    self.log('주의: IMU 값이 없어 이 동작은 IMU 보정 없이(오픈루프) 움직입니다. IMU 연결·방향 맞춤 상태를 확인하세요.')
                self.blind_told = blind
                self.head_lost = False; qw, qx, qy, qz = job['qref'][:, 3:7].T; plan = np.unwrap(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))); plan = plan - plan[0]
                need = int(np.ceil(TABLE_SPEED * 100 * np.abs(np.diff(self.counts(table), axis=0)).max())) if limit and len(table) > 1 else 0
                if need > limit:                              # a table moves the joints faster than the servos' limit: lift it for this motion
                    bus.prepare(self.ids, min(need, 0x7FFF))
                self.tel['peak_load'][:] = 0; self.tel['peak_err'][:] = 0; self.peak_tilt = 0.; t0 = time.perf_counter()
                for k in range(len(table)):
                    if self.stop.is_set():
                        break
                    q = table[k] + self.feedback(float(wl[k]), float(plan[k])); base = table[k]
                    if self.tilted >= TILT_TICKS:
                        self.fall(); return
                    self.send(self.counts(q)); self.sample(name)
                    lag = t0 + (k + 1) * .01 - time.perf_counter()
                    if lag > 0:
                        time.sleep(lag)
                    elif lag < -.02:
                        late += 1
                if need > limit:
                    bus.prepare(self.ids, limit)
                self.flush(); t0 = time.perf_counter(); idle = 0
                if self.head_ref is not None:                    # the next motion of a chain goes on from the planned direction, not from where this one ended up
                    self.head_ref = None if self.stop.is_set() else (self.head_ref + plan[-1] + np.pi) % (2 * np.pi) - np.pi
                if late:
                    self.log(f'실기: 명령 {late}개가 20 ms 넘게 늦었습니다 (제어 컴퓨터 부하 확인).')
        except Exception as e:
            self.log(f'실기 오류로 전송을 멈췄습니다: {e}')
        finally:
            self.busy = False; self.standing = False
            try:
                self.flush()
                if slow is not None:
                    bus.s.timeout = slow
            except Exception:
                pass

    def service_bus(self):
        """The servo bus for the zero-setting window (same call as the Orange Pi client's)."""
        return self.bus

    def halt(self):
        """Stop streaming; servos keep holding their last goal."""
        self.stop.set(); self.clear()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)
        self.standing = False; self.busy = False

    def emergency(self):
        """Torque off on every servo on the bus (robot goes limp)."""
        self.halt()
        if self.bus:
            try:
                self.bus.torque_off_all(); self.bus.torque(self.ids, False)
            finally:
                self.torque_on = False
