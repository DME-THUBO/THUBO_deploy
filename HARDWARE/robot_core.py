"""Orange Pi servo loop for mechanical zero and I35 policy walking."""

import json
import threading
import time
from pathlib import Path
import numpy as np

import safety_switches as switches
import servo_bus as sb
import rl_policy

JN = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
NAMES = [f'{s}_{j}' for s in ('left', 'right') for j in JN]
MAX_STEP = 60            # largest change of one 10 ms command, counts (5.3 deg)
SERVO_SPEED = 1200       # counts/s (1.84 rad/s): the fastest a servo itself moves towards its goal (goal speed, address 46). A learned walk
                         # asks for 1.2 rad/s at most; a servo that has fallen behind (a jump in the targets, a joint that was held) catches up no faster than this
TILT_TICKS = 5
N_BACK = 100                  # 10 ms periods of the glide back to the stand pose after a broken-off policy walk
N_DOWN = 30                   # 10 ms periods to bring both feet down (policy's default pose) when a walk is broken off mid-step, and to wait there
POL_CMD = np.array([[-.1, -.2, -.6], [.4, .2, .6]])      # limits of the policy command: forward m/s, to the left m/s, turn rad/s
POL_TMAX = 60.                # s: longest walk of one press
POL_MISS = 5                  # a servo silent for this many 20 ms periods in a row ends the walk; so does the IMU
POL_VOLT, POL_VOLT_N = 6.0, 10  # Running voltage cutoff in volts and consecutive samples for the legacy gait.
POL_SHAKE = 2.0               # rad/s: trunk roll/pitch rate (rms over 0.5 s) above which the walk ends; a sound walk stays below 1, the buzzing one had 3-4
POL_TILT_START = 15.           # deg: maximum mounted IMU tilt accepted before an HZW49 walk starts
POL_TORQUE_ON_TILT_LIMIT = 15.  # deg: maximum mounted IMU tilt before the Torque On zeroing ramp
                              # standing - a board that had moved, or zeros far off - and the policy, trained for 3 deg of mounting error, threw the robot forward)
POL_RATE = 2.0                # rad/s: a policy walks the real robot only if its joint targets are limited to this speed or less ('target_rate' in its file).
                              # Without the limit the legs ran at the servos' top speed (6 rad/s), the steps crossed and a hip part broke (2026-12-15)
POL_WN = 12.                  # rad/s: and only if its targets pass a second-order low-pass of this or less ('target_wn'): the policies of the slow stage without it
                              # reversed their targets in 29 % of the steps (1 deg rms above 3 Hz at every joint) - the robot would have buzzed
POL_JUMP = np.deg2rad(8.)     # mean change of a joint target per 20 ms (over 0.5 s) above which the walk ends; sound 4 deg, buzzing 13 deg
CAL_PATH = Path(__file__).with_name('calibration.example.json')


def servo_temperature_ok(servo_id, temperature):
    """ID 5 can report zero. Keep rejecting reported overtemperature."""
    return 0 < temperature < 70 or (servo_id == 5 and temperature == 0)


def load_cal(path=None):
    return json.loads(Path(path or CAL_PATH).read_text(encoding='utf-8-sig'))


class Hardware:
    start_tilt_limit = POL_TILT_START
    """Stream position commands and verify servo feedback at 100 Hz."""

    def __init__(self, log, log_dir=None, cal=load_cal):
        self.log = log
        self.log_dir = log_dir
        self.cal = cal
        self.bus = None
        self.thread = None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.jobs = []
        self.standing = False
        self.busy = False
        self.ids = []
        self.tel = None
        self.tick = 0
        self.pol_quit = False
        self.console_seen = 0.
        self.pol_info = None
        self.sync_ok = None
        self.imu = None
        self.att = None
        self.tilt_limit = np.deg2rad(35.)
        self.fell = False
        self.fault = None

    def alive(self):
        return bool(self.thread and self.thread.is_alive())

    def hold(self, q, n, tag):
        for _ in range(n):
            if self.stop.is_set():
                raise InterruptedError
            self.send(self.counts(q)); self.sample(tag)
            self.pace = max(self.pace + .01, time.perf_counter() - .02); time.sleep(max(self.pace - time.perf_counter(), 0))

    def glide(self, q0, q1, n, tag):
        for k in range(1, n + 1):
            s = k / n; self.hold(q0 + (3 * s * s - 2 * s ** 3) * (q1 - q0), 1, tag)

    def open(self, port):
        self.close(); self.bus = sb.Bus(port, exclusive=True); return self.bus

    def close(self):
        self.halt()
        if self.bus:
            try:
                self.bus.close()
            except Exception:
                pass
        self.bus = None; self.tel = None

    def check(self):
        """Load the saved calibration and make sure all 12 servos answer. Returns the bus voltage."""
        cal = self.cal()
        if not cal.get('calibrated'):
            raise RuntimeError('Save all 12 mechanical zeros in Connection and Calibration.')
        self.ids = [cal['joints'][n]['id'] for n in NAMES]
        self.sign = np.array([cal['joints'][n]['direction'] for n in NAMES], float); self.zero = np.array([cal['joints'][n]['zero_count'] for n in NAMES], float)
        lim = [cal['limits_deg'][n.split('_', 1)[1]] for n in NAMES]; self.lo = np.deg2rad([l[0] for l in lim]); self.hi = np.deg2rad([l[1] for l in lim])
        missing = [i for i in self.ids if not self.bus.ping(i)]
        if missing:
            raise RuntimeError(f'No reply from servo IDs {missing}. Check power, wiring, IDs, and 1 Mbps baud.')
        st = [self.bus.status(i) for i in self.ids]; volt = min(s[0] for s in st)
        self.tel = dict(volt=np.array([s[0] for s in st]), temp=np.array([s[1] for s in st], float), load=np.array([s[2] for s in st]), err=np.zeros(12),
                        peak_load=np.zeros(12), peak_err=np.zeros(12),
                        pos=np.full(12, np.nan), seen=np.zeros(12))
        return volt

    def counts(self, q, apply_joint_limits=True):
        q = np.asarray(q, float)
        if apply_joint_limits:
            q = np.clip(q, self.lo, self.hi)
        return np.clip(np.round(self.zero + self.sign * q * 4096 / (2 * np.pi)), 0, 4095)

    def hold_q(self):
        return np.zeros(12)

    def hold_counts(self):
        return self.counts(self.hold_q())

    def stand(self, ramp_s=3.0):
        """Torque on and move smoothly from the present pose to the standing pose, then wait for motions."""
        if self.alive():
            raise RuntimeError('Motion is already active.')
        self.fault = None
        self.check()
        now = np.array([self.bus.position(i) for i in self.ids], float)
        if np.abs(now - self.hold_counts()).max() > 1200:
            raise RuntimeError('A joint is more than 105° from zero. Verify calibration or reposition the supported robot.')
        self.stop.clear()
        self.clear()
        self.fell = False
        self.tilted = 0
        self.peak_tilt = 0.
        self.thread = threading.Thread(target=self.run, args=(now, ramp_s), daemon=True); self.thread.start()

    def can_policy(self, tilt_limit=None):
        """'' when a policy walk can start now, else the reason."""
        s = self.imu.sample() if self.imu is not None else None
        if self.imu is None:
            return 'RL Walk requires the BNO085 on the Orange Pi.'
        if s is None or s['age'] > .1:
            return 'No live IMU readings.'
        if not s['ok']:
            return 'Calibrate the two IMU poses with torque released.'
        if not self.standing or self.busy or self.jobs:
            return 'Wait for the robot to reach mechanical zero.'
        tilt = np.rad2deg(s['tilt'])
        limit = self.start_tilt_limit if tilt_limit is None else tilt_limit
        if tilt > limit:
            return f'Standing tilt {tilt:.1f}° exceeds {limit:g}°. Check the IMU and mechanical zeros.'
        return ''

    def policy(self, pol, cmd, seconds, scale=None, support=None, run_id=None):
        """Walk with the policy `pol` (rl_policy.Policy, or a policy file / its bytes): cmd = (forward m/s, left m/s, turn rad/s) for `seconds`."""
        if getattr(pol, 'hzw49', False):
            import hzw_stream
            speed = hzw_stream.motion_request(pol,cmd[0],support)
            hzw_stream.duration_steps(seconds)
            hzw_stream.preflight(self,support)
            with self.lock:
                if self.stop.is_set() or (switches.CHECK_NO_CONCURRENT_ACTIONS and (self.busy or self.jobs)):
                    raise RuntimeError('Another movement is pending or stopped.')
                self.pol_quit = False
                self.jobs.append(dict(policy=pol,speed=speed,support=support,seconds=seconds,run_id=run_id))
            return
        why = self.can_policy()
        if why:
            raise RuntimeError(why)
        self.pol_cmd = np.clip(np.asarray(cmd, float), POL_CMD[0], POL_CMD[1])
        self.pol_quit = False
        with self.lock:
            self.jobs.append(dict(policy=pol, seconds=float(np.clip(seconds, 1., POL_TMAX)), scale=scale))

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
                self.bus.errors -= 12; self.log('Servos did not answer SYNC READ. Reading them individually.')
        for i, d in enumerate(raw):
            if d is None:
                try:
                    d = self.bus.read(self.ids[i], sb.PRESENT, 2)
                except IOError:
                    self.miss[i] += 1; continue
            v = int.from_bytes(d, 'little'); v = -(v & 0x7FFF) if v & 0x8000 else v; q[i] = self.sign[i] * (v - self.zero[i]) * K; self.miss[i] = 0
        if self.miss.max() > POL_MISS:
            raise IOError(f'No feedback from {NAMES[int(self.miss.argmax())]}.')
        return q

    def run_policy(self, job, base):
        """A walk with a learned policy, inside the streaming thread (see rl_policy.Walk for its phases). Every 20 ms all
        joint angles and the IMU go into the policy and its joint targets go out; in between the same targets are sent
        again. A trunk beyond the tilt limit switches the torque off as in a table motion; a silent IMU or servo ends the
        walk and the robot glides back to the stand pose. Returns the pose the robot holds afterwards (None after a fall)."""
        if getattr(job['policy'], 'hzw49', False):
            import hzw_stream
            return hzw_stream.stream(self,job)
        pol = job['policy']; scale = pol.size(job.get('scale')); walk = rl_policy.Walk(pol, base, self.hold_q(), job['seconds']); stamp = time.strftime('%Y%m%d_%H%M%S')
        self.miss = np.zeros(12, int); blind = 0; late = 0; state = dict(q=np.asarray(base, float), s=None); text = 'completed'; low = 0; shake = []; jumps = []; n_rec = 0; prev = None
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
                        raise IOError('IMU feedback was lost.')
                if self.tilted >= TILT_TICKS:
                    self.fall(); text = 'fall detected, torque released'; return None
                target = walk.tick(sense, self.pol_cmd, self.pol_quit); self.send(self.counts(target)); self.sample('policy_' + walk.phase)
                # three guards against a walk that hurts the robot: supply collapsing, trunk buzzing, targets jumping
                v = float(self.tel['volt'][(self.tick - 1) % 12]); low = low + 1 if v < POL_VOLT else 0
                if low >= POL_VOLT_N:
                    raise IOError(f'Servo voltage dropped to {v:.1f} V.')
                if walk.phase == 'walk' and len(walk.rec) > n_rec:
                    n_rec = len(walk.rec); shake = (shake + [s['gx'] ** 2 + s['gy'] ** 2] if s is not None and s['ok'] else shake)[-25:]
                    jumps = (jumps + [float(np.abs(target - prev).mean())] if prev is not None else jumps)[-25:]; prev = np.array(target)
                    if len(shake) == 25 and np.sqrt(np.mean(shake) / 2) > POL_SHAKE:
                        raise IOError(f'Excessive trunk oscillation ({np.rad2deg(np.sqrt(np.mean(shake) / 2)):.0f}°/s).')
                    if len(jumps) == 25 and np.mean(jumps) > POL_JUMP:
                        raise IOError(f'Policy targets jump by {np.rad2deg(np.mean(jumps)):.0f}° per step on average.')
                info.update(phase=walk.phase, t=walk.time, late=late)
                if self.pace + .015 < time.perf_counter():
                    late += 1
                self.pace = max(self.pace + .01, time.perf_counter() - .02); time.sleep(max(self.pace - time.perf_counter(), 0))
        except InterruptedError:
            text = 'stopped'
        except IOError as e:
            text = f'stopped ({e})'; self.log(f'RL Walk stopped. Returning to mechanical zero. {e}')
            try:
                self.pace = time.perf_counter()
                if walk.phase == 'walk':                     # broken off in the middle of a step: first both feet down in the policy's crouch, then up
                    self.glide(walk.target, pol.q0, N_DOWN, 'policy_out'); self.glide(pol.q0, pol.q0, N_DOWN, 'policy_out'); self.glide(pol.q0, self.hold_q(), N_BACK, 'policy_out')
                else:
                    self.glide(walk.target, self.hold_q(), N_BACK, 'policy_out')
            except (InterruptedError, IOError):
                pass
        finally:
            self.flush(); rec = np.array(walk.rec)
            if self.csv and len(rec):
                try:
                    np.savez_compressed(self.csv.with_name(f'policy_{stamp}.npz'), t=rec[:, 0], obs=rec[:, 1:48], target=rec[:, 48:], iteration=pol.meta.get('iteration', -1), scale=scale, cmd=np.asarray(self.pol_cmd, float))
                except OSError:
                    pass
            text = f'RL Walk {text}. Scale {scale:.2f}, {walk.time:.1f} s, peak tilt {np.rad2deg(self.peak_tilt):.1f}°' + (f', {late} late cycles' if late else ''); self.pol_info = dict(active=False, phase='', t=walk.time, late=late, text=text); self.log('Robot: ' + text)
        return self.hold_q().copy()

    def fall(self):
        """Called from the streaming thread when the trunk stayed beyond the tilt limit: servos off, so they do not fight the floor."""
        self.fell = True; self.stop.set(); self.clear()
        self.bus.torque_off_all()
        self.bus.torque(self.ids, False)
        self.log(f'Robot: Fall detected at {np.rad2deg(self.att["tilt"]):.0f}°. Torque disabled.')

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
        t['pos'][i] = pos
        t['seen'][i] = time.monotonic()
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
            self.jobs.clear()

    def send(self, target, step=MAX_STEP):
        delta = np.subtract(target, self.last, dtype=float)
        if step is not None:
            np.maximum(delta, -step, out=delta)
            np.minimum(delta, step, out=delta)
        next_counts = self.last + delta
        self.bus.sync_goal(self.ids, next_counts)
        self.last = next_counts

    def at_stand_target(self):
        """Check current readings, rather than the last transmitted set point."""
        return bool(self.tel and np.all(time.monotonic() - self.tel['seen'] < .35)
                    and np.all(np.abs(self.tel['pos'] - self.hold_counts()) <= 16))

    def confirm_stand(self):
        deadline = time.monotonic() + 2.
        while not self.stop.is_set() and time.monotonic() < deadline:
            self.sample('stand', keep=False)
            if self.at_stand_target():
                return True
            self.stop.wait(.01)
        if self.stop.is_set():
            return False
        raise IOError('One or more joints did not reach the standing target.')

    def run(self, now, ramp_s):
        import runtime_i35 as rt
        rt.pin(4)
        bus = self.bus; slow = getattr(bus.s, 'timeout', None); self.t_start = time.perf_counter(); self.rows = []; self.csv = None
        if self.log_dir:
            Path(self.log_dir).mkdir(exist_ok=True); self.csv = Path(self.log_dir) / f'run_{time.strftime("%Y%m%d_%H%M%S")}.csv'
        try:
            if slow is not None:
                bus.s.timeout = 0.005                                # a lost reply may not hold the 10 ms command stream for long
            bus.prepare(self.ids, SERVO_SPEED)
            self.last = now.copy()
            bus.sync_goal(self.ids, now)
            if self.stop.is_set():
                return
            bus.torque(self.ids, True)
            if any(bus.read(i, sb.TORQUE, 1) != b'\x01' for i in self.ids):
                raise IOError('Torque enable was not confirmed on all joints.')
            hold = self.hold_counts()
            travel = hold - now
            n = max(int(ramp_s * 100), 1); t0 = time.perf_counter()
            for k in range(1, n + 1):
                if self.stop.is_set():
                    return
                s = k / n; s = 3 * s * s - 2 * s ** 3
                goal = np.round(now + s * travel)
                bus.sync_goal(self.ids, goal)
                self.last = goal
                self.sample('positioning', keep=False)
                time.sleep(max(t0 + k * .01 - time.perf_counter(), 0))
            if not self.confirm_stand():
                return
            self.standing = True
            self.log('Mechanical zero verified on all 12 joints.')
            idle = 0
            deadline = time.perf_counter()
            while not self.stop.is_set():
                with self.lock:
                    job = self.jobs.pop(0) if self.jobs else None
                    self.busy = job is not None
                if job is not None:
                    if self.run_policy(job, self.hold_q()) is None:
                        return
                    idle = 0
                    deadline = time.perf_counter()
                    continue

                self.att = self.imu.sample() if self.imu is not None else None
                if switches.CHECK_FALL_TILT:
                    tilted = self.att and self.att['ok'] and self.att['tilt'] > self.tilt_limit
                    self.tilted = self.tilted + 1 if tilted else 0
                    if self.tilted >= TILT_TICKS:
                        self.fall()
                        return
                target = hold
                if not np.array_equal(target, self.last):
                    self.send(target)
                idle += 1
                self.sample('stand', keep=idle % 10 == 0)
                stale = np.any(time.monotonic() - self.tel['seen'] > .5)
                low_voltage = self.tel['volt'].min() < POL_VOLT
                if switches.CHECK_IDLE_FEEDBACK_AND_VOLTAGE and (stale or low_voltage):
                    raise IOError('Servo feedback was lost or supply voltage dropped.')
                if idle % 100 == 0:
                    self.flush()
                deadline = max(deadline + .01, time.perf_counter() - .02)
                self.stop.wait(max(deadline - time.perf_counter(), 0))
        except Exception as exc:
            self.fault = str(exc)
            self.stop.set()
            self.clear()
            if switches.CHECK_AUTO_TORQUE_RELEASE:
                try:
                    bus.torque_off_all()
                except OSError as release_error:
                    self.fault += f' | {release_error}'
            self.log(f'Motion stopped: {self.fault}')
        finally:
            self.busy = False; self.standing = False
            try:
                self.flush()
                if slow is not None:
                    bus.s.timeout = slow
            except Exception:
                pass

    def halt(self):
        """Stop streaming; servos keep holding their last goal."""
        self.stop.set(); self.clear()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.0)
        self.standing = False; self.busy = False
