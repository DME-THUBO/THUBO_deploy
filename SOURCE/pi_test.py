"""Tests of the Orange Pi + BNO085 control path without hardware (run on the PC):   python pi_test.py

1. BNO085 driver against the virtual sensor: start-up, packet parsing (split and batched), sensor restart, two-pose mounting calibration.
2. Closed loop in real time: robot_core.Hardware streams a walk to virtual servos that ARE the MuJoCo robot, and the
   virtual BNO085 reports that robot's pelvis attitude through the same I2C packets. With the IMU feedback on, the
   trunk must tilt less than open loop (wrong axis or sign would make it worse), and a fall must switch the torque off.
3. Network path: thubo_pi server + the PC-side RemoteHardware client, and the keyboard actions of thubo_pi --keys.
6. Walking with a policy from reinforcement learning: observation against the training simulator, the 50 Hz loop on the
   MuJoCo robot, start / speed / stop / lost link / lost IMU over TCP.
"""
import json, shutil, sys, tempfile, threading, time
from pathlib import Path
import numpy as np
import mujoco as mj

FINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL)); sys.path.insert(0, str(FINAL / 'HARDWARE'))
import logikTHubo as L
import servo_bus as sb, robot_core as rc, bno085, bno085_rvc as rvc, pi_client, thubo_pi

VAR, MM = L.DEFAULT_BODY, L.BASE_WIDTH
RES = {}


def rot(axis, deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def quat_xyzw(R):
    q = np.empty(4); mj.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return (q[1], q[2], q[3], q[0])


R_PS = rot('z', 110) @ rot('x', 180)          # how the virtual sensor sits in the pelvis: chip facing down, turned 110 deg (sensor axes in pelvis coordinates)


def make_cal(tmp):
    cal = json.loads((FINAL / 'HARDWARE' / 'calibration.json').read_text(encoding='utf-8-sig')); cal['calibrated'] = True
    for i, n in enumerate(rc.NAMES):
        cal['joints'][n] = dict(id=i + 1, direction=-1 if i % 3 == 0 else 1, zero_count=2048 + 9 * i - 40)
    p = tmp / 'calibration.json'; p.write_text(json.dumps(cal, indent=1, ensure_ascii=False), encoding='utf8'); return p, cal


class SimRobot(sb.FakeSerial):
    """Virtual servo bus whose servos are the joints of the MuJoCo robot: every 10 ms period advances the physics by 10 ms
    towards the last goal, updates the present positions and makes the virtual BNO085 report the pelvis attitude."""
    def __init__(self, sim, cal, feed):
        super().__init__(); self.sim = sim; self.feed = feed; self.max_tilt = 0.; self.steps = 0; self.push = None; self.lock = threading.Lock()
        self.sign = np.array([cal['joints'][n]['direction'] for n in rc.NAMES], float); self.zero = np.array([cal['joints'][n]['zero_count'] for n in rc.NAMES], float)
        self.show(); self.report()

    def to_counts(self, q):
        return np.round(self.zero + self.sign * q * 4096 / (2 * np.pi))

    def show(self):
        c = self.to_counts(self.sim.d.qpos[7:])
        for i in range(12):
            self.mem[i + 1][sb.PRESENT:sb.PRESENT + 2] = int(np.clip(c[i], 0, 4095)).to_bytes(2, 'little')

    def report(self):
        d = self.sim.d; R = d.xmat[self.sim.pel].reshape(3, 3)
        self.feed(R @ R_PS, R_PS.T @ d.qvel[3:6])

    def write(self, data):
        d = bytes(data)                                      # the 15-byte telemetry read comes once per 10 ms period, standing or moving: that is the clock of the physics
        if len(d) > 6 and d[4] == sb.READ and d[5] == sb.PRESENT and d[6] == 15 and all(self.mem[i][sb.TORQUE] for i in range(1, 13)):
            goal = np.array([int.from_bytes(self.mem[i + 1][sb.GOAL:sb.GOAL + 2], 'little') for i in range(12)], float)
            sim = self.sim
            with self.lock:
                if self.push is not None:
                    sim.d.xfrc_applied[sim.pel, :3] = self.push
                sim.advance(self.sign * (goal - self.zero) * 2 * np.pi / 4096, speed=int.from_bytes(self.mem[1][sb.SPEED:sb.SPEED + 2], 'little'), dead=self.mem[1][sb.DEAD]); self.steps += 1; self.max_tilt = max(self.max_tilt, sim.tilt); self.show(); self.report()
        super().write(data)


def driver_tests():
    fake = bno085.FakeBNO(); stop = threading.Event(); pose = dict(R=np.eye(3), w=np.zeros(3))
    def feeder():
        while not stop.is_set():
            fake.feed(quat_xyzw(pose['R'] @ R_PS), R_PS.T @ pose['w']); time.sleep(.01)
    threading.Thread(target=feeder, daemon=True).start()
    imu = bno085.BNO085(fake, log=lambda m: None).start()
    RES['1 driver starts on the virtual sensor (id, both reports on)'] = imu.id['version'] == '3.2.7' and fake.features == {bno085.GAME_RV: 10000, bno085.GYRO: 10000}
    time.sleep(.3)
    RES['1 without mounting calibration the reading is marked unusable'] = imu.sample()['ok'] is False
    imu.mount_step(1, Path(tempfile.gettempdir()) / 'thubo_mount_test.json'); pose['R'] = rot('y', 30); time.sleep(.3)
    msg = imu.mount_step(2, Path(tempfile.gettempdir()) / 'thubo_mount_test.json'); err = float(np.abs(np.array(imu.mount) - R_PS).max())
    RES['1 two-pose mounting calibration recovers a sensor mounted upside down and turned 110 deg'] = (err < 2e-3, f'max error {err:.1e}', msg)
    worst = 0.
    for ax, roll, pitch in (('x', 12, 0), ('x', -20, 0), ('y', 0, 15), ('y', 0, -25)):
        pose['R'] = rot(ax, roll or pitch); pose['w'] = np.array([.3, -.2, .1]); time.sleep(.15); s = imu.sample()
        worst = max(worst, abs(np.rad2deg(s['roll']) - roll), abs(np.rad2deg(s['pitch']) - pitch), abs(s['gx'] - .3) * 50, abs(s['gy'] + .2) * 50)
    RES['1 roll, pitch and gyro in the pelvis frame (rolling right = +, leaning forward = +)'] = (worst < .2, f'worst error {worst:.3f} deg')
    a = imu.rates(.5); n0 = imu.resets; fake.write(bno085.header(1, bno085.CH_EXE, 0) + b'\x01'); time.sleep(.5); b = imu.rates(.5)
    RES['1 report rate ~100 Hz; a sensor restart is detected and the reports come back'] = (90 < a[0] < 110 and 90 < a[1] < 110 and imu.resets == n0 + 1 and b[0] > 80, f'{a} -> restart -> {b}')
    # the real sensor is deaf for a moment after its restart: the first command to switch the reports on is lost (robot stood blind, 2026-12-15)
    fake.deaf_s = .4; n1 = imu.resets; fake.write(bno085.header(1, bno085.CH_EXE, 0) + b'\x01'); time.sleep(.45); stale = imu.up() is None and not imu.sample()['ok']; time.sleep(1.3); c = imu.rates(.5)
    RES['1 restart of a sensor that ignores commands while it starts: no frozen value passes for a measurement, and the reports come back by themselves'] = (
        imu.resets == n1 + 1 and stale and c[0] > 80 and c[1] > 80 and imu.up() is not None and imu.sample()['ok'], f'during the gap: up() None {stale} -> {c}')
    fake.features.clear(); time.sleep(1.4); d = imu.rates(.5); fake.deaf_s = 0.      # reports stop without any restart notice
    RES['1 reports that stop without a restart are switched on again'] = (d[0] > 80 and d[1] > 80, f'{d}')
    pose['R'] = np.eye(3); time.sleep(.1); stop.set(); time.sleep(.15); s = imu.sample()
    RES['1 stale data (sensor silent > 0.1 s) is marked unusable'] = s['ok'] is False and s['age'] > .1
    imu.close()
    # the search for a missing sensor repeats every 3 s: every bus file it opens must be closed again (the Pi program died of 1024 open files, 2026-12-15)
    class Bus:
        opened = closed = 0
        def __init__(self, bus, addr):
            Bus.opened += 1; self.bus, self.addr = bus, addr
        def read(self, n):
            raise OSError(6, 'No such device or address')
        def close(self):
            Bus.closed += 1
    real = bno085.LinuxI2C; bno085.LinuxI2C = Bus
    try:
        for k in range(50):
            try:
                bno085.find(5)
            except IOError:
                pass
    finally:
        bno085.LinuxI2C = real
    RES['1 a search that finds no sensor leaves no bus file open'] = (Bus.opened == 100 and Bus.closed == 100, f'opened {Bus.opened}, closed {Bus.closed}')
    return dict(i2c=np.array(imu.mount).tolist(), rvc=rvc_tests())


def rvc_tests():
    """The PC-direct path: BNO085 in UART-RVC mode on its own serial port."""
    fake = rvc.FakeRVC(); stop = threading.Event(); pose = dict(R=np.eye(3), ramp=0., k=0); tmpf = Path(tempfile.gettempdir()) / 'thubo_mount_rvc_test.json'
    def feeder():
        while not stop.is_set():
            pose['k'] += 1; fake.feed(pose['R'] @ rot('y', np.rad2deg(pose['ramp'] * pose['k'])) @ R_PS); time.sleep(.01)
    silent = rvc.BNO085RVC(rvc.FakeRVC(), log=lambda m: None)
    try:
        silent.start(wait=.3); RES['0 RVC: a port without IMU data is refused'] = False
    except IOError:
        RES['0 RVC: a port without IMU data is refused'] = True
    threading.Thread(target=feeder, daemon=True).start(); imu = rvc.BNO085RVC(fake, log=lambda m: None).start()
    RES['0 RVC: stream found, ~100 frames/s; unusable before the mounting calibration'] = (80 < imu.rates(.5) < 120 and imu.sample()['ok'] is False, f'{imu.rates(.3):.0f} Hz')
    for k, R in enumerate((np.eye(3), rot('y', 30), rot('x', 25)), 1):
        pose['R'] = R; time.sleep(.3); msg = imu.mount_step(k, tmpf)
    err = float(np.abs(np.array(imu.mount) - R_PS).max())
    RES['0 RVC: three-pose mounting calibration recovers a sensor mounted upside down and turned 110 deg'] = (err < 3e-3, f'max error {err:.1e}', msg)
    worst = 0.
    for ax, roll, pitch in (('x', 12, 0), ('x', -20, 0), ('y', 0, 15), ('y', 0, -25)):
        pose['R'] = rot(ax, roll or pitch); time.sleep(.2); s = imu.sample(); worst = max(worst, abs(np.rad2deg(s['roll']) - roll), abs(np.rad2deg(s['pitch']) - pitch), abs(s['gx']) * 50, abs(s['gy']) * 50)
    RES['0 RVC: roll and pitch in the pelvis frame (leaning right = +, leaning forward = +), rates zero at rest'] = (worst < .2 and s['ok'], f'worst error {worst:.3f} deg')
    pose['R'] = np.eye(3); pose['k'] = 0; pose['ramp'] = .005; time.sleep(.25); s = imu.sample(); pose['ramp'] = 0.
    RES['0 RVC: pitch rate from the angle stream (0.5 rad/s forward)'] = (abs(s['gy'] - .5) < .05 and abs(s['gx']) < .05, f'gy {s["gy"]:.3f} gx {s["gx"]:.3f}')
    n0, e0 = imu.n, imu.errors; fake.garbage = b'\xaa\x01\xaa\xaa\x05\x99'; time.sleep(.3)
    RES['0 RVC: line noise is skipped and the stream goes on'] = (imu.errors > e0 and imu.n - n0 > 15, f'errors {imu.errors - e0}, frames {imu.n - n0}')
    stop.set(); time.sleep(.2); s = imu.sample(); RES['0 RVC: stale data (sensor silent > 0.1 s) is marked unusable'] = s['ok'] is False
    imu.close(); return np.array(imu.mount).tolist()


def closed_loop(mount, tmp, cal_path, cal):
    motions = L.load_motions(MM, VAR); out = {}

    def run(name, kind, extra_mass=0., cap=2.45, push=None, fb=True):
        sim = L.LiveSim(motions, cap=cap, model=L.VARIANTS[VAR]['model'])
        if extra_mass:
            m = sim.m; pel = sim.pel; m0 = m.body_mass[pel]; m.body_ipos[pel] = (m.body_ipos[pel] * m0 + extra_mass * (m.body_ipos[pel] + [0, 0, .1])) / (m0 + extra_mass)
            m.body_mass[pel] = m0 + extra_mass; mj.mj_setConst(m, sim.d); sim.reset()
        fake = rvc.FakeRVC() if kind == 'rvc' else bno085.FakeBNO(); msgs = []; hw = rc.Hardware(msgs.append, None, cal=lambda: rc.load_cal(cal_path)); hw.connect(sb.SIM_PORT)
        robot = SimRobot(sim, cal, (lambda R, g: fake.feed(R)) if kind == 'rvc' else (lambda R, g: fake.feed(quat_xyzw(R), g))); hw.bus.s = robot; hw.load_scale = np.ones(12)
        def resting():                                       # a real sensor keeps reporting while the robot is limp; here until the physics starts
            while True:
                with robot.lock:
                    if robot.steps:
                        return
                    robot.report()
                time.sleep(.01)
        threading.Thread(target=resting, daemon=True).start()
        imu = None if not kind else rvc.BNO085RVC(fake, mount=mount['rvc'], log=msgs.append).start() if kind == 'rvc' else bno085.BNO085(fake, mount=mount['i2c'], log=msgs.append).start()
        hw.imu = imu; hw.fb_on = fb
        hw.stand(sim.stand_q[7:], sim.stand_cmd, ramp_s=.2); t0 = time.time()
        while not hw.standing and time.time() - t0 < 3:
            time.sleep(.02)
        time.sleep(.5); robot.max_tilt = 0.; x0 = float(sim.d.qpos[0])
        if push is not None:
            robot.push = np.array(push, float); t0 = time.time()
            while hw.alive() and time.time() - t0 < 4:
                time.sleep(.01)
            res = dict(seconds_to_torque_off=round(time.time() - t0, 2), fell=hw.fell, torque_bytes=[robot.mem[i][sb.TORQUE] for i in range(1, 13)], state=hw.state(), msgs=msgs[-1:])
        else:
            hw.push(motions[name], name); time.sleep(.2)
            while hw.busy or hw.jobs:
                time.sleep(.05)
            time.sleep(.5); res = dict(max_tilt_deg=round(robot.max_tilt, 2), advance_m=round(float(sim.d.qpos[0]) - x0, 3), fallen=sim.fallen, hw_fell=hw.fell, peak_seen_by_imu_deg=round(float(np.rad2deg(hw.peak_tilt)), 2))
        hw.emergency(); hw.close()
        if imu:
            res['imu_errors'] = imu.errors; imu.close()
        return res
    for name in ('walk_forward', 'step_in_place'):
        o = run(name, None, extra_mass=.3)
        for kind, label in (('rvc', 'PC-direct IMU (UART-RVC)'), ('i2c', 'Orange Pi IMU (I2C)')):
            c = run(name, kind, extra_mass=.3)
            RES[f'2 {name}, 0.3 kg extra on the pelvis: feedback from the {label} reduces the tilt'] = (
                not c['fallen'] and not c['hw_fell'] and c['max_tilt_deg'] < .6 * o['max_tilt_deg'], f'open loop {o["max_tilt_deg"]} deg -> with IMU {c["max_tilt_deg"]} deg (IMU itself saw {c["peak_seen_by_imu_deg"]} deg)')
    o = run('step_in_place', None, cap=1.6); c = run('step_in_place', 'rvc', cap=1.6)
    RES['2 step_in_place with weak hip servos (cap 1.6 N m), PC-direct IMU'] = (c['max_tilt_deg'] < o['max_tilt_deg'], f'open loop {o["max_tilt_deg"]} deg -> with IMU {c["max_tilt_deg"]} deg')
    n = run('walk_forward', 'rvc', fb=False)
    RES['2 nominal walk with the feedback switched off but the IMU watching: no false fall alarm'] = (not n['hw_fell'] and not n['fallen'], f'max tilt {n["max_tilt_deg"]} deg, advance {n["advance_m"]} m')
    for kind in ('rvc', 'i2c'):
        f = run(None, kind, push=(14., 0., 0.))
        RES[f'2 pushed over while standing ({kind}): fall detected, torque off on all servos'] = (f['fell'] and not any(f['torque_bytes']) and f['seconds_to_torque_off'] < 3, f)


def auto_mount(tmp, cal_path, cal):
    """The robot finds the IMU mounting itself: stand, lean the trunk forward a little, come back (robot_core.Hardware.nod)."""
    motions = L.load_motions(MM, VAR)

    def run(start_mount, walk=None, extra_mass=0., physics=True):
        sim = L.LiveSim(motions, model=L.VARIANTS[VAR]['model'])
        if extra_mass:
            m = sim.m; pel = sim.pel; m0 = m.body_mass[pel]; m.body_ipos[pel] = (m.body_ipos[pel] * m0 + extra_mass * (m.body_ipos[pel] + [0, 0, .1])) / (m0 + extra_mass)
            m.body_mass[pel] = m0 + extra_mass; mj.mj_setConst(m, sim.d); sim.reset()
        fake = bno085.FakeBNO(); msgs = []; hw = rc.Hardware(msgs.append, None, cal=lambda: rc.load_cal(cal_path)); hw.connect(sb.SIM_PORT); hw.load_scale = np.ones(12); stop = threading.Event()
        if physics:
            robot = SimRobot(sim, cal, lambda R, g: fake.feed(quat_xyzw(R), g)); hw.bus.s = robot
            def resting():
                while not stop.is_set():
                    with robot.lock:
                        if robot.steps:
                            return
                        robot.report()
                    time.sleep(.01)
            threading.Thread(target=resting, daemon=True).start()
        else:                                                # servos move but the trunk does not: a robot hanging from its frame
            robot = None
            def still():
                while not stop.is_set():
                    fake.feed(quat_xyzw(R_PS), np.zeros(3)); time.sleep(.01)
            threading.Thread(target=still, daemon=True).start()
        imu = bno085.BNO085(fake, mount=start_mount, log=msgs.append).start(); imu.mount_path = tmp / 'auto_mount.json'; hw.imu = imu
        hw.stand(sim.stand_q[7:], sim.stand_cmd, ramp_s=.2); t0 = time.time()
        while not hw.standing and time.time() - t0 < 3:
            time.sleep(.02)
        time.sleep(1.3); early = imu.mount is not None and start_mount is None      # nothing happens by itself while the user may still hold the robot
        if walk:
            robot.max_tilt = 0.; hw.push(motions[walk], walk)
        else:
            hw.nod_now = True                                # the panel's button
        t0 = time.time()
        while time.time() - t0 < 9 and not any('맞췄습니다' in m or '실패' in m for m in msgs):
            time.sleep(.05)
        if walk and robot:
            robot.max_tilt = 0.                              # the lean itself is not counted: from here on it is the walk
        time.sleep(.3); res = dict(early=early, mount=None if imu.mount is None else np.array(imu.mount), msgs=[m for m in msgs if 'IMU' in m], standing=hw.standing, fallen=sim.fallen if physics else False,
                                   saved=(tmp / 'auto_mount.json').exists(), ok=bool(imu.sample()['ok']), tilt_after=float(np.rad2deg(imu.sample()['tilt'])))
        if walk:
            while hw.busy or hw.jobs:
                time.sleep(.05)
            time.sleep(.3); res.update(max_tilt_deg=round(robot.max_tilt, 2), fallen=sim.fallen, hw_fell=hw.fell)
        stop.set(); hw.emergency(); hw.close(); imu.close(); (tmp / 'auto_mount.json').unlink(missing_ok=True); return res

    a = run(None); err = float(np.abs(a['mount'] - R_PS).max()) if a['mount'] is not None else 9.
    yaw = float(np.rad2deg(np.arccos(np.clip(a['mount'][0] @ R_PS[0], -1, 1)))) if a['mount'] is not None else 180.
    RES['4 no mounting, asked from the panel while standing: the robot leans forward, finds the sensor direction itself (upside down, turned 110 deg) and saves it'] = (
        err < .08 and yaw < 4 and a['ok'] and a['saved'] and a['standing'] and not a['fallen'] and not a['early'], f'max error {err:.3f}, forward axis off by {yaw:.1f} deg, tilt after {a["tilt_after"]:.2f} deg', a['msgs'][-1])
    b = run(None, physics=False)
    RES['4 hanging robot (trunk does not lean): the result is refused, IMU stays unused, robot keeps standing'] = (b['mount'] is None and not b['ok'] and b['standing'] and '실패' in b['msgs'][-1], b['msgs'][-1])
    c = run([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])        # a saved mounting from before the sensor was turned over
    err = float(np.abs(c['mount'] - R_PS).max())
    RES['4 saved mounting that no longer fits the sensor: noticed while standing still, found again'] = (err < .08 and any('다시 맞춥니다' in m for m in c['msgs']), f'max error {err:.3f}', c['msgs'][:1])
    o = closed = None
    d = run(None, walk='step_in_place', extra_mass=.3)
    RES['4 no mounting, first motion: the direction is found just before it and the feedback works during it (0.3 kg extra on the pelvis, open loop tilts ~2 deg)'] = (
        d['mount'] is not None and not d['fallen'] and not d['hw_fell'] and d['max_tilt_deg'] < 1.0, f'max tilt {d["max_tilt_deg"]} deg')


def precise(tmp, cal_path, cal):
    """Walking with the IMU on a robot whose zeros are wrong: heading hold, and the zero trim from the standing lean."""
    global R_PS
    motions = L.load_motions(MM, VAR); K = 4096 / (2 * np.pi); HP, KN = rc.HP, rc.KN

    def start(err, mount, friction=None, head=True):
        sim = L.LiveSim(motions, model=L.VARIANTS[VAR]['model'])
        if friction:
            sim.m.geom_friction[:, 0] *= friction
        wrong = json.loads(json.dumps(cal)); path = tmp / 'wrong_calibration.json'      # what the control side believes; the virtual robot keeps the true zeros
        for i, n in enumerate(rc.NAMES):
            wrong['joints'][n]['zero_count'] = int(round(cal['joints'][n]['zero_count'] + cal['joints'][n]['direction'] * err[i] * K))
        path.write_text(json.dumps(wrong), encoding='utf8'); fake = bno085.FakeBNO(); msgs = []
        hw = rc.Hardware(msgs.append, None, cal=lambda: rc.load_cal(path)); hw.connect(sb.SIM_PORT); hw.load_scale = np.ones(12); hw.fb['head'] = 1. if head else 0.
        robot = SimRobot(sim, cal, lambda R, g: fake.feed(quat_xyzw(R), g)); hw.bus.s = robot
        def resting():
            while True:
                with robot.lock:
                    if robot.steps:
                        return
                    robot.report()
                time.sleep(.01)
        threading.Thread(target=resting, daemon=True).start()
        imu = bno085.BNO085(fake, mount=mount, log=msgs.append).start(); imu.mount_path = tmp / 'precise_mount.json'; hw.imu = imu
        hw.stand(sim.stand_q[7:], sim.stand_cmd, ramp_s=.3); t0 = time.time()
        while not hw.standing and time.time() - t0 < 3:
            time.sleep(.02)
        time.sleep(1.6); return sim, hw, robot, imu, msgs, wrong, path

    def att(sim):                                            # true pelvis lean forward, lean right, heading (deg)
        R = sim.d.xmat[sim.pel].reshape(3, 3); return np.rad2deg([np.arcsin(-R[2, 0]), np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])])

    def measure(hw):
        hw.imu_trim(); t0 = time.time()
        while hw.trim_res is None and time.time() - t0 < 12:
            time.sleep(.05)
        return hw.trim_res or dict(ok=False, text='no answer')

    # zero trim: both hip pitch zeros 2 deg off (trunk leans forward) and the left knee 2 deg off (legs of unequal length: sideways lean)
    err = np.zeros(12); err[[HP, 6 + HP]] = np.deg2rad(-2.); err[KN] = np.deg2rad(2.)
    sim, hw, robot, imu, msgs, wrong, path = start(err, None); before = att(sim); r = measure(hw)
    RES['5 IMU zero trim: the standing lean of the pelvis is measured (no mounting known before: the nod comes first)'] = (
        bool(r.get('ok')) and abs(r['pitch'] - before[0]) < .25 and abs(r['roll'] - before[1]) < .25 and abs(before[0]) > 1.,
        f'true lean forward {before[0]:+.2f} right {before[1]:+.2f} deg, IMU says {r.get("pitch", 0):+.2f} {r.get("roll", 0):+.2f}', r.get('text', ''))
    if r.get('ok'):
        fix = L.lean_fix(sim.m, sim.stand_q, r['pitch'], r['roll'])
        for i, n in enumerate(rc.NAMES):
            wrong['joints'][n]['zero_count'] += int(round(wrong['joints'][n]['direction'] * fix[i] * K))
        path.write_text(json.dumps(wrong), encoding='utf8'); hw.rezero(); time.sleep(.04); moving = hw.zero_goal is not None; time.sleep(2.4); after = att(sim); a = imu.sample()
        RES['5 IMU zero trim: the corrected zeros are taken over while standing (glide), and the pelvis stands upright'] = (
            moving and hw.zero_goal is None and abs(after[0]) < .3 and abs(after[1]) < .3 and abs(np.rad2deg(a['pitch'])) < .3 and hw.standing and not sim.fallen,
            f'true lean after: forward {after[0]:+.2f} right {after[1]:+.2f} deg, IMU {np.rad2deg(a["pitch"]):+.2f} {np.rad2deg(a["roll"]):+.2f}')
        r2 = measure(hw); RES['5 IMU zero trim: measured again it finds nothing left to correct'] = (bool(r2.get('ok')) and max(abs(r2['pitch']), abs(r2['roll'])) < .3, r2)
    hw.emergency(); hw.close(); imu.close()
    keep = R_PS; R_PS = keep @ rot('x', 30)                  # sensor board glued on 30 deg askew: beyond what a zero error can be (TRIM_MAX 25 deg)
    try:
        sim, hw, robot, imu, msgs, wrong, path = start(np.zeros(12), None); r = measure(hw)
        RES['5 IMU zero trim: a sensor board far from flat on the pelvis (30 deg) is refused; a smaller lean is corrected in steps and saved only after the user looked'] = (r.get('ok') is False and '평평' in r.get('text', ''), r.get('text'))
        hw.emergency(); hw.close(); imu.close()
    finally:
        R_PS = keep
    # heading hold: zeros off by up to 1.5 deg on every joint, slippery floor; walk forward, then turn left by the planned 88 deg
    err = np.random.default_rng(3).uniform(-1.5, 1.5, 12) * np.pi / 180; out = {}
    qw, qx, qy, qz = motions['turn_left']['qref'][-1, 3:7]; plan = float(np.rad2deg(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
    for head in (False, True):
        sim, hw, robot, imu, msgs, wrong, path = start(err, R_PS.tolist(), friction=.6, head=head); y0 = att(sim)[2]; robot.max_tilt = 0.
        hw.push(motions['walk_forward'], 'walk_forward'); hw.push(motions['turn_left'], 'turn_left'); time.sleep(.3)
        while hw.busy or hw.jobs:
            time.sleep(.05)
        time.sleep(.4); out[head] = dict(err=round(float((att(sim)[2] - y0 - plan + 180) % 360 - 180), 2), fallen=sim.fallen or hw.fell, tilt=round(robot.max_tilt, 2), shown='방향 오차' in hw.imu_text())
        hw.emergency(); hw.close(); imu.close()
    RES['5 heading hold: walk forward + turn left on a robot with wrong zeros and a slippery floor ends on the planned direction'] = (
        abs(out[True]['err']) < 1. and abs(out[True]['err']) < .5 * abs(out[False]['err']) and not out[True]['fallen'] and out[True]['shown'] and not out[False]['shown'],
        f'direction error without {out[False]["err"]:+.2f} deg -> with heading hold {out[True]["err"]:+.2f} deg (max tilt {out[False]["tilt"]} -> {out[True]["tilt"]} deg)')


def network(mount, tmp, cal_path, cal):
    motions = L.load_motions(MM, VAR); fake = bno085.FakeBNO(); stop = threading.Event()
    threading.Thread(target=thubo_pi.level_feeder, args=(fake, stop), daemon=True).start()
    imu = bno085.BNO085(fake, mount=bno085.IDENTITY, log=lambda m: None).start()
    robot = thubo_pi.Robot(sb.SIM_PORT, imu, log_dir=tmp / 'LOGS', cal_path=tmp / 'pi_calibration.json'); ready = threading.Event(); port = 18765
    threading.Thread(target=thubo_pi.serve, args=(robot, port, 'thubo', ready, stop), daemon=True).start(); ready.wait(3)
    said = []; bad = pi_client.RemoteHardware(said.append, lambda: cal); bad.token = 'wrong'
    try:
        bad.connect(f'127.0.0.1:{port}'); RES['3 wrong access token is refused'] = False
    except RuntimeError as e:
        RES['3 wrong access token is refused'] = '암호' in str(e)
    time.sleep(.3); rh = pi_client.RemoteHardware(said.append, lambda: cal); rh.token = 'thubo'; rh.load_scale = np.r_[np.full(6, 1.), np.full(6, 1.)]
    found, volt = rh.connect(f'127.0.0.1:{port}')
    RES['3 connect over TCP: servos found, calibration delivered to the Pi side'] = (len(found) == 12 and json.loads((tmp / 'pi_calibration.json').read_text(encoding='utf8')) == cal, rh.state(), rh.info)
    m = motions['turn_left']; goals = []; srv_fake = robot.hw.bus.s; orig = srv_fake._store
    rh.stand(m['qref'][0, 7:], m['qcmd'][0], ramp_s=.3); alive_at_once = rh.alive(); time.sleep(1.9)      # ramp + the quiet second before the IMU is trusted
    RES['3 stand over TCP'] = (alive_at_once and rh.standing and rh.torque_on, rh.state())
    srv_fake._store = lambda sid, addr, data: (goals.append((sid, int.from_bytes(data[:2], 'little'))) if addr == sb.GOAL else None, orig(sid, addr, data))[1]
    robot.hw.fb['head'] = 0.                                # the virtual sensor does not turn with the motion: heading hold off for the exact comparison
    rh.push(m, 'turn_left'); rh.push(m, 'turn_left'); time.sleep(.4); busy = rh.busy; queued = len(rh.jobs); rh.clear(); time.sleep(.3)
    while rh.busy:
        time.sleep(.05)
    srv_fake._store = orig; hw = robot.hw; sent = np.array([c for _, c in goals[:12 * len(m['t'])]]).reshape(-1, 12); want = hw.counts(m['qcmd'])
    RES['3 motion sent once over TCP (second push by key), streamed on the Pi side exactly as the table (level IMU = zero correction)'] = (
        busy and queued == 1 and sent.shape == want.shape and bool(np.array_equal(sent, want)), f'{len(sent)} commands, sent keys {len(rh.sent)}')
    h = rh.health(); RES['3 status shows the IMU'] = ('IMU 앞뒤' in h, h.splitlines()[-1])
    rh.set_fb(False); time.sleep(.3); RES['3 IMU feedback switch reaches the Pi'] = robot.hw.fb_on is False and '보정 OFF' in rh.health()
    rh.close(); time.sleep(.5); RES['3 PC disconnects: robot keeps standing'] = robot.hw.standing and robot.hw.torque_on
    rh.connect(f'127.0.0.1:{port}'); RES['3 reconnect finds the robot still standing'] = (rh.standing, rh.state())
    t0 = time.perf_counter(); rh.emergency(); dt = time.perf_counter() - t0
    RES['3 emergency over TCP: torque off'] = (all(srv_fake.mem[i][sb.TORQUE] == 0 for i in range(1, 13)) and not rh.alive(), f'{1000 * dt:.0f} ms')
    try:
        rh.imu_mount(1); msg = rh.imu_mount(2); RES['3 mounting calibration refuses two identical poses'] = False
    except RuntimeError as e:
        RES['3 mounting calibration refuses two identical poses'] = ('차이' in str(e), str(e))
    # zero setting through the Pi: the servo bus calls of the zero-setting window
    bus = rh.service_bus(); ids = bus.scan(); pos = bus.positions(list(range(1, 13)) + [77]); one = bus.position(3)
    RES['3 servo bus through the Pi: search finds 12, all positions in one request (missing id = None)'] = (ids == list(range(1, 13)) and pos[12] is None and all(isinstance(v, int) for v in pos[:12]) and one == pos[2], pos)
    bus.gentle(3); bus.goal(3, one + 30); bus.write(3, sb.TORQUE, [1]); time.sleep(.5); on = rh.torque_on and srv_fake.mem[3][sb.TORQUE] == 1 and int.from_bytes(srv_fake.mem[3][sb.GOAL:sb.GOAL + 2], 'little') == one + 30
    bus.torque_off_all(); time.sleep(.5); RES['3 servo bus through the Pi: jog one servo (torque on, goal), then all torque off'] = on and not rh.torque_on and srv_fake.mem[3][sb.TORQUE] == 0
    srv_fake.mem[7][sb.PRESENT:sb.PRESENT + 2] = (4010).to_bytes(2, 'little'); srv_fake.mem[7][sb.TORQUE] = 1; was, now = bus.center(7); time.sleep(.2)   # a horn that went on at the seam
    RES['3 servo bus through the Pi: middle position calibration makes servo 7 count 4010 as 2048, torque off, goal there'] = ((was, now) == (4010, 2048) and bus.position(7) == 2048 and srv_fake.mem[7][sb.TORQUE] == 0
        and int.from_bytes(srv_fake.mem[7][sb.GOAL:sb.GOAL + 2], 'little') == 2048 and srv_fake.mem[7][sb.LOCK] == 1 and not rh.torque_on, (was, now))
    new = json.loads(json.dumps(cal)); new['joints']['left_knee_pitch']['zero_count'] += 7; rh.cal = lambda: new; rh.send_cal()
    RES['3 zero setting saved on the PC reaches the Pi at once'] = json.loads((tmp / 'pi_calibration.json').read_text(encoding='utf8')) == new
    rh.cal = lambda: cal; rh.send_cal(); rh.stand(m['qref'][0, 7:], m['qcmd'][0], ramp_s=.2); time.sleep(.6)
    try:
        bus.position(3); RES['3 servo bus through the Pi is refused while the robot stands'] = False
    except RuntimeError as e:
        RES['3 servo bus through the Pi is refused while the robot stands'] = ('비상정지' in str(e), str(e))
    rh.set_fb(True, dict(head=0.)); time.sleep(.2); head_off = robot.hw.fb['head'] == 0.; rh.set_fb(True, dict(head=1.)); robot.hw.want_mount = False
    rh.push(m, 'turn_left'); time.sleep(4.5); lost = robot.hw.head_lost and any('방향 유지를 풉니다' in t for t in said); rh.clear()
    while rh.busy:
        time.sleep(.05)
    time.sleep(.6); RES['3 heading hold lets go when the trunk does not turn with the motion (robot hanging in the air)'] = (lost and float(np.abs(robot.hw.yoff).max()) < np.deg2rad(1.), np.rad2deg(robot.hw.yoff).round(2).tolist())
    old = json.loads((tmp / 'pi_calibration.json').read_text(encoding='utf8')); rh.imu_trim(); t0 = time.time()
    while not rh.trim_res and time.time() - t0 < 6:
        time.sleep(.1)
    r = rh.trim_res or {}; new = json.loads(json.dumps(cal)); new['joints']['left_hip_pitch']['zero_count'] += 9; rh.cal = lambda: new; rh.rezero(); time.sleep(.4)
    RES['3 heading switch, IMU zero trim request and its answer, new zeros while standing: all over TCP'] = (
        head_off and robot.hw.fb['head'] == 1. and r.get('ok') and abs(r['pitch']) < .1 and robot.hw.zero[2] == new['joints']['left_hip_pitch']['zero_count'] and rh.standing, r)
    z0 = robot.hw.zero.copy(); sh = np.zeros(12); sh[[2, 8]] = [12, -7]; rh.set_shift(sh); time.sleep(.4); moved = bool(np.array_equal(robot.hw.zero - z0, sh)); on_pi = json.loads((tmp / 'pi_calibration.json').read_text(encoding='utf8'))
    for n, c in zip(rc.NAMES, sh):
        new['joints'][n]['zero_count'] += int(c)
    rh.set_shift(np.zeros(12), saved=True); time.sleep(.3)
    RES['3 trunk jog of the zero window over TCP: zeros shifted without touching the file, then saved as the new zeros without moving'] = (
        moved and on_pi != new and json.loads((tmp / 'pi_calibration.json').read_text(encoding='utf8')) == new and bool(np.array_equal(robot.hw.zero - z0, sh)) and not robot.hw.shift.any(), (robot.hw.zero - z0).tolist())
    rh.emergency(); time.sleep(.3)
    try:
        rh.imu_trim(); RES['3 IMU zero trim is refused when the robot does not stand'] = False
    except RuntimeError as e:
        RES['3 IMU zero trim is refused when the robot does not stand'] = ('기립' in str(e), str(e))
    rh.cal = lambda: cal; rh.send_cal(); rh.close(); time.sleep(.3)
    # keyboard mode
    acts = []; robot.hw.close(); ok = thubo_pi.key_action(robot, 's', motions, lambda p: 'y'); time.sleep(4.6); acts.append(robot.hw.standing)
    thubo_pi.key_action(robot, '\x1b[A', motions); thubo_pi.key_action(robot, ' ', motions); time.sleep(.3); acts.append(robot.hw.busy and len(robot.hw.jobs) == 1)
    thubo_pi.key_action(robot, 'c', motions); acts.append(len(robot.hw.jobs) == 0); thubo_pi.key_action(robot, 'e', motions); acts.append(not robot.hw.torque_on and not robot.hw.alive())
    acts.append(thubo_pi.key_action(robot, 'q', motions) is False)
    RES['3 keyboard mode: s stand, arrow/space motions, c clear, e emergency, q quit'] = (all(acts), acts)
    local = thubo_pi.load_local(VAR, MM); RES['3 thubo_pi loads its own motion tables'] = sorted(local) == sorted(motions) and np.array_equal(local['turn_left']['qcmd'], m['qcmd'])
    stop.set(); robot.hw.close(); imu.close()


def policy(tmp, cal_path, cal):
    """Walking with a policy from reinforcement learning (HARDWARE/rl_policy.py): the observation is the training simulator's,
    and the whole robot path - 50 Hz loop of robot_core, SYNC READ of the servo bus, IMU packets, thubo_pi over TCP - walks the MuJoCo robot."""
    import rl_policy
    fx = np.load(FINAL / 'CHECKS' / 'I35' / 'policy_fixture.npz'); path = FINAL / 'POLICY' / str(fx['policy']); pol = rl_policy.Policy.load(path); worst = worst_a = 0.
    for k in range(len(fx['obs'])):                          # what the training simulator fed the network, rebuilt from the raw joint and IMU values
        qw, x, y, z = fx['quat'][k]; yaw = np.arctan2(2 * (qw * z + x * y), 1 - 2 * (y * y + z * z)); roll = np.arctan2(2 * (y * z + qw * x), 1 - 2 * (x * x + y * y)); pitch = np.arcsin(-2 * (x * z - qw * y))
        o = pol.observe(fx['q'][k], fx['dq'][k], fx['gyro'][k], rl_policy.gravity(roll, pitch), fx['cmd'][k], yaw); worst = max(worst, float(np.abs(o - fx['obs'][k]).max()))
        worst_a = max(worst_a, float(np.abs(pol.act(o) - fx['act'][k]).max())); pol.last = fx['act'][k].copy(); pol.k += 1
    RES[f'6 policy: the 47 inputs built by the robot-side code equal the training simulator\'s over {len(fx["obs"])} steps, and the numpy network equals torch'] = (
        worst < 1e-4 and worst_a < 1e-3, f'largest difference: input {worst:.1e}, output {worst_a:.1e} (policy {path.name}, trained with the {pol.meta.get("servo")} servo)')
    motions = L.load_motions(125, 'I35'); V = L.VARIANTS['I35']; mount = R_PS.tolist()

    def start(servo, sync=True):
        sim = L.LiveSim(motions, model=V['model'], kp=V['kp'], kd=V['kd'])
        if servo == 'trained':                               # the actuator of the training simulator this policy comes from
            sim.p = L.w.Plant(kp=pol.meta['train_kp'], kd=pol.meta['train_kd'], cap=pol.meta['train_effort'], stall=pol.meta['train_effort'], w0=1e9, delay=0., lag=1e-4)
            sim.m.dof_armature[6:] = pol.meta['train_armature']; sim.m.dof_frictionloss[6:] = pol.meta['train_frictionloss']
        fake = bno085.FakeBNO(); msgs = []; hw = rc.Hardware(msgs.append, tmp / 'POLICY_LOGS', cal=lambda: rc.load_cal(cal_path)); hw.log_sim = True; hw.connect(sb.SIM_PORT); hw.load_scale = np.ones(12)
        hw.servo_speed = 0                                   # this policy is from before the servos had a speed limit: it moves the joints at up to 6 rad/s
        robot = SimRobot(sim, cal, lambda R, g: fake.feed(quat_xyzw(R), g)); robot.sync = sync; hw.bus.s = robot
        def resting():
            while True:
                with robot.lock:
                    if robot.steps:
                        return
                    robot.report()
                time.sleep(.01)
        threading.Thread(target=resting, daemon=True).start()
        imu = bno085.BNO085(fake, mount=mount, log=msgs.append).start(); imu.mount_path = tmp / 'policy_mount.json'; hw.imu = imu
        hw.stand(sim.stand_q[7:], sim.stand_cmd, ramp_s=.3); t0 = time.time()
        while not hw.standing and time.time() - t0 < 3:
            time.sleep(.02)
        time.sleep(1.6); return sim, hw, robot, imu, msgs

    def walk(servo, vx, seconds, sync=True):
        sim, hw, robot, imu, msgs = start(servo, sync); x0 = sim.d.qpos[:2].copy(); robot.max_tilt = 0.; hw.policy(path, (vx, 0., 0.), seconds); time.sleep(.3); busy = hw.busy; phases = set(); t0 = time.time()
        while (hw.busy or hw.jobs) and hw.alive() and time.time() - t0 < seconds + 12:
            phases.add((hw.pol_info or {}).get('phase')); time.sleep(.05)
        time.sleep(.6); back = hw.standing and not hw.busy and float(np.abs(hw.last - hw.hold_counts()).max()) < 30      # the IMU feedback of the stand is on again: a few counts
        res = dict(advance_m=round(float(sim.d.qpos[0] - x0[0]), 2), side_m=round(float(sim.d.qpos[1] - x0[1]), 2), max_tilt_deg=round(robot.max_tilt, 1), fallen=sim.fallen, hw_fell=hw.fell, back_on_stand_pose=back, busy=busy,
                   phases=sorted(p for p in phases if p), torque=[robot.mem[i][sb.TORQUE] for i in range(1, 13)], info=hw.pol_info, comm_errors=hw.bus.errors, logs=len(list((tmp / 'POLICY_LOGS').glob('policy_*.npz'))), told=any('하나씩' in t for t in msgs))
        hw.emergency(); hw.close(); imu.close(); return res
    a = walk('trained', .4, 4.)
    RES['6 policy walk through robot_core on the MuJoCo robot (servo as in training): glides to the policy pose, walks, stands, returns to the stand pose'] = (
        a['busy'] and not a['fallen'] and not a['hw_fell'] and a['advance_m'] > 1.0 and a['back_on_stand_pose'] and a['phases'] == ['in', 'out', 'walk'] and a['logs'] == 1 and a['comm_errors'] == 0,
        {k: a[k] for k in ('advance_m', 'side_m', 'max_tilt_deg', 'phases', 'info', 'busy', 'back_on_stand_pose', 'logs', 'comm_errors')})
    b = walk('trained', .4, 3., sync=False)
    RES['6 servos that do not answer SYNC READ: the joints are read one by one and the walk still works'] = (
        not b['fallen'] and b['advance_m'] > .7 and b['back_on_stand_pose'] and b['told'], {k: b[k] for k in ('advance_m', 'max_tilt_deg', 'comm_errors', 'told')})
    c = walk('project', .3, 4.)
    safe = (not c['fallen'] and c['back_on_stand_pose']) or (c['hw_fell'] and not any(c['torque']))
    RES[f'6 the same policy on the project\'s servo model (speed limit, 20 ms latency): {"walks" if not c["fallen"] else "FALLS, and the fall protection switches the torque off"}'] = (
        safe, {k: c[k] for k in ('advance_m', 'max_tilt_deg', 'fallen', 'hw_fell', 'info')})
    # guards added after the first walk on the real robot (2026-12-15: supply fell to 5.9 V, trunk buzzed at 5.5 Hz, a sole bracket broke)
    def guarded(word, spoil):
        sim, hw, robot, imu, msgs = start('trained'); hw.policy(path, (.2, 0., 0.), 8.); t0 = time.time()
        while (hw.pol_info or {}).get('phase') != 'walk' and time.time() - t0 < 5:
            time.sleep(.02)
        time.sleep(.3); undo = spoil(robot); t0 = time.time()
        while (hw.busy or hw.jobs) and hw.alive() and time.time() - t0 < 6:
            time.sleep(.05)
        took = time.time() - t0; undo and undo(); time.sleep(.3); text = (hw.pol_info or {}).get('text', '')
        on = [robot.mem[i][sb.TORQUE] for i in range(1, 13)]      # broken off mid-step the robot may still fall: then the fall protection must have let it go limp
        res = (word in text and took < 3.5 and ((hw.standing and not sim.fallen and all(on)) or (hw.fell and not any(on))),
               f'{took:.1f} s: {text}', dict(standing=hw.standing, hw_fell=hw.fell, sim_fallen=sim.fallen, tilt=round(robot.max_tilt, 1)))
        hw.emergency(); hw.close(); imu.close(); return res
    def sag(robot):
        for i in range(1, 13):
            robot.mem[i][sb.VOLT] = 70
    def limit(name, value):
        def spoil(robot):
            old = getattr(rc, name); setattr(rc, name, value); return lambda: setattr(rc, name, old)
        return spoil
    RES['6 guard: servo supply falling below 9 V ends the walk (crouch, then stand pose; limp if it falls on the way)'] = guarded('전압', sag)
    RES['6 guard: a trunk that shakes faster than the limit ends the walk (limit lowered for the test)'] = guarded('떨립니다', limit('POL_SHAKE', .05))
    RES['6 guard: joint targets that jump more than the limit end the walk (limit lowered for the test)'] = guarded('튑니다', limit('POL_JUMP', 1e-4))
    sim, hw, robot, imu, msgs = start('trained'); banned = rl_policy.Policy(pol.W, pol.b, dict(pol.meta, not_for_robot='시험')); hw.port = 'COM99'
    try:
        hw.policy(banned, (.2, 0., 0.), 3.); RES['6 guard: a policy marked "not for the robot" is refused on a real servo port'] = False
    except RuntimeError as e:
        RES['6 guard: a policy marked "not for the robot" is refused on a real servo port'] = ('막혀' in str(e) and not hw.jobs, str(e))
    free = rl_policy.Policy(pol.W, pol.b, {k: v for k, v in pol.meta.items() if k not in ('target_rate', 'not_for_robot')})
    try:
        hw.policy(free, (.05, 0., 0.), 3.); RES['6 guard: a policy without a joint speed limit is refused on a real servo port'] = False
    except RuntimeError as e:
        RES['6 guard: a policy without a joint speed limit is refused on a real servo port'] = ('속도 상한' in str(e) and not hw.jobs, str(e))
    lim = rl_policy.Policy(pol.W, pol.b, dict(pol.meta, target_rate=1.2)); rng = np.random.default_rng(3); ys = [lim.y.copy()]
    for _ in range(200):                                     # wild observations: the targets still move 1.2 rad/s at most
        ys.append(lim.step(lim.q0 + rng.normal(0, .5, 12), rng.normal(0, 3, 12), rng.normal(0, 2, 3), np.array([0., 0., -1.]), (.05, 0., 0.), 0.))
    fastest = float(np.abs(np.diff(ys, axis=0)).max() / lim.dt)
    calm = rl_policy.Policy(pol.W, pol.b, dict(pol.meta, target_rate=1.2, target_wn=10.)); count = [0]
    def flipping(x):                                         # in place of the network: an output that flips by +-0.3 rad every 20 ms
        count[0] += 1; return np.full(12, (.3 if count[0] % 2 else -.3) / calm.scale, np.float32)
    calm.act = flipping; zs = [calm.step(calm.q0, np.zeros(12), np.zeros(3), np.array([0., 0., -1.]), (.05, 0., 0.), 0.) for _ in range(400)]
    mid = np.rad2deg((np.clip(calm.q0 + .3, calm.lo, calm.hi) + np.clip(calm.q0 - .3, calm.lo, calm.hi)) / 2 - calm.q0)   # the middle of the two targets (a joint limit may cut one of them)
    zs = np.rad2deg(np.array(zs)[200:] - calm.q0); RES['6 policy: behind the second-order filter an output flipping by +-0.3 rad every 20 ms moves the targets 0.5 deg at most, around the middle'] = (float(np.ptp(zs, axis=0).max()) < .5 and float(np.abs(zs.mean(0) - mid).max()) < .2, dict(ripple_deg=round(float(np.ptp(zs, axis=0).max()), 3), offset_deg=round(float(np.abs(zs.mean(0) - mid).max()), 3)))
    RES['6 policy: joint targets of a policy with a speed limit never move faster than it (1.2 rad/s)'] = (.5 < fastest <= 1.2 + 1e-9, round(fastest, 3))
    hw.port = sb.SIM_PORT; sag(robot); robot.mem[1][sb.VOLT] = 106
    for i in range(2, 13):
        robot.mem[i][sb.VOLT] = 106
    time.sleep(.4)
    try:
        hw.policy(path, (.2, 0., 0.), 3.); RES['6 guard: with the battery at 10.6 V (the first walk on the robot) a policy walk does not start'] = False
    except RuntimeError as e:
        RES['6 guard: with the battery at 10.6 V (the first walk on the robot) a policy walk does not start'] = ('배터리' in str(e) and not hw.jobs, str(e)[:40])
    hw.emergency(); hw.close(); imu.close()
    # after the second walk on the real robot (2026-12-15 evening: the IMU read 8-12 deg standing, the Pi lost power mid-walk and with it the log)
    sim, hw, robot, imu, msgs = start('trained'); keep, rc.POL_TILT_START = rc.POL_TILT_START, -1.      # limit lowered for the test: any reading counts as a lean
    try:
        hw.policy(path, (.05, 0., 0.), 3.); RES['6 guard: a standing robot whose IMU reads more lean than the limit does not start a policy walk (limit lowered for the test)'] = False
    except RuntimeError as e:
        RES['6 guard: a standing robot whose IMU reads more lean than the limit does not start a policy walk (limit lowered for the test)'] = ('기울었다고' in str(e) and not hw.jobs, str(e)[:50])
    rc.POL_TILT_START = keep; logs = tmp / 'POLICY_LOGS'; before = set(logs.glob('policy_*')); hw.policy(path, (.05, 0., 0.), 4., scale=.1); t0 = time.time(); seen = False
    while (hw.busy or hw.jobs or time.time() - t0 < 1) and time.time() - t0 < 30:
        seen = seen or any(f.suffix == '.part' and f.exists() and f.stat().st_size for f in set(logs.glob('policy_*')) - before); time.sleep(.1)
    time.sleep(.3); fresh = sorted(set(logs.glob('policy_*')) - before); z = np.load(fresh[-1]) if fresh and fresh[-1].suffix == '.npz' else None
    swing = float(np.abs(z['target'] - pol.q0).max()) if z is not None else -1.
    RES['6 policy: with action scale 0.10 the targets stay within 0.10 x 4 rad of the default pose, and the log names the scale'] = (z is not None and abs(float(z['scale']) - .1) < 1e-9 and 0 < swing <= .4 + 1e-6 and not sim.fallen, dict(swing_rad=round(swing, 3), text=(hw.pol_info or {}).get('text', '')[:60]))
    RES['6 policy log: rows reach the disk during the walk (.part), a finished walk leaves only its .npz'] = (seen and [f.suffix for f in fresh] == ['.npz'], [f.name for f in fresh])
    hw.emergency(); hw.close(); imu.close()
    # sequencing and the network path, on plain virtual servos (they reach every goal at once) and a level IMU
    jump0, rc.POL_JUMP = rc.POL_JUMP, 9.                     # servos that jump to every goal while the trunk never moves: the policy's targets jump too, which is not what is tested here
    fake = bno085.FakeBNO(); stop = threading.Event(); feeding = threading.Event(); feeding.set()
    def feeder():
        while not stop.is_set():
            if feeding.is_set():
                fake.feed((0., 0., 0., 1.), (0., 0., 0.))
            time.sleep(.01)
    threading.Thread(target=feeder, daemon=True).start()
    imu = bno085.BNO085(fake, mount=bno085.IDENTITY, log=lambda m: None).start()
    robot = thubo_pi.Robot(sb.SIM_PORT, imu, log_dir=tmp / 'LOGS6', cal_path=tmp / 'pi_calibration6.json'); ready = threading.Event(); port = 18766
    threading.Thread(target=thubo_pi.serve, args=(robot, port, None, ready, stop), daemon=True).start(); ready.wait(3)
    said = []; rh = pi_client.RemoteHardware(said.append, lambda: cal); rh.connect(f'127.0.0.1:{port}'); hw = robot.hw; m = motions['walk_forward']
    try:
        rh.policy(path, (.2, 0., 0.), 3.); RES['6 over TCP: a policy walk is refused while the robot does not stand'] = False
    except RuntimeError as e:
        RES['6 over TCP: a policy walk is refused while the robot does not stand'] = ('기립' in str(e), str(e))
    rh.stand(m['qref'][0, 7:], m['qcmd'][0], ramp_s=.2); time.sleep(1.8); n0 = len(rh.sent); rh.policy(path, (.2, 0., 0.), 20.); time.sleep(2.6)
    walking = rh.busy and (rh.pol_info or {}).get('phase') == 'walk'; rh.policy_cmd((.3, 0., 0.)); time.sleep(.3); cmd = hw.pol_cmd.tolist(); rh.policy_cmd((9., 9., 9.)); time.sleep(.2); capped = hw.pol_cmd.tolist()
    rh.policy_stop(); t0 = time.time()
    while rh.busy and time.time() - t0 < 6:
        time.sleep(.05)
    took = time.time() - t0; time.sleep(.4)
    RES['6 over TCP: policy file sent once, walk starts, speed change arrives (and is limited), stop brings the robot back to the stand pose'] = (
        walking and len(rh.sent) == n0 + 1 and cmd == [.3, 0., 0.] and capped == rc.POL_CMD[1].tolist() and rh.standing and not rh.busy and 2. < took < 3.5 and bool(np.array_equal(hw.last, hw.hold_counts())) and '강화학습 보행' in str(rh.pol_info),
        f'stop took {took:.1f} s, {rh.pol_info}')
    rh.policy(path, (.2, 0., 0.), 20.); n1 = len(rh.sent); time.sleep(2.6); rh.close(); t0 = time.time()
    while hw.busy and time.time() - t0 < 6:
        time.sleep(.05)
    RES['6 the control program disconnects during a policy walk: the walk ends and the robot stands'] = (n1 == n0 + 1 and hw.standing and not hw.busy and time.time() - t0 < 4, hw.pol_info)
    rh.connect(f'127.0.0.1:{port}'); rh.policy(path, (.2, 0., 0.), 20.); time.sleep(2.6); feeding.clear(); t0 = time.time()      # the IMU goes silent in the middle of a walk
    while hw.busy and time.time() - t0 < 6:
        time.sleep(.05)
    time.sleep(.3); RES['6 IMU goes silent during a policy walk: the walk is broken off, the robot glides back to the stand pose and keeps standing'] = (
        hw.standing and hw.torque_on and not hw.busy and 'IMU' in str(hw.pol_info) and bool(np.array_equal(hw.last, hw.hold_counts())), hw.pol_info)
    try:
        rh.policy(path, (.2, 0., 0.), 3.); RES['6 without IMU data a policy walk is refused'] = False
    except RuntimeError as e:
        RES['6 without IMU data a policy walk is refused'] = ('IMU' in str(e), str(e)[:60])
    feeding.set(); time.sleep(.3); bus_ms = None; rh.emergency(); time.sleep(.3); r = rh.call('bus', m='sync', a=list(range(1, 13)))
    RES['6 all 12 positions with one SYNC READ through the Pi (the read-only check for the real servos)'] = (len(r['v']) == 12 and all(isinstance(v, int) for v in r['v']), f'{r["ms"]} ms')
    rh.close(); stop.set(); hw.close(); imu.close(); rc.POL_JUMP = jump0


if __name__ == '__main__':
    tmp = Path(tempfile.mkdtemp()); cal_path, cal = make_cal(tmp)
    try:
        mount = driver_tests(); closed_loop(mount, tmp, cal_path, cal); auto_mount(tmp, cal_path, cal); precise(tmp, cal_path, cal); network(mount, tmp, cal_path, cal); policy(tmp, cal_path, cal)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = 0
    for k, v in RES.items():
        ok = v[0] if isinstance(v, tuple) else v; bad += not ok
        print(('ok   ' if ok else 'FAIL ') + k + (f'  |  {v[1:] if len(v) > 2 else v[1]}' if isinstance(v, tuple) else ''))
    print('ALL PASS' if not bad else f'{bad} FAILED'); sys.exit(1 if bad else 0)
