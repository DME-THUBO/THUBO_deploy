"""Single-client control service. The serial bus belongs to the Pi."""

import argparse
from copy import deepcopy
import json
import os
import socketserver
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

import bno085
import joint_zeros
import safety_switches as switches
import operator_policy
import robot_core as rc
import servo_bus as sb


PORT = 8766
PROTOCOL = 'thubo-console-1'
CONFIG = Path.home() / '.config' / 'thubo_deploy_phh'
ROOT = Path(__file__).resolve().parents[1]


def save_config(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
            file.close()  # Windows cannot replace an open temporary file.
            if path.exists():
                backup = path.with_suffix('.previous.json')
                write_backup(path, backup)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_backup(path, backup):
    previous = path.read_bytes()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(previous)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temp, backup)
        finally:
            temp.unlink(missing_ok=True)


class Operator:
    suspended_test = False
    allow_ground = False
    def __init__(self, port, calibration, mount, policies, simulation=False):
        self.port = port
        self.calibration_path = calibration
        self.mount_path = mount
        self.policy_dir = policies
        self.simulation = simulation
        self.hw = rc.Hardware(print, log_dir=None if simulation else ROOT / 'LOGS', cal=self.load_calibration)
        self.imu_problem = ''
        self.level = None
        self.torque = None
        self.release_note = ''
        self.policy_cache = {}
        self.zero_session = joint_zeros.ZeroCalibration()
        self.calibration_problem = ''
        try:
            self.loaded_calibration = rc.load_cal(calibration) if calibration.exists() else self.initial_calibration()
            if not self.valid_calibration(self.loaded_calibration):
                raise ValueError('Calibration fields are incomplete.')
        except (OSError, TypeError, ValueError) as exc:
            self.loaded_calibration = self.initial_calibration()
            self.loaded_calibration['calibrated'] = False
            self.calibration_problem = f'Calibration could not be loaded: {exc}'

    def load_calibration(self):
        return self.loaded_calibration

    def log_policy_event(self, run_id, event, data):
        if self.simulation:
            return
        try:
            ROOT.joinpath('LOGS').mkdir(parents=True, exist_ok=True)
            path = ROOT / 'LOGS' / f'policy_{run_id}_events.jsonl'
            record = dict(timestamp_local=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                          run_id=run_id, event=event, data=data)
            with path.open('a', encoding='utf-8') as file:
                file.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
                file.flush()
                os.fsync(file.fileno())
        except OSError as exc:
            print(f'Policy event log write failed: {exc}', flush=True)

    @staticmethod
    def valid_calibration(cal):
        try:
            ids = [cal['joints'][name]['id'] for name in rc.NAMES]
            return (len(set(ids)) == 12 and all(type(sid) is int and 1 <= sid <= 253 for sid in ids)
                    and all(
                        row['direction'] in (-1, 1) and type(row['zero_count']) is int
                        and 0 <= row['zero_count'] <= 4095
                        for row in (cal['joints'][name] for name in rc.NAMES)
                    )
                    and all(
                        len(bounds) == 2 and np.isfinite(bounds).all() and bounds[0] <= 0 <= bounds[1]
                        for bounds in (cal['limits_deg'][name] for name in rc.JN)
                    ))
        except (KeyError, TypeError):
            return False

    def initial_calibration(self):
        template = rc.load_cal()
        template['calibrated'] = self.simulation
        template['note'] = 'Confirm the mechanical zeros before enabling torque.'
        if self.simulation:
            for joint in template['joints'].values():
                joint['id'] -= 1
                joint['zero_count'] = 2048
        return template

    def attach(self):
        if self.port is None:
            raise ValueError('The service is in IMU-only mode.')
        if self.hw.bus:
            return
        self.hw.open(self.port)
        try:
            self.release()
        except (OSError, RuntimeError, ValueError):
            self.hw.close()
            self.torque = None
            raise

    def release(self):
        self.zero_session.clear()
        hw = self.hw
        self.torque = None
        self.release_note = ''
        hw.halt()
        if not hw.bus:
            return
        hw.bus.torque_off_all()
        if hw.alive() or not self.confirm_release(self.ids()):
            self.release_note = 'Torque Off could not be confirmed on all 12 servos.'
            return
        self.torque = False

    def confirm_release(self, ids):
        bus = self.hw.bus
        statuses = bus.sync_read(ids, sb.TORQUE, 1, wait=.02)
        for index, value in enumerate(statuses):
            if value is None:
                try:
                    statuses[index] = bus.read(ids[index], sb.TORQUE, 1)
                except OSError:
                    pass
        return all(value == b'\x00' for value in statuses)

    def ids(self):
        return [self.loaded_calibration['joints'][name]['id'] for name in rc.NAMES]

    def require_released(self):
        if self.torque is not False or self.hw.alive():
            raise ValueError('Confirm Torque Off before calibrating.')

    def save_calibration(self, rows):
        self.zero_session.clear()
        if self.hw.alive():
            raise ValueError('Stop motion before calibrating.')
        if set(rows) != set(rc.NAMES):
            raise ValueError('Calibration must contain all 12 joints.')
        cal = self.loaded_calibration.copy()
        joints = {}
        for name in rc.NAMES:
            row = rows[name]
            sid, direction, zero = (row[key] for key in ('id', 'direction', 'zero_count'))
            if any(type(value) is not int for value in (sid, direction, zero)):
                raise ValueError(f'{name}: calibration fields must be integers.')
            if not 1 <= sid <= 253 or direction not in (-1, 1) or not 0 <= zero <= 4095:
                raise ValueError(f'{name}: invalid ID, direction or zero count.')
            limits = cal['limits_deg'][name.split('_', 1)[1]]
            extremes = [zero + direction * angle * 4096 / 360 for angle in limits]
            if min(extremes) < 0 or max(extremes) > 4095:
                raise ValueError(f'{name}: zero and limits cross the servo count boundary.')
            joints[name] = dict(id=sid, direction=direction, zero_count=zero)
        if len({row['id'] for row in joints.values()}) != 12:
            raise ValueError('Each joint needs a distinct servo ID.')
        if not self.confirm_release([joints[name]['id'] for name in rc.NAMES]):
            raise ValueError('Torque Off was not confirmed for the proposed 12 servo IDs.')
        cal.update(joints=joints, calibrated=True, variant='I35', note='Mechanical zeros confirmed in the console.')
        cal.pop('imu_trim', None)
        save_config(self.calibration_path, cal)
        self.loaded_calibration = cal
        self.calibration_problem = self.release_note = ''
        self.torque = False

    def restore_calibration(self):
        backup = self.calibration_path.with_suffix('.previous.json')
        if not backup.exists():
            raise ValueError('No previous calibration has been saved.')
        self.save_calibration(rc.load_cal(backup)['joints'])

    def joint_readings(self, ids):
        if len(ids) != 12 or len(set(ids)) != 12 or any(type(sid) is not int or not 1 <= sid <= 253 for sid in ids):
            raise ValueError('Enter 12 distinct servo IDs between 1 and 253.')
        positions = []
        for sid in ids:
            try:
                positions.append(self.hw.bus.position(sid))
            except OSError:
                positions.append(None)
        return positions

    def mount_imu(self, forward):
        self.require_released()
        imu = self.hw.imu
        if imu is None:
            raise ValueError(self.imu_problem or 'The IMU is disconnected.')
        if not forward:
            self.level = imu.mean_up()
            return
        if self.level is None:
            raise ValueError('Capture the upright pose first.')
        rows, angle = bno085.mount_from_poses(self.level, imu.mean_up())
        save_config(self.mount_path, dict(pelvis_axes_in_sensor=rows, lean_angle_deg=angle))
        imu.mount = rows
        self.level = None

    def zero_ankle_pitch(self):
        self.require_released()
        cal = self.loaded_calibration
        if not cal.get('calibrated') or self.calibration_problem:
            raise ValueError('A valid saved joint calibration is required.')
        if not self.confirm_release(self.ids()):
            raise ValueError('Torque Off was not confirmed on all 12 servos.')
        names = ('left_ankle_pitch', 'right_ankle_pitch')
        positions = joint_zeros.sample_positions(
            cal, lambda sid: joint_zeros.read_motor(self.hw.bus.s, sid), names)
        updated = deepcopy(cal)
        for name, count in zip(names, positions):
            updated['joints'][name]['zero_count'] = count
        joint_zeros.validate(updated)
        save_config(self.calibration_path, updated)
        self.loaded_calibration = updated
        self.zero_session.clear()
        return updated

    def zero_imu_level(self):
        self.require_released()
        imu = self.hw.imu
        if imu is None or imu.mount is None:
            raise ValueError('Set the IMU mounting axes first.')
        samples = []
        for _ in range(21):
            att = imu.sample()
            up = imu.up()
            if (up is None or not att or not att['ok'] or att['age'] > .05
                    or np.linalg.norm([att[k] for k in ('gx', 'gy', 'gz')]) > .08):
                raise ValueError('Hold the pelvis level and still, then try again.')
            samples.append(up)
            time.sleep(.03)
        z = np.array(bno085.unit(np.mean(samples, axis=0)))
        if min(np.array(samples) @ z) < np.cos(np.deg2rad(1.)):
            raise ValueError('Pelvis moved during calibration. Hold it level and still.')
        y = np.cross(z, imu.mount[0])
        if np.linalg.norm(y) < .5:
            raise ValueError('Check the IMU mounting and level pose.')
        y = np.array(bno085.unit(y))
        rows = np.stack((np.cross(y, z), y, z)).tolist()
        save_config(self.mount_path, dict(pelvis_axes_in_sensor=rows,
                                          source='Operator-confirmed level pose'))
        imu.mount = rows
        self.level = None

    def list_policies(self):
        result = []
        for path in sorted(self.policy_dir.glob('*.npz')):
            stat = path.stat()
            revision = (stat.st_mtime_ns, stat.st_size)
            if self.policy_cache.get(path, (None,))[0] != revision:
                error = ''
                try:
                    policy, _ = operator_policy.walking_policy(path)
                except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, BadZipFile) as exc:
                    error = str(exc)
                variant = getattr(policy, 'variant', None) if not error else None
                self.policy_cache[path] = (revision, error, variant)
            result.append(dict(name=path.name, error=self.policy_cache[path][1],
                               hzw_variant=self.policy_cache[path][2]))
        return result

    def torque_on(self, support=None):
        if support is not None and (support != "ground" or not self.allow_ground):
            raise ValueError("Ground mode is unavailable.")
        self.zero_session.clear()
        if not self.loaded_calibration.get('calibrated'):
            raise ValueError('Confirm the mechanical zero of all 12 joints first.')
        if self.torque is not False or self.hw.alive():
            raise ValueError('Torque Off must be confirmed before enabling torque.')
        if not self.simulation and any(p['hzw_variant'] for p in self.list_policies()):
            import hzw_stream
            hzw_stream.before_stand(self.hw,self.loaded_calibration,support)
        self.hw.pol_info = None
        self.hw.stand()
        self.torque = True  # An enable request is now in progress and must be released on demand.

    def walk(self, name, *, forward=None, support=None, seconds=1.2, run_id=None):
        if switches.CHECK_WALK_START_INTERLOCKS and (
                not self.hw.standing or not self.hw.at_stand_target()):
            raise ValueError('Wait for the robot to reach mechanical zero.')
        if switches.CHECK_NO_CONCURRENT_ACTIONS and (self.hw.busy or self.hw.jobs):
            raise ValueError('Another movement is already active or queued.')
        if Path(name).name != name or Path(name).suffix != '.npz':
            raise ValueError('Select an installed .npz policy.')
        policy, speed = operator_policy.walking_policy(self.policy_dir / name)
        if self.suspended_test:
            allowed = ((support == 'suspended' and getattr(policy, 'variant', None) == 'without_imu')
                       or (support == 'ground' and self.allow_ground))
            if not getattr(policy, 'hzw49', False) or not allowed:
                raise ValueError('Choose an allowed HZW49 policy and support mode.')
        # Keep the policy-start limit check available behind the recovery switch.
        if switches.CHECK_JOINT_LIMIT_AND_CLEARANCE and (
                np.any(policy.q0 < self.hw.lo) or np.any(policy.q0 > self.hw.hi)):
            raise ValueError('The policy starting posture is outside the robot joint limits.')
        if getattr(policy, 'hzw49', False):
            self.hw.policy(policy, (forward,0.,0.), seconds=seconds, support=support, run_id=run_id)
            return
        print(f'RL Walk: {name} at {speed:g} m/s', flush=True)
        self.hw.policy(policy, (speed, 0., 0.), seconds=4., scale=min(.1, policy.scale0))

    def status(self):
        hw = self.hw
        if (switches.CHECK_AUTO_TORQUE_RELEASE and not hw.alive()
                and (hw.fault or hw.fell) and self.torque is True):
            self.release()
        sample = hw.imu.sample() if hw.imu else None
        ready = bool(hw.standing and not hw.busy and not hw.jobs and hw.at_stand_target())
        start_switch_ready = bool(
            not switches.CHECK_WALK_START_INTERLOCKS and hw.alive() and self.torque is True
            and (not switches.CHECK_NO_CONCURRENT_ACTIONS or (not hw.busy and not hw.jobs))
        )
        concurrent_switch_ready = bool(
            not switches.CHECK_NO_CONCURRENT_ACTIONS and hw.alive() and self.torque is True
        )
        walk_available = ready or start_switch_ready or concurrent_switch_ready
        if self.port is None:
            state = 'imu_only'
        elif hw.fault or hw.fell:
            state = 'fault'
        elif hw.busy or hw.jobs:
            state = 'walking'
        elif ready:
            state = 'standing'
        elif hw.alive():
            state = 'positioning'
        else:
            state = 'released' if self.torque is False else 'unknown'
        walk_problem = ''
        if ready and switches.CHECK_IMU_HEALTH:
            if sample is None or sample.get('age', 1.) > .1 or not sample.get('ok'):
                walk_problem = 'No valid, fresh mounted IMU sample.'
        if (ready and not walk_problem and switches.CHECK_IMU_POSE_AND_RATE and sample
                and np.rad2deg(sample['tilt']) > hw.start_tilt_limit):
            walk_problem = (f'Standing tilt {np.rad2deg(sample["tilt"]):.1f}° exceeds '
                            f'{hw.start_tilt_limit:g}°.')
        extra = {}
        if self.allow_ground:
            import hzw_stream
            ground_limit = hzw_stream.start_tilt_limit(hw,'ground')
            ground_problem = walk_problem
            if (ready and not ground_problem and switches.CHECK_IMU_POSE_AND_RATE and sample
                    and np.rad2deg(sample['tilt']) > ground_limit):
                ground_problem = f'Standing tilt exceeds {ground_limit:g}°.'
            extra.update(ground_walk_ready=ready and not ground_problem,
                         ground_walk_problem=ground_problem,allow_ground=True)
        if not self.simulation and hw.bus and not hw.alive() and self.torque is False:
            readings = []
            problems = []
            # Idle telemetry only. The motion thread exclusively owns live reads.
            ids = self.ids()
            import hzw_stream
            read_started = time.monotonic()
            try:
                # Run idle USB transactions on the same core tested under load.
                # The motion thread owns the bus instead once torque is enabled.
                import runtime_i35 as rt
                with rt.on_cpu(4):
                    positions,volts,temps = hzw_stream.feedback(hw.bus,ids,False,idle_retry=True)
                batch = {sid:dict(id=sid,torque=0,error=0,position=int(q),
                                  voltage=float(v),temperature=int(t))
                         for sid,q,v,t in zip(ids,positions,volts,temps)}
            except (OSError,ValueError) as exc:
                problems.append(f'Group read failed: {exc}')
                # Preserve individual diagnostics when any group fails.
                batch = {}
            for sid in ids:
                try:
                    row = batch.get(sid) or joint_zeros.read_motor(hw.bus.s, sid)
                except OSError:
                    row = None
                if not row:
                    problems.append(f'ID {sid} offline')
                    continue
                readings.append(row)
                if switches.CHECK_SERVO_STATE and (row['torque'] or row['error']):
                    problems.append(f'ID {sid} check servo status')
                if (switches.CHECK_SERVO_TEMPERATURE and not batch
                        and not rc.servo_temperature_ok(sid, row['temperature'])):
                    problems.append(f"ID {sid} temperature {row['temperature']} °C")
            if switches.CHECK_IMU_HEALTH and (not sample or not sample.get('ok')):
                problems.append('check IMU')
            if self.allow_ground:
                ground_problems = problems.copy()
                if (switches.CHECK_IMU_POSE_AND_RATE and sample and sample.get('ok')
                        and np.rad2deg(sample['tilt']) > ground_limit):
                    ground_problems.append(f"tilt {np.rad2deg(sample['tilt']):.1f}° exceeds {ground_limit:g}°")
                extra['ground_start_problem'] = ' · '.join(ground_problems)
            if (switches.CHECK_IMU_POSE_AND_RATE and sample and sample.get('ok')
                    and np.rad2deg(sample['tilt']) > hw.start_tilt_limit):
                problems.append(f"tilt {np.rad2deg(sample['tilt']):.1f}° exceeds {hw.start_tilt_limit:g}°")
            extra.update(servos=readings, start_problem=' · '.join(problems))
            extra.update(servo_diagnostics=dict(hw.bus.rx_stats),servo_read_ms=round((time.monotonic()-read_started)*1000,3),
                         servo_read_mode='grouped' if batch else 'individual fallback')
            if problems:
                walk_problem = extra['start_problem']
            if (len(readings)!=12 or (switches.CHECK_SERVO_STATE
                                      and any(r['torque'] for r in readings))):
                self.torque = None
                state = 'unknown'
        angles = None
        if hw.alive() and hw.tel and np.all(hw.tel['seen'] > 0):
            if np.all(hw.tel['seen'] > time.monotonic() - .35):
                angles = (hw.sign * (hw.tel['pos'] - hw.zero) * (2 * np.pi / 4096)).tolist()
        return dict(
            protocol=PROTOCOL, state=state, simulation=self.simulation,
            start_tilt_limit=hw.start_tilt_limit, suspended_test=self.suspended_test,
            adjustable_hzw=True,
            zero_calibration=self.port is not None and not self.calibration_problem,
            zero_tolerance=joint_zeros.ZERO_TOLERANCE, zero_problem=self.calibration_problem,
            torque=self.torque if not hw.alive() else True if hw.standing else None,
            servo=bool(hw.bus), servo_ready=bool(hw.bus and (
                self.torque is False or angles is not None
            )), calibrated=bool(self.loaded_calibration.get('calibrated')),
            joint_angles=angles, imu=sample, imu_problem=self.imu_problem, imu_level=self.level is not None,
            voltage=(min(r['voltage'] for r in extra['servos']) if extra.get('servos')
                     else float(hw.tel['volt'].min()) if hw.tel else None),
            detail=self.release_note or hw.fault or ('Fall detected.' if hw.fell else self.calibration_problem),
            walk_ready=walk_available and not walk_problem, walk_problem=walk_problem, walking=hw.pol_info, **extra,
        )

    def handle(self, request):
        op = request.get('op')
        if op == 'status':
            self.hw.console_seen = time.monotonic()
            if self.port is not None and not self.hw.bus:
                try:
                    self.attach()
                except (OSError, RuntimeError) as exc:
                    self.release_note = str(exc)
            return self.status()
        if op == 'policies':
            return self.list_policies()
        if op == 'calibration':
            return self.loaded_calibration
        if self.port is None:
            raise ValueError('This operation is unavailable in IMU-only mode.')
        if op in joint_zeros.OPERATIONS:
            if op != 'discard_zeros':
                if self.calibration_problem:
                    raise ValueError(self.calibration_problem)
                self.require_released()
                if not self.hw.bus:
                    raise ValueError('Connect the servo bus before calibrating.')
            result = self.zero_session.handle(
                request, self.loaded_calibration,
                lambda sid: joint_zeros.read_motor(self.hw.bus.s, sid), self.calibration_path, save_config)
            if op == 'save_verified_zeros':
                self.loaded_calibration = result
            return result
        if op == 'torque_off':
            self.release()
        else:
            self.attach()
            if op == 'torque_on':
                self.torque_on(request.get('support'))
            elif op == 'walk':
                run_id = ''.join(c for c in str(request.get('run_id') or time.time_ns())
                                 if c.isalnum() or c in '-_')
                self.log_policy_event(run_id, 'request', {
                    'policy': request.get('name'), 'support': request.get('support'),
                    'speed_m_s': request.get('forward'), 'duration_s': request.get('seconds',1.2),
                })
                try:
                    self.walk(request['name'],forward=request.get('forward'),support=request.get('support'),
                              seconds=request.get('seconds',1.2),run_id=run_id)
                except Exception as exc:
                    self.log_policy_event(run_id, 'request_failed',
                                          {'error': f'{type(exc).__name__}: {exc}'})
                    raise
                self.log_policy_event(run_id, 'accepted', {'queued': True})
            elif op == 'joints':
                if self.hw.alive():
                    raise ValueError('Stop motion before reading the calibration counts.')
                return self.joint_readings(request['ids'])
            elif op == 'save_calibration':
                self.save_calibration(request['joints'])
            elif op == 'restore_calibration':
                self.restore_calibration()
            elif op == 'imu_level':
                self.mount_imu(forward=False)
            elif op == 'imu_forward':
                self.mount_imu(forward=True)
            elif op == 'imu_zero_level':
                self.zero_imu_level()
            elif op == 'zero_ankle_pitch':
                return self.zero_ankle_pitch()
            else:
                raise ValueError('Unknown console command.')
        return self.status()

    def disconnect(self):
        self.zero_session.clear()
        self.hw.clear()
        self.hw.policy_stop()
        self.level = None


class ConsoleHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(3.)
        operator = self.server.operator
        try:
            while True:
                line = self.rfile.readline(16385)
                if not line or len(line) > 16384:
                    return
                try:
                    request = json.loads(line)
                    result = operator.handle(request)
                    reply = dict(ok=True, result=result)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, EOFError, BadZipFile) as exc:
                    reply = dict(ok=False, error=str(exc))
                self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b'\n')
        except OSError:
            pass
        finally:
            operator.disconnect()


class ConsoleServer(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, port, operator):
        super().__init__(('127.0.0.1', port), ConsoleHandler)
        self.operator = operator


def simulated_imu(stack):
    device = bno085.FakeBNO()
    stop = threading.Event()

    def feed():
        while not stop.is_set():
            device.feed((0., 0., 0., 1.), (0., 0., 0.))
            stop.wait(.01)

    threading.Thread(target=feed, daemon=True).start()
    stack.callback(stop.set)
    imu = bno085.BNO085(device, mount=bno085.IDENTITY).start()
    stack.callback(imu.close)
    return imu


def main():
    parser = argparse.ArgumentParser(description='THUBO I35 operator service')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--port', help='Explicit servo adapter path on the Pi')
    mode.add_argument('--sim', action='store_true', help='Use simulated servos and IMU')
    mode.add_argument('--imu-only', action='store_true', help='Read the IMU without opening or commanding servos')
    parser.add_argument('--tcp', type=int, default=PORT)
    parser.add_argument('--suspended-test', action='store_true',
                        help='Allow up to 10 degrees at startup for the bounded suspended trial only')
    parser.add_argument('--allow-ground', action='store_true', help='Allow Ground HZW49 trials alongside suspended trials')
    parser.add_argument('--calibration', type=Path, default=CONFIG / 'calibration.json')
    parser.add_argument('--imu-mount', type=Path, default=CONFIG / 'imu_mount.json')
    parser.add_argument('--policies', type=Path, default=ROOT / 'POLICY')
    parser.add_argument('--bus', type=int, default=5, help='BNO085 I²C bus number')
    parser.add_argument('--addr', type=lambda value: int(value, 0), default=0x4a)
    args = parser.parse_args()

    with ExitStack() as stack:
        if args.sim:
            temp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='thubo-console-')))
            args.port = sb.SIM_PORT
            args.calibration = temp / 'calibration.json'
            args.imu_mount = temp / 'imu_mount.json'
        if not args.sim:
            import runtime_i35 as rt
            stack.enter_context(rt.singleton(ROOT))
            rt.configure()
            import signal
            signal.signal(signal.SIGTERM,signal.default_int_handler)
        operator = Operator(args.port, args.calibration, args.imu_mount, args.policies, args.sim)
        operator.suspended_test = args.suspended_test
        operator.allow_ground = args.allow_ground
        if args.suspended_test:
            operator.hw.start_tilt_limit = 10.
        server = stack.enter_context(ConsoleServer(args.tcp, operator))
        if args.sim:
            operator.hw.imu = simulated_imu(stack)
        else:
            device = None
            try:
                device = bno085.find(args.bus, args.addr)
                operator.hw.imu = bno085.BNO085(device, mount=bno085.load_mount(args.imu_mount)).start()
                stack.callback(operator.hw.imu.close)
            except (OSError, ValueError) as exc:
                if device:
                    device.close()
                operator.imu_problem = str(exc)
        print(f'THUBO console at 127.0.0.1:{server.server_address[1]}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            try:
                operator.release()
            finally:
                operator.hw.close()
