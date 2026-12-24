"""Single-client control service. The serial bus belongs to the Pi."""

import argparse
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
            os.replace(temp, backup)
        finally:
            temp.unlink(missing_ok=True)


class Operator:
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

    def list_policies(self):
        result = []
        for path in sorted(self.policy_dir.glob('*.npz')):
            stat = path.stat()
            revision = (stat.st_mtime_ns, stat.st_size)
            if self.policy_cache.get(path, (None,))[0] != revision:
                error = ''
                try:
                    operator_policy.walking_policy(path)
                except (OSError, ValueError, TypeError, IndexError, KeyError, EOFError, BadZipFile) as exc:
                    error = str(exc)
                self.policy_cache[path] = (revision, error)
            result.append(dict(name=path.name, error=self.policy_cache[path][1]))
        return result

    def torque_on(self):
        if not self.loaded_calibration.get('calibrated'):
            raise ValueError('Confirm the mechanical zero of all 12 joints first.')
        if self.torque is not False or self.hw.alive():
            raise ValueError('Torque Off must be confirmed before enabling torque.')
        self.hw.pol_info = None
        self.hw.stand()
        self.torque = True  # An enable request is now in progress and must be released on demand.

    def walk(self, name):
        if not self.hw.standing or not self.hw.at_stand_target() or self.hw.busy or self.hw.jobs:
            raise ValueError('Wait for the robot to reach mechanical zero.')
        if Path(name).name != name or Path(name).suffix != '.npz':
            raise ValueError('Select an installed .npz policy.')
        policy, speed = operator_policy.walking_policy(self.policy_dir / name)
        if np.any(policy.q0 < self.hw.lo) or np.any(policy.q0 > self.hw.hi):
            raise ValueError('The policy starting posture is outside the robot joint limits.')
        print(f'RL Walk: {name} at {speed:g} m/s', flush=True)
        self.hw.policy(policy, (speed, 0., 0.), seconds=4., scale=min(.1, policy.scale0))

    def status(self):
        hw = self.hw
        if not hw.alive() and (hw.fault or hw.fell) and self.torque is True:
            self.release()
        sample = hw.imu.sample() if hw.imu else None
        ready = bool(hw.standing and not hw.busy and not hw.jobs and hw.at_stand_target())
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
        walk_problem = hw.can_policy() if ready else ''
        angles = None
        if hw.alive() and hw.tel and np.all(hw.tel['seen'] > 0):
            if np.all(hw.tel['seen'] > time.monotonic() - .35):
                angles = (hw.sign * (hw.tel['pos'] - hw.zero) * (2 * np.pi / 4096)).tolist()
        return dict(
            protocol=PROTOCOL, state=state, simulation=self.simulation,
            torque=self.torque if not hw.alive() else True if hw.standing else None,
            servo=bool(hw.bus), servo_ready=bool(hw.bus and (
                self.torque is False or angles is not None
            )), calibrated=bool(self.loaded_calibration.get('calibrated')),
            joint_angles=angles, imu=sample, imu_problem=self.imu_problem, imu_level=self.level is not None,
            voltage=float(hw.tel['volt'].min()) if hw.tel else None,
            detail=self.release_note or hw.fault or ('Fall detected.' if hw.fell else self.calibration_problem),
            walk_ready=ready and not walk_problem, walk_problem=walk_problem, walking=hw.pol_info,
        )

    def handle(self, request):
        op = request.get('op')
        if op == 'status':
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
        if op == 'torque_off':
            self.release()
        else:
            self.attach()
            if op == 'torque_on':
                self.torque_on()
            elif op == 'walk':
                self.walk(request['name'])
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
            else:
                raise ValueError('Unknown console command.')
        return self.status()

    def disconnect(self):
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
        operator = Operator(args.port, args.calibration, args.imu_mount, args.policies, args.sim)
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
