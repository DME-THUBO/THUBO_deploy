"""Run an HZW49 Dry Run locally or request a live walk from the Orange Pi."""

import argparse
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'HARDWARE'))

from hzw_velocity import VELOCITY_RANGE
from operator_policy import walking_policy
from operator_service import PORT, PROTOCOL
import safety_switches as switches

DEFAULT_POLICY_DIR = Path.home() / '.cache' / 'thubo_deploy_phh' / 'policies'


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dry-run', 'live'), default='dry-run')
    parser.add_argument('--policy', default='hzw49_with_imu_2000.npz')
    parser.add_argument('--support', choices=('ground', 'suspended'), default='ground')
    parser.add_argument('--speed', type=float, default=.10)
    parser.add_argument('--seconds', type=float, default=1.20)
    parser.add_argument('--endpoint', default=f'127.0.0.1:{PORT}')
    parser.add_argument('--policy-dir', type=Path, default=DEFAULT_POLICY_DIR)
    return parser.parse_args()


def validate(args):
    if not math.isfinite(args.speed):
        raise ValueError('Speed must be finite.')
    if switches.CHECK_REQUEST_CONSTRAINTS and not VELOCITY_RANGE[0] <= args.speed <= VELOCITY_RANGE[1]:
        raise ValueError(f'Speed must be between {VELOCITY_RANGE[0]:.2f} and {VELOCITY_RANGE[1]:.2f} m/s.')
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError('Duration must be a positive finite number.')
    steps = round(args.seconds / .02)
    if (switches.CHECK_REQUEST_CONSTRAINTS and
            (steps > 3000 or not math.isclose(steps * .02, args.seconds, abs_tol=1e-8))):
        raise ValueError('Duration must be a multiple of 0.02 s between 0.02 and 60.00 s.')
    if Path(args.policy).name != args.policy or Path(args.policy).suffix != '.npz':
        raise ValueError('Choose an installed HZW49 .npz policy filename.')
    path = (args.policy_dir / args.policy).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Policy file not found: {path}')
    policy, _ = walking_policy(path)
    if not getattr(policy, 'hzw49', False):
        raise ValueError('CLI walk controls require one of the HZW49 With IMU or Without IMU policies.')
    if switches.CHECK_REQUEST_CONSTRAINTS and args.support == 'suspended' and policy.with_imu:
        raise ValueError('With IMU requires ground support.')
    return path, policy


class Session:
    def __init__(self, endpoint):
        host, separator, port = endpoint.rpartition(':')
        if not separator:
            host, port = endpoint, PORT
        self.connection = socket.create_connection((host, int(port)), timeout=12)
        self.connection.settimeout(12)
        self.stream = self.connection.makefile('rwb')

    def request(self, op, **fields):
        self.stream.write(json.dumps(dict(op=op, **fields)).encode() + b'\n')
        self.stream.flush()
        line = self.stream.readline(1_048_577)
        if not line or len(line) > 1_048_576:
            raise OSError('The Orange Pi returned an invalid response.')
        response = json.loads(line)
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'Orange Pi rejected the command.'))
        return response['result']

    def close(self):
        self.stream.close()
        self.connection.close()


def live_walk(args, policy):
    session = Session(args.endpoint)
    try:
        policies = session.request('policies')
        installed = next((entry for entry in policies if entry.get('name') == args.policy), None)
        if installed is None or installed.get('error'):
            raise RuntimeError((installed or {}).get('error') or
                               f'{args.policy} is not installed on the Orange Pi.')
        status = session.request('status')
        if status.get('protocol') != PROTOCOL or status.get('simulation'):
            raise RuntimeError('The endpoint is not the Orange Pi hardware service.')
        if switches.CHECK_WALK_START_INTERLOCKS and not status.get('walk_ready'):
            raise RuntimeError(status.get('walk_problem') or 'Robot is not ready for a live walk.')
        result = session.request(
            'walk', name=args.policy, support=args.support,
            forward=args.speed, seconds=args.seconds,
        )
        print(f'RL Walk accepted · {args.policy} · {args.support} · {args.speed:.2f} m/s · {args.seconds:.2f} s',
              flush=True)
        if result.get('state') == 'walking':
            print('Live policy execution started on the Orange Pi.', flush=True)

        try:
            while True:
                status = session.request('status')
                walking = status.get('walking') or {}
                if status.get('state') != 'walking':
                    if walking.get('text'):
                        print(walking['text'], flush=True)
                    elif status.get('state') == 'standing':
                        print('RL Walk finished · robot is standing at mechanical zero.', flush=True)
                    else:
                        print(f'RL Walk ended · {status.get("detail") or status.get("state")}', flush=True)
                    return
                phase = walking.get('phase', 'active')
                print(f'RL Walk · {phase}', flush=True)
                time.sleep(.2)
        except KeyboardInterrupt:
            session.request('torque_off')
            print('RL Walk interrupted · Torque Off requested.', flush=True)
    finally:
        session.close()
def main():
    args = arguments()
    try:
        path, policy = validate(args)
        mode = 'With IMU' if policy.with_imu else 'Without IMU'
        print(f'{args.mode.replace("-", " ").title()} selected · {mode} · {path.name} · '
              f'{args.speed:.2f} m/s · {args.seconds:.2f} s', flush=True)
        if args.mode == 'dry-run':
            subprocess.run(
                [sys.executable, str(HERE / 'hzw_preview.py'), str(path),
                 '--speed', f'{args.speed:.2f}', '--seconds', f'{args.seconds:.2f}'],
                cwd=HERE, check=True,
            )
        else:
            live_walk(args, policy)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f'thubo_walk: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
