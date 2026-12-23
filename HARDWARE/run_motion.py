"""Play a THUBO I35 motion table on 12 FEETECH STS3250 bus servos.

NOT TESTED ON HARDWARE. Written from the FEETECH STS (SMS_STS) memory table: torque enable 40,
goal position 42 (2 bytes, little endian), present position 56. Verify these against your servo
manual / FD software before powering the robot, and keep the robot hanging from a support for the first runs.

  python run_motion.py ../MOTION_I35_FOOT88/w135/walk_slow_first_trial.npz                 # dry run: prints, sends nothing
  python run_motion.py ../MOTION_I35_FOOT88/w135/walk_slow_first_trial.npz --port /dev/ttyUSB0 --go
  python run_motion.py --port /dev/ttyUSB0 --read                          # print present counts (for calibration.json)

calibration.json holds, per joint: servo id, direction (+1/-1) and the count at the model zero pose
(CAD upright pose: legs straight, feet flat, every model angle 0).
count = zero + direction * angle_rad * 4096 / (2 pi)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

NAMES = [f'{s}_{j}' for s in ('left', 'right') for j in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll')]
YAW, HR, HP, KN, AP, AR = range(6)
ADDR_TORQUE, ADDR_GOAL, ADDR_PRESENT = 40, 42, 56
MAX_STEP_COUNTS = 60      # refuse any single 10 ms command jump larger than this (about 5 deg)


def packet(servo_id, instruction, params):
    body = [servo_id, len(params) + 2, instruction, *params]
    return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])


class Bus:
    def __init__(self, port, baud):
        import serial                                   # pip install pyserial
        self.s = serial.Serial(port, baud, timeout=0.02)

    def write_byte(self, servo_id, addr, value):
        self.s.write(packet(servo_id, 0x03, [addr, value & 0xFF])); self.s.read(6)

    def read_position(self, servo_id):
        self.s.reset_input_buffer(); self.s.write(packet(servo_id, 0x02, [ADDR_PRESENT, 2]))
        r = self.s.read(8)
        if len(r) < 8 or r[0] != 0xFF or r[1] != 0xFF:
            raise IOError(f'no reply from servo {servo_id}')
        return r[5] | (r[6] << 8)

    def sync_goal(self, ids, counts):
        data = []
        for i, c in zip(ids, counts):
            c = int(c); data += [i, c & 0xFF, (c >> 8) & 0xFF]
        self.s.write(packet(0xFE, 0x83, [ADDR_GOAL, 2, *data]))


def load_calibration(path):
    cal = json.loads(Path(path).read_text(encoding='utf8'))
    ids = [cal['joints'][n]['id'] for n in NAMES]
    sign = np.array([cal['joints'][n]['direction'] for n in NAMES], float)
    zero = np.array([cal['joints'][n]['zero_count'] for n in NAMES], float)
    lo = np.deg2rad([cal['limits_deg'][n.split('_', 1)[1]][0] for n in NAMES]); hi = np.deg2rad([cal['limits_deg'][n.split('_', 1)[1]][1] for n in NAMES])
    return cal, ids, sign, zero, lo, hi


def read_imu():
    """Return (roll, pitch, gyro_x, gyro_y) in rad and rad/s in the pelvis frame (+X forward, +Y left, +Z up),
    or None to run open loop. Connect your IMU driver here."""
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('motion', nargs='?'); ap.add_argument('--port'); ap.add_argument('--baud', type=int, default=1000000)
    ap.add_argument('--calibration', default=str(Path(__file__).with_name('calibration.json')))
    ap.add_argument('--go', action='store_true', help='actually send commands'); ap.add_argument('--read', action='store_true')
    ap.add_argument('--speed', type=float, default=1.0, help='<1 plays slower (only sensible for supported/hanging tests)')
    ap.add_argument('--ankle_d', type=float, default=0.05); ap.add_argument('--hip_p', type=float, default=0.25)
    ap.add_argument('--load_scale', type=float, default=1.0, help='scales the load compensation part of the commands (0..1)')
    a = ap.parse_args()
    cal, ids, sign, zero, lo, hi = load_calibration(a.calibration)
    bus = Bus(a.port, a.baud) if a.port else None
    if a.read:
        for n, i in zip(NAMES, ids):
            print(f'{n:20s} id {i:2d} count {bus.read_position(i)}')
        return
    m = np.load(a.motion); t = m['t']; q = m['qref'][:, 7:] + a.load_scale * (m['qcmd'] - m['qref'][:, 7:]); wl = m['wl']
    q = np.clip(q, lo, hi)
    to_counts = lambda ang: np.round(zero + sign * ang * 4096 / (2 * np.pi))
    counts = to_counts(q)
    assert counts.min() >= 0 and counts.max() <= 4095, 'command outside 0..4095: check zero_count / direction'
    assert np.abs(np.diff(counts, axis=0)).max() <= MAX_STEP_COUNTS, 'motion table jumps too fast'
    print(f'{a.motion}: {t[-1]:.1f} s, {len(t)} commands, joint range deg min {np.rad2deg(q.min(0)).round(1)} max {np.rad2deg(q.max(0)).round(1)}')
    if not (a.go and bus):
        print('dry run - nothing sent. Add --port and --go to move the robot.'); return
    if not cal.get('calibrated'):
        sys.exit('calibration.json is still the template ("calibrated": false). Measure ids, directions and zero counts first.')
    try:
        now = np.array([bus.read_position(i) for i in ids], float)
        if np.abs(now - counts[0]).max() > 1200:
            sys.exit('present pose is far from the start pose; place the robot near standing first')
        for i in ids:
            bus.write_byte(i, ADDR_TORQUE, 1)
        n0 = 300                                            # 3 s ramp into the start pose
        for k in range(1, n0 + 1):
            s = k / n0; s = 3 * s * s - 2 * s ** 3
            bus.sync_goal(ids, now + s * (counts[0] - now)); time.sleep(0.01)
        input('In start pose. Press Enter to play (Ctrl-C stops and holds).')
        dt = float(t[1] - t[0]) / a.speed; t0 = time.perf_counter()
        for k in range(len(t)):
            cmd = q[k].copy(); imu = read_imu()
            if imu is not None:
                roll, pitch, gx, gy = imu; w = [wl[k], 1 - wl[k]]
                for leg in range(2):
                    o = 6 * leg
                    cmd[o + AP] += np.clip(w[leg] * a.ankle_d * gy, -.12, .12); cmd[o + AR] += np.clip(w[leg] * a.ankle_d * gx, -.12, .12)
                    cmd[o + HP] += np.clip(a.hip_p * pitch, -.12, .12); cmd[o + HR] += np.clip(a.hip_p * roll, -.12, .12)
                if abs(roll) > 0.5 or abs(pitch) > 0.5:
                    print('tilt beyond 29 deg - stopping'); break
            bus.sync_goal(ids, np.clip(to_counts(np.clip(cmd, lo, hi)), 0, 4095))
            lag = t0 + (k + 1) * dt - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    except KeyboardInterrupt:
        print('stopped - holding last pose')
    if input('Torque off? [y/N] ').lower() == 'y':
        for i in ids:
            bus.write_byte(i, ADDR_TORQUE, 0)


if __name__ == '__main__':
    main()
