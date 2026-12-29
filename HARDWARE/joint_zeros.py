"""I35 session calibration using only fresh, torque-off encoder reads."""

from copy import deepcopy
from statistics import median
import time

import robot_core as rc
import servo_bus as sb


ZERO_TOLERANCE = 6  # encoder counts, about 0.53 degrees
OPERATIONS = ('capture_zeros', 'verify_zeros', 'save_verified_zeros', 'discard_zeros')


def read_motor(port, sid):
    """Read torque, position and diagnostics in one checksum-checked STS reply."""
    if type(sid) is not int or not 1 <= sid <= 253 or sb.READ != 2:
        raise ValueError('Unknown motor or instruction.')
    n = sb.TEMP - sb.TORQUE + 1
    request = sb.packet(sid, sb.READ, [sb.TORQUE, n])
    port.reset_input_buffer()
    port.write(request)
    reply = port.read(n + 6)
    if reply.startswith(request):
        reply = reply[len(request):] + port.read(len(request))
    if (len(reply) != n + 6 or reply[:4] != bytes([255, 255, sid, n+2])
            or sum(reply[2:]) % 256 != 255):
        return None
    data = reply[5:-1]
    offset = sb.PRESENT - sb.TORQUE
    return dict(id=sid, torque=data[0], error=reply[4],
                position=int.from_bytes(data[offset:offset+2], 'little'),
                voltage=data[sb.VOLT-sb.TORQUE]/10, temperature=data[sb.TEMP-sb.TORQUE])


def validate(cal, template=None):
    """Check that mechanical limits can be represented without encoder wrap."""
    if not isinstance(cal, dict) or cal.get('variant') != 'I35' or type(cal.get('calibrated')) is not bool:
        raise ValueError('Expected an I35 calibration.')
    joints, limits = cal.get('joints'), cal.get('limits_deg')
    if not isinstance(joints, dict) or set(joints) != set(rc.NAMES) or not isinstance(limits, dict):
        raise ValueError('The I35 calibration requires all 12 joints and limits.')
    seen = set()
    for name in rc.NAMES:
        row = joints[name]
        if not isinstance(row, dict):
            raise ValueError(f'{name}: invalid calibration row.')
        sid, direction, zero = (row.get(key) for key in ('id', 'direction', 'zero_count'))
        if (any(type(x) is not int for x in (sid, direction, zero))
                or not 1 <= sid <= 253 or sid in seen or direction not in (-1, 1)
                or not 0 <= zero <= 4095):
            raise ValueError(f'{name}: invalid ID, direction or zero count.')
        seen.add(sid)
        if template is not None:
            expected = template['joints'][name]
            if (sid, direction) != (expected['id'], expected['direction']):
                raise ValueError(f'{name}: ID or direction differs from the I35 mapping.')
        bounds = limits.get(name.split('_', 1)[1])
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(type(x) in (int, float) and -360 <= x <= 360 for x in bounds)
                or not bounds[0] <= 0 <= bounds[1] or bounds[0] == bounds[1]):
            raise ValueError(f'{name}: invalid joint limits.')
        if any(not 0 <= zero + direction * angle * 4096 / 360 <= 4095 for angle in bounds):
            raise ValueError(f'{name}: zero and limits cross the servo count boundary.')


def sample_positions(cal, read, names=rc.NAMES):
    """Three new passes in model order, independent of telemetry caches."""
    ids = [cal['joints'][name]['id'] for name in names]
    samples = [[] for _ in ids]
    for i in range(3):
        if i:
            time.sleep(.025)
        for sid, values in zip(ids, samples):
            row = read(sid)
            if not row or row.get('id') != sid:
                raise ValueError(f'Servo {sid}: missing or mismatched reply.')
            if row.get('torque') != 0 or row.get('error') != 0:
                raise ValueError(f'Servo {sid}: torque must be off and status clear.')
            pos = row.get('position')
            if type(pos) is not int or not 0 <= pos <= 4095:
                raise ValueError(f'Servo {sid}: invalid encoder reading.')
            values.append(pos)
            if max(values) - min(values) > ZERO_TOLERANCE:
                raise ValueError(f'Servo {sid} moved. Hold all joints still and retry.')
    return [median(values) for values in samples]


class ZeroCalibration:
    """One draft per console connection. A successful verification permits one save."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.draft = None
        self.verified = False

    def handle(self, request, calibration, read, path, save_config):
        op = request.get('op')
        saving = op == 'save_verified_zeros'
        if op not in OPERATIONS or set(request) != ({'op', 'zeros'} if saving else {'op'}):
            raise ValueError('Invalid zero calibration request.')
        if op in ('capture_zeros', 'discard_zeros'):
            self.clear()
        if op == 'discard_zeros':
            return calibration
        verified, self.verified = self.verified, False
        validate(calibration)
        if saving:
            supplied = request['zeros']
            if (not verified or self.draft is None or type(supplied) is not list
                    or not all(type(x) is int for x in supplied) or supplied != self.draft):
                raise ValueError('Verify the current captured zeros before saving.')
        if op == 'verify_zeros' and self.draft is None and not calibration['calibrated']:
            raise ValueError('No saved zeros. Capture the mechanical zeros first.')
        positions = sample_positions(calibration, read)
        zeros = positions if op == 'capture_zeros' else self.draft
        if zeros is None:
            zeros = [calibration['joints'][name]['zero_count'] for name in rc.NAMES]
        passed = all(abs(count - zero) <= ZERO_TOLERANCE for count, zero in zip(positions, zeros))
        if op == 'capture_zeros' or saving:
            result = deepcopy(calibration)
            for name, zero in zip(rc.NAMES, zeros):
                result['joints'][name]['zero_count'] = zero
            validate(result)
        if saving:
            if not passed:
                raise ValueError('Joints moved after verification. Recheck mechanical zero.')
            if path.exists() and rc.load_cal(path) != calibration:
                raise ValueError('Saved calibration changed. Reload it before saving.')
            result.update(calibrated=True, note='I35 mechanical zeros captured and verified in the console.')
            save_config(path, result)
            self.clear()
            return result
        if op == 'capture_zeros':
            self.draft = positions.copy()
        elif self.draft is not None:
            self.verified = passed
        return dict(zeros=zeros.copy(), positions=positions, passed=passed, draft=self.draft is not None)
