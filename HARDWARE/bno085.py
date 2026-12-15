"""BNO085 IMU over I2C (SHTP) for the THUBO pelvis: roll, pitch and angular rate in the pelvis frame.

Runs on the Orange Pi (Linux /dev/i2c-N, no extra packages). Protocol constants, report lengths and scales follow the
Adafruit CircuitPython BNO08x driver source; this file has only been run against the virtual sensor below (FakeBNO),
NOT against a real BNO085 yet.

  python3 bno085.py                 find the sensor, print its firmware id and live roll/pitch/gyro
  python3 bno085.py --mount         two-pose mounting calibration (writes imu_mount.json next to this file)
  python3 bno085.py --bus 5 --addr 0x4A --raw

Pelvis frame: +X forward, +Y left, +Z up. roll > 0 = left side up / leaning right, pitch > 0 = leaning forward
(same definition as thubo_walk.simulate, so the same feedback gains apply).
"""
import json, math, os, struct, sys, threading, time
from pathlib import Path

ADDRESSES = (0x4A, 0x4B)
CH_COMMAND, CH_EXE, CH_CONTROL, CH_INPUT, CH_WAKE, CH_GYRO_RV = range(6)
SET_FEATURE, FEATURE_RESPONSE, BASE_TIMESTAMP, TIMESTAMP_REBASE, ID_REQUEST, ID_RESPONSE, COMMAND_RESPONSE = 0xFD, 0xFC, 0xFB, 0xFA, 0xF9, 0xF8, 0xF1
ACCEL, GYRO, GAME_RV = 0x01, 0x02, 0x08
REPORT_LEN = {0x01: 10, 0x02: 10, 0x03: 10, 0x04: 10, 0x05: 14, 0x06: 10, 0x08: 12, 0x09: 14, 0xFA: 5, 0xFB: 5, 0xFC: 17, 0xF8: 16, 0xF1: 16}
MOUNT_PATH = Path(__file__).with_name('imu_mount.json')
IDENTITY = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]


def header(n, channel, seq, more=False):
    return struct.pack('<HBB', (n + 4) | (0x8000 if more else 0), channel, seq & 0xFF)


def feature_command(report, interval_us):
    return struct.pack('<BBBHIII', SET_FEATURE, report, 0, 0, int(interval_us), 0, 0)


def up_in_sensor(q):
    """World up (0,0,1) seen from the sensor, for q = (i, j, k, real) rotating sensor -> world: third row of R(q)."""
    x, y, z, w = q; return (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    n = math.sqrt(sum(v * v for v in a)); return tuple(v / n for v in a)


def mount_from_poses(up_level, up_forward):
    """Pelvis axes in sensor coordinates from two readings of 'up': robot upright and level, then leaning forward.
    Returns rows [X, Y, Z] (each a pelvis axis written in sensor coordinates) and the lean angle (deg)."""
    z = unit(up_level); u2 = unit(up_forward); ang = math.degrees(math.acos(max(-1., min(1., sum(a * b for a, b in zip(z, u2))))))
    if ang < 10:
        raise ValueError(f'두 자세의 차이가 {ang:.1f}° 뿐입니다. 앞으로 20~40° 숙인 뒤 다시 하세요.')
    y = unit(cross(u2, z)); x = cross(y, z)                 # leaning forward turns the body about +Y, which moves 'up' towards -X
    return [list(x), list(y), list(z)], ang


def load_mount(path=MOUNT_PATH):
    try:
        return json.loads(Path(path).read_text(encoding='utf8'))['pelvis_axes_in_sensor']
    except Exception:
        return None


def save_mount(rows, angle, path=MOUNT_PATH):
    Path(path).write_text(json.dumps(dict(pelvis_axes_in_sensor=rows, lean_angle_deg=round(angle, 1), saved=time.strftime('%Y-%m-%d %H:%M'),
                                          note='rows = pelvis +X (forward), +Y (left), +Z (up) written in BNO085 sensor coordinates'), indent=1), encoding='utf8')


class LinuxI2C:
    def __init__(self, bus, addr):
        import fcntl
        self.fd = os.open(f'/dev/i2c-{bus}', os.O_RDWR); self.bus, self.addr = bus, addr
        try:
            fcntl.ioctl(self.fd, 0x0703, addr)              # I2C_SLAVE
        except OSError:
            os.close(self.fd); raise

    def read(self, n):
        return os.read(self.fd, n)

    def write(self, data):
        os.write(self.fd, bytes(data))

    def close(self):
        os.close(self.fd)


def find(bus=None, addr=None):
    """Open the first bus/address where something answers a 4-byte read. Returns a LinuxI2C or raises."""
    buses = [bus] if bus is not None else sorted(int(p.name.split('-')[1]) for p in Path('/dev').glob('i2c-*'))
    tried = []
    for b in buses:
        for a in ([addr] if addr else ADDRESSES):
            dev = None
            try:
                dev = LinuxI2C(b, a); dev.read(4); return dev
            except OSError as e:
                tried.append(f'i2c-{b} 0x{a:02X}: {e.strerror or e}')
                if dev:                                      # a bus without the sensor: its file must not stay open (2026-12-15: the search
                    dev.close()                              # that repeats every 3 s used up all 1024 files and the program died)
    raise IOError('BNO085가 응답하지 않습니다 (I2C 주소 0x4A/0x4B).\n배선(3.3 V, GND, SDA, SCL)과 I2C 활성화(orangepi-config → overlays → i2c5-m3)를 확인하세요.\n' + '\n'.join(tried[-8:]))


class FakeBNO:
    """Virtual BNO085 on a virtual I2C bus: speaks the same SHTP packets, so the driver below can be tried without hardware.
    feed(q, gyro) queues what the real sensor would report for that attitude (q = i, j, k, real; sensor -> world)."""
    def __init__(self):
        self.out = []; self.rest = None; self.seq = [0] * 6; self.features = {}; self.lock = threading.Lock(); self.n = 0; self.writes = []; self.deaf_s = 0.; self.deaf = 0.; self._reset()      # deaf_s: after a restart, commands are lost for this long (as on the real sensor)

    def _queue(self, channel, data):
        self.out.append(header(len(data), channel, self.seq[channel]) + bytes(data)); self.seq[channel] += 1
        if len(self.out) > 60:
            del self.out[:len(self.out) - 60]               # the sensor's FIFO is finite too

    def _reset(self):
        self.features.clear(); self.out.clear(); self.rest = None; self.deaf = time.monotonic() + self.deaf_s
        self._queue(CH_COMMAND, bytes(range(80))); self._queue(CH_EXE, [1]); self._queue(CH_CONTROL, [COMMAND_RESPONSE, 0, 0x84] + [0] * 13)

    def write(self, data):
        d = bytes(data); n, ch, _ = struct.unpack_from('<HBB', d); p = d[4:n]; self.writes.append((ch, p))
        with self.lock:
            if ch == CH_EXE and p[:1] == b'\x01':
                self._reset()
            elif ch == CH_CONTROL and p[0] == ID_REQUEST:
                self._queue(CH_CONTROL, struct.pack('<BBBBIIHH', ID_RESPONSE, 1, 3, 2, 10003608, 370, 7, 0))
            elif ch == CH_CONTROL and p[0] == SET_FEATURE and time.monotonic() >= self.deaf:
                self.features[p[1]] = struct.unpack_from('<I', p, 5)[0]; self._queue(CH_CONTROL, bytes([FEATURE_RESPONSE]) + p[1:])

    def read(self, n):
        with self.lock:
            if self.rest is not None:                       # the host read only part of a packet: the rest follows under a continuation header
                d = header(len(self.rest[1]), self.rest[0], self.rest[2], more=True) + self.rest[1]
                self.rest = (self.rest[0], d[n:], self.rest[2]) if n < len(d) else None
                return d[:n].ljust(n, b'\0')
            if not self.out:
                return bytes(n)
            d = self.out.pop(0)
            if n < len(d):
                self.rest = (d[2], d[n:], d[3])
            return d[:n].ljust(n, b'\0')

    def feed(self, q, gyro):
        qs = struct.pack('<4h', *[int(round(max(-1., min(1., v)) * 16384)) for v in q]); gs = struct.pack('<3h', *[int(round(max(-63., min(63., v)) * 512)) for v in gyro])
        base = bytes([BASE_TIMESTAMP, 0, 0, 0, 0]); self.n += 1
        with self.lock:
            a = bytes([GAME_RV, self.n & 0xFF, 2, 0]) + qs if GAME_RV in self.features else b''; b = bytes([GYRO, self.n & 0xFF, 3, 0]) + gs if GYRO in self.features else b''
            if self.n % 7 == 0 and a and b:
                self._queue(CH_INPUT, base + b + a)         # sometimes both reports arrive batched in one packet
            else:
                for r in (b, a):
                    if r:
                        self._queue(CH_INPUT, base + r)

    def close(self):
        pass


WAKE, SILENT, STALE = .3, .5, .3            # s: wait after a sensor restart before switching the reports on; no data for this long = switch them on again; older attitude = no measurement


class BNO085:
    """Reads game rotation vector + calibrated gyro at `rate_hz` in a background thread. sample() never blocks."""
    auto = True                                             # right-handed sensor frame: level + one forward lean fix the mounting (robot_core.Hardware.nod)
    mount_path = MOUNT_PATH
    def __init__(self, dev, rate_hz=100, mount=None, log=print):
        self.dev = dev; self.rate = rate_hz; self.log = log; self.mount = mount; self.seq = [0] * 6; self.id = None; self.enabled = set()
        self.q = None; self.g = None; self.tq = 0.; self.tg = 0.; self.nq = 0; self.ng = 0; self.resets = 0; self.errors = 0; self.need = False
        self.stop = threading.Event(); self.thread = None; self.lock = threading.Lock(); self.up1 = None; self.cause = 0; self.booted = False; self.lost = False

    # ---- SHTP ----
    def _send(self, channel, data):
        self.dev.write(header(len(data), channel, self.seq[channel]) + bytes(data)); self.seq[channel] = (self.seq[channel] + 1) & 0xFF

    def _packet(self):
        """One packet as (channel, payload), or None when the sensor has nothing to say."""
        h = self.dev.read(4); n = struct.unpack_from('<H', h)[0] & 0x7FFF
        if n <= 4 or n == 0x7FFF or h[2] > 5:
            return None
        d = self.dev.read(n)                                # the sensor repeats the header in front of the data
        if len(d) < n:
            return None
        return d[2], d[4:n]

    def _handle(self, channel, p):
        now = time.monotonic()
        if channel in (CH_INPUT, CH_WAKE):
            i = 0
            while i < len(p):
                n = REPORT_LEN.get(p[i])
                if n is None or i + n > len(p):
                    break
                if p[i] == GAME_RV:
                    q = [v / 16384 for v in struct.unpack_from('<4h', p, i + 4)]; s = math.sqrt(sum(v * v for v in q))
                    if s > .5:
                        with self.lock:
                            self.q = [v / s for v in q]; self.tq = now; self.nq += 1
                elif p[i] == GYRO:
                    with self.lock:
                        self.g = [v / 512 for v in struct.unpack_from('<3h', p, i + 4)]; self.tg = now; self.ng += 1
                i += n
        elif channel == CH_CONTROL and p:
            if p[0] == ID_RESPONSE and len(p) >= 14:
                self.cause = self.cause or p[1]              # why the sensor last restarted (first id record): 1 power on, 3 watchdog, 4 reset pin
                self.id = dict(part=struct.unpack_from('<I', p, 4)[0], version=f'{p[2]}.{p[3]}.{struct.unpack_from("<H", p, 12)[0]}', build=struct.unpack_from('<I', p, 8)[0])
            elif p[0] == FEATURE_RESPONSE and len(p) >= 9:
                self.enabled.add(p[1])
        elif channel == CH_EXE and p[:1] == b'\x01':
            self.resets += 1; self.need = True; self.booted = True      # the sensor restarted (power dip, watchdog): its reports must be switched on again

    def _pump(self, seconds, until=None):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                pkt = self._packet()
            except OSError:
                self.errors += 1; pkt = None
            if pkt is None:
                time.sleep(.002)
            else:
                self._handle(*pkt)
            if until and until():
                return True
        return bool(until and until())

    def _enable(self):
        self.enabled.clear(); us = 1e6 / self.rate
        for r in (GAME_RV, GYRO):
            self._send(CH_CONTROL, feature_command(r, us))
        self.need = False

    def start(self):
        """Reset the sensor, read its id, switch the two reports on and start the reader thread."""
        for attempt in range(3):
            try:
                self._send(CH_EXE, [1]); self._pump(.6); self.id = None; self._send(CH_CONTROL, [ID_REQUEST, 0])
                if self._pump(1.5, lambda: self.id is not None):
                    break
            except OSError:
                time.sleep(.3)
        else:
            raise IOError('BNO085에서 제품 ID 응답이 없습니다. 배선과 PS0/PS1(둘 다 GND = I2C 모드)을 확인하세요.')
        resets = self.resets
        for attempt in range(3):                             # a command sent while the sensor is still busy is lost without an error
            self._enable()
            if self._pump(1.5, lambda: self.nq > 0 and self.ng > 0):
                break
        else:
            why = {1: '전원 켜짐', 2: '내부 리셋', 3: '워치독(내부 멈춤)', 4: '리셋 핀'}.get(self.cause, str(self.cause))
            if not self.enabled and not self.booted:         # answers its id but neither restarts nor switches a report on: seen on the real sensor 2026-12-15
                raise IOError(f'BNO085가 응답은 하지만 리셋·보고 켜기 명령을 무시합니다 (센서 내부 오류 상태, 마지막 재시작 원인: {why}).\n'
                              '센서 전원(VIN 선)을 뺐다가 다시 꽂으세요. 다시 잡히면 자동으로 연결됩니다. 반복되면 전원선·GND 접촉을 확인하세요.')
            raise IOError(f'BNO085가 자세·자이로 보고를 보내지 않습니다 (켜진 보고: {sorted(self.enabled)}, 마지막 재시작 원인: {why}).')
        self.resets -= resets; self.stop.clear(); self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start(); return self

    def _run(self):
        """Reader thread. It also keeps the sensor alive: after a restart of the sensor (power dip when the servos pull
        current, watchdog) the reports are switched on again, and that is repeated until data really flows - a command sent
        while the sensor is still starting is lost without an error (2026-12-15: the robot stood blind for minutes)."""
        wake = 0.; tries = 0; ask = False; WHY = {1: '전원이 순간 끊겼다가 켜짐 (VIN·GND 배선, 서보 전류로 인한 전압 강하)', 2: '내부 리셋', 3: '워치독(센서 내부 멈춤)', 4: '리셋 핀'}
        while not self.stop.is_set():
            try:
                pkt = self._packet()
                if pkt is None:
                    time.sleep(.002)
                else:
                    self._handle(*pkt)
                now = time.monotonic(); silent = now - min(self.tq, self.tg)
                if self.need:
                    self.need = False; self.log('IMU가 재시작되었습니다: 보고를 다시 켭니다.'); wake = now + WAKE; tries = 0; ask = True
                elif not wake and silent > SILENT:
                    self.log('IMU 데이터가 끊겼습니다: 보고를 다시 켭니다.'); wake = now; tries = 0
                if wake and now >= wake:
                    if silent < .1:
                        self.log('IMU 데이터가 다시 들어옵니다.'); wake = 0.; self.lost = False
                        if ask:
                            self.cause = 0; self._send(CH_CONTROL, [ID_REQUEST, 0])      # the id record says why the sensor restarted
                    else:
                        tries += 1; self.lost = True
                        if tries == 6:
                            self.log('IMU가 계속 응답하지 않습니다: 센서 전원(VIN)·GND 배선을 확인하세요. 계속 다시 시도합니다.')
                        if tries % 5 == 0:
                            self._send(CH_EXE, [1]); wake = now + 1.0          # still nothing: restart the sensor itself, then switch the reports on again
                        else:
                            self._enable(); wake = now + .5
                if ask and not wake and self.cause:
                    ask = False; self.log(f'IMU 재시작 원인: {WHY.get(self.cause, self.cause)}.')
            except OSError:
                self.errors += 1; time.sleep(.01)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=.5)
        try:
            self.dev.close()
        except Exception:
            pass

    # ---- readings ----
    def up(self):
        """'Up' in sensor coordinates from the latest attitude, None when there is none or it is old (a frozen value must
        never pass for a measurement: on 2026-12-15 a zero trim was taken from a sensor that had stopped)."""
        with self.lock:
            return up_in_sensor(self.q) if self.q and time.monotonic() - self.tq < STALE else None

    def sample(self):
        """dict(roll, pitch, tilt, gx, gy, gz in rad and rad/s, age s, ok). ok is False when the data is older than 0.1 s or the mounting is not calibrated."""
        with self.lock:
            q, g, age = self.q, self.g, time.monotonic() - min(self.tq, self.tg)
        if q is None or g is None:
            return None
        M = self.mount or IDENTITY; u = up_in_sensor(q)
        up = [sum(a * b for a, b in zip(M[i], u)) for i in range(3)]; w = [sum(a * b for a, b in zip(M[i], g)) for i in range(3)]
        x, y, z, r = q; f = M[0]                              # heading = where pelvis +X points in the sensor's own (gyro-integrated, no compass) world frame
        yaw = math.atan2(2 * (x * y + z * r) * f[0] + (1 - 2 * (x * x + z * z)) * f[1] + 2 * (y * z - x * r) * f[2],
                         (1 - 2 * (y * y + z * z)) * f[0] + 2 * (x * y - z * r) * f[1] + 2 * (x * z + y * r) * f[2])
        return dict(roll=math.atan2(up[1], up[2]), pitch=math.asin(max(-1., min(1., -up[0]))), tilt=math.acos(max(-1., min(1., up[2]))), yaw=yaw,
                    gx=w[0], gy=w[1], gz=w[2], age=age, ok=bool(self.mount) and age < .1)

    def mean_up(self, seconds=.5):
        acc = [0., 0., 0.]; n = 0; t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            u = self.up()
            if u:
                acc = [a + b for a, b in zip(acc, u)]; n += 1
            time.sleep(.01)
        if not n:
            raise IOError('IMU 자세 데이터가 없습니다.')
        return unit(acc)

    def set_mount(self, rows, angle):
        """Mounting found by the robot itself (rows = pelvis X, Y, Z in sensor coordinates): use it now and keep it for the next start."""
        self.mount = [[float(v) for v in r] for r in rows]
        try:
            save_mount(self.mount, angle, self.mount_path)
        except OSError:
            pass

    def mount_step(self, step, path=MOUNT_PATH):
        """step 1: robot upright and level. step 2: leaning forward 20-40 deg. Returns a message; step 2 saves the mounting."""
        if step == 1:
            self.up1 = self.mean_up(); return '수평 자세를 기록했습니다.'
        if self.up1 is None:
            raise ValueError('먼저 수평 자세를 기록하세요.')
        rows, ang = mount_from_poses(self.up1, self.mean_up()); self.mount = rows; self.up1 = None; save_mount(rows, ang, path)
        return f'IMU 장착 방향을 저장했습니다 (숙인 각도 {ang:.0f}°).'

    def rates(self, seconds=1.0):
        a, b = self.nq, self.ng; time.sleep(seconds); return (self.nq - a) / seconds, (self.ng - b) / seconds


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--bus', type=int); ap.add_argument('--addr', type=lambda s: int(s, 0)); ap.add_argument('--rate', type=int, default=100)
    ap.add_argument('--mount', action='store_true'); ap.add_argument('--raw', action='store_true'); a = ap.parse_args()
    dev = find(a.bus, a.addr); print(f'I2C: /dev/i2c-{dev.bus} 주소 0x{dev.addr:02X}')
    imu = BNO085(dev, a.rate, load_mount()).start(); print('BNO085 펌웨어', imu.id, '| 보고 주기(자세, 자이로) Hz:', imu.rates())
    if a.mount:
        input('로봇(골반)을 똑바로 세워 수평으로 잡고 Enter: '); print(imu.mount_step(1))
        input('그대로 앞으로 20~40° 숙이고 Enter: '); print(imu.mount_step(2))
    if not imu.mount:
        print('장착 방향이 아직 없습니다: python3 bno085.py --mount 를 먼저 하세요 (아래 각도는 센서 기준).')
    try:
        while True:
            s = imu.sample(); d = math.degrees
            if a.raw:
                print('q', [round(v, 4) for v in imu.q], 'gyro', [round(v, 3) for v in imu.g])
            elif s:
                print(f'roll {d(s["roll"]):+6.1f}°  pitch {d(s["pitch"]):+6.1f}°  (앞으로 숙이면 pitch +, 오른쪽으로 기울면 roll +)   gyro x {s["gx"]:+5.2f} y {s["gy"]:+5.2f} z {s["gz"]:+5.2f} rad/s   '
                      f'지연 {1000 * s["age"]:.0f} ms  재시작 {imu.resets}  오류 {imu.errors}')
            time.sleep(.2)
    except KeyboardInterrupt:
        imu.close()


if __name__ == '__main__':
    main()
