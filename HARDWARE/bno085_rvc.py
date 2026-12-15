"""BNO085 in UART-RVC mode on a USB-serial adapter of the PC: roll, pitch and their rates in the pelvis frame.

The FE-URT-2 servo board is only a USB <-> servo-bus converter (no microcontroller, no I2C), so the IMU gets its own
3.3 V USB-serial adapter and its own COM port. In RVC mode (PS0 = 3.3 V, PS1 = GND) the BNO085 sends 100 frames per
second at 115200 baud without being asked: yaw, pitch, roll in 0.01 deg and acceleration in mg. Only the sensor's TX
line is used.

  python bno085_rvc.py COM5            live roll / pitch
  python bno085_rvc.py COM5 --mount    three-pose mounting calibration (writes imu_mount_rvc.json)

Frame layout as documented for the BNO08x UART-RVC mode; run so far only against the virtual sensor below (FakeRVC),
NOT against a real BNO085. The three-pose calibration fits the mounting from measured poses, so a wrong guess about the
sensor's axis or sign conventions cannot turn the correction around.
"""
import math, struct, sys, threading, time
from pathlib import Path
from bno085 import unit, save_mount, load_mount as _load

BAUD = 115200
FRAME = 19
MOUNT_PATH = Path(__file__).with_name('imu_mount_rvc.json')
NONE = '없음'


def load_mount(path=MOUNT_PATH):
    return _load(path)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def up_from_angles(pitch, roll):
    """World up seen from the sensor for the yaw-pitch-roll (Z-Y-X) angles of the RVC frame, in rad."""
    return (-math.sin(pitch), math.cos(pitch) * math.sin(roll), math.cos(pitch) * math.cos(roll))


def mount_from_three(up_level, up_forward, up_right):
    """Pelvis axes in sensor coordinates from 'up' in three poses: level, leaning forward, leaning to the right.
    Returns rows [X forward, Y left, Z up] and the two lean angles in deg."""
    z = unit(up_level); f = unit(up_forward); r = unit(up_right)
    fp = [a - dot(f, z) * b for a, b in zip(f, z)]; af = math.degrees(math.asin(min(1., math.sqrt(dot(fp, fp)))))
    rp = [a - dot(r, z) * b for a, b in zip(r, z)]; ar = math.degrees(math.asin(min(1., math.sqrt(dot(rp, rp)))))
    if af < 10 or ar < 10:
        raise ValueError(f'기울인 각도가 너무 작습니다 (앞 {af:.0f}°, 오른쪽 {ar:.0f}°). 각각 20~40° 기울여 다시 하세요.')
    x = unit([-v for v in fp])                               # leaning forward moves 'up' towards the back of the pelvis
    if abs(dot(unit(rp), x)) > .5:
        raise ValueError('앞으로 숙인 자세와 오른쪽으로 기울인 자세가 구분되지 않습니다. 순서대로 다시 하세요.')
    y = unit([a - dot(rp, x) * b for a, b in zip(rp, x)])     # leaning right (left side up) moves 'up' towards the left side
    return [list(x), list(y), list(z)], (af, ar)


class FakeRVC:
    """Virtual BNO085 in RVC mode behind a virtual serial port. feed(R) queues the frame for the attitude R (3x3, sensor -> world)."""
    def __init__(self):
        self.buf = bytearray(); self.lock = threading.Lock(); self.n = 0; self.timeout = .05; self.garbage = b''

    @property
    def in_waiting(self):
        return len(self.buf)

    def feed(self, R, accel=None):
        yaw = math.atan2(R[1][0], R[0][0]); pitch = -math.asin(max(-1., min(1., R[2][0]))); roll = math.atan2(R[2][1], R[2][2])
        acc = accel if accel is not None else (1000 * R[2][0], 1000 * R[2][1], 1000 * R[2][2])
        body = struct.pack('<B6h3B', self.n & 0xFF, *[int(round(math.degrees(v) * 100)) for v in (yaw, pitch, roll)], *[int(round(v)) for v in acc], 0, 0, 0); self.n += 1
        with self.lock:
            self.buf += self.garbage + b'\xaa\xaa' + body + bytes([sum(body) & 0xFF]); self.garbage = b''
            if len(self.buf) > 4000:
                del self.buf[:-4000]

    def read(self, n):
        t0 = time.monotonic()
        while not self.buf and time.monotonic() - t0 < self.timeout:
            time.sleep(.002)
        with self.lock:
            d = bytes(self.buf[:n]); del self.buf[:n]
        return d

    def close(self):
        pass


class BNO085RVC:
    """Background reader of the RVC stream. sample() never blocks and has the same fields as bno085.BNO085.sample()."""
    def __init__(self, ser, mount=None, log=print):
        self.ser = ser; self.mount = mount; self.log = log; self.lock = threading.Lock(); self.stop = threading.Event(); self.thread = None
        self.u = None; self.acc = None; self.t = 0.; self.n = 0; self.errors = 0; self.rate = [0., 0.]; self.prev = None; self.poses = []; self.id = 'UART-RVC'

    def start(self, wait=1.5):
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start(); t0 = time.monotonic()
        while self.n < 20 and time.monotonic() - t0 < wait:
            time.sleep(.02)
        if self.n < 20:
            self.close(); raise IOError('이 포트에서 BNO085(RVC) 데이터가 오지 않습니다.\n· BNO085의 PS0(P0)을 3.3 V에, PS1(P1)은 GND(또는 비움)\n· 센서의 TX(보드에 따라 SDA/TX 표기) → USB-시리얼 어댑터의 RX\n'
                                        '· 전원 3.3 V와 GND, 115200 bps\n· 서보용 URT-2 포트가 아닌 IMU용 어댑터의 포트를 골랐는지 확인하세요.')
        return self

    def _run(self):
        buf = bytearray()
        while not self.stop.is_set():
            try:
                d = self.ser.read(max(getattr(self.ser, 'in_waiting', 1), 1))
            except Exception:
                self.errors += 1; time.sleep(.05); continue
            if not d:
                continue
            buf += d
            while True:
                i = buf.find(b'\xaa\xaa')
                if i < 0:
                    del buf[:-1]; break
                if len(buf) - i < FRAME:
                    del buf[:i]; break
                f = bytes(buf[i:i + FRAME])
                if sum(f[2:18]) & 0xFF != f[18]:
                    self.errors += 1; del buf[:i + 1]; continue
                del buf[:i + FRAME]; self._frame(f)

    def _frame(self, f):
        idx, yaw, pitch, roll, ax, ay, az = struct.unpack_from('<B6h', f, 2); now = time.monotonic()
        u = up_from_angles(math.radians(pitch / 100), math.radians(roll / 100)); M = self.mount
        with self.lock:
            if M:
                up = [dot(M[i], u) for i in range(3)]; a = (math.atan2(up[1], up[2]), math.asin(max(-1., min(1., -up[0]))))
                if self.prev and self.prev[2] is M:
                    dt = .01 * (((idx - self.prev[0] - 1) & 0xFF) + 1)          # the frame counter tells how many frames were lost
                    if dt < .1:
                        for k in range(2):
                            raw = (a[k] - self.prev[1][k] + math.pi) % (2 * math.pi) - math.pi; self.rate[k] += .5 * (raw / dt - self.rate[k])
                    else:
                        self.rate = [0., 0.]
                else:
                    self.rate = [0., 0.]
                self.prev = (idx, a, M)
            self.u = u; self.acc = (ax, ay, az); self.t = now; self.n += 1

    def close(self):
        self.stop.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=.5)
        try:
            self.ser.close()
        except Exception:
            pass

    def up(self):
        with self.lock:
            return self.u

    def sample(self):
        """dict(roll, pitch, tilt in rad, gx, gy in rad/s, gz = 0, age s, ok). ok is False without mounting calibration or when the data is older than 0.1 s."""
        with self.lock:
            u, age, M, g = self.u, time.monotonic() - self.t, self.mount, list(self.rate)
        if u is None:
            return None
        if not M:
            M = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]; g = [0., 0.]
        up = [dot(M[i], u) for i in range(3)]
        return dict(roll=math.atan2(up[1], up[2]), pitch=math.asin(max(-1., min(1., -up[0]))), tilt=math.acos(max(-1., min(1., up[2]))),
                    gx=g[0], gy=g[1], gz=0., age=age, ok=bool(self.mount) and age < .1)

    def mean_pose(self, seconds=.5):
        """Mean 'up' from the angles, and how far the accelerometer's idea of 'up' is from it (deg) - a check of the angle convention."""
        acc = [0., 0., 0.]; g = [0., 0., 0.]; n = 0; t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            with self.lock:
                u, a, fresh = self.u, self.acc, time.monotonic() - self.t < .1
            if u and fresh:
                acc = [x + y for x, y in zip(acc, u)]; g = [x + y for x, y in zip(g, a)]; n += 1
            time.sleep(.01)
        if not n:
            raise IOError('IMU 데이터가 없습니다. 연결을 확인하세요.')
        u = unit(acc); dev = None
        if dot(g, g) > 0:
            dev = math.degrees(math.acos(max(-1., min(1., dot(u, unit(g))))))
        return u, dev

    def rates(self, seconds=.5):
        a = self.n; time.sleep(seconds); return (self.n - a) / seconds

    def mount_step(self, step, path=MOUNT_PATH):
        """step 1 level, 2 leaning forward, 3 leaning right. Step 3 fits and saves the mounting. Returns a message."""
        if step == 1:
            self.poses = []
        if len(self.poses) != step - 1:
            raise ValueError('수평 자세부터 순서대로 기록하세요.')
        self.poses.append(self.mean_pose())
        if step < 3:
            return ('수평 자세', '앞으로 숙인 자세')[step - 1] + '를 기록했습니다.'
        ups = [p[0] for p in self.poses]; devs = [p[1] for p in self.poses if p[1] is not None]; self.poses = []
        rows, (af, ar) = mount_from_three(*ups)
        with self.lock:
            self.mount = rows
        save_mount(rows, af, path); note = ''
        if devs and max(devs) > 15:
            note = f' ※ 각도와 가속도계의 방향이 {max(devs):.0f}° 다릅니다: 보정을 켜기 전에 로봇을 손으로 기울여 화면의 IMU 각도가 맞는지 꼭 확인하세요.'
        return f'IMU 장착 방향을 저장했습니다 (앞 {af:.0f}°, 오른쪽 {ar:.0f}°).' + note


def open_port(port, mount=None, log=print):
    import serial
    try:
        ser = serial.Serial(port, BAUD, timeout=.05)
    except Exception as e:
        raise IOError(f'{port} 포트를 열 수 없습니다 (다른 프로그램이 쓰고 있는지 확인).\n\n{e}')
    return BNO085RVC(ser, mount, log).start()


def main():
    if len(sys.argv) < 2:
        print(__doc__); return
    imu = open_port(sys.argv[1], load_mount()); print(f'BNO085 RVC: 초당 {imu.rates():.0f} 프레임')
    if '--mount' in sys.argv:
        for k, text in enumerate(('골반을 똑바로 세워 수평으로 잡고', '그대로 앞으로 20~40° 숙이고', '다시 세운 뒤 로봇의 오른쪽으로 20~40° 기울이고'), 1):
            input(text + ' Enter: '); print(imu.mount_step(k))
    if not imu.mount:
        print('장착 보정 전입니다 (아래 각도는 센서 기준): python bno085_rvc.py COMx --mount')
    try:
        while True:
            s = imu.sample()
            print(f'앞뒤 {math.degrees(s["pitch"]):+6.1f}° (앞으로 숙이면 +)  좌우 {math.degrees(s["roll"]):+6.1f}° (오른쪽으로 기울면 +)  지연 {1000 * s["age"]:.0f} ms  오류 {imu.errors}')
            time.sleep(.2)
    except KeyboardInterrupt:
        imu.close()


if __name__ == '__main__':
    main()
