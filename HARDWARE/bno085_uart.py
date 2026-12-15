"""BNO085 over UART-SHTP (PS1 = 3.3 V, PS0 = GND; 3,000,000 baud) - the same reports as bno085.py, another wire.

On the Orange Pi 5: sensor SDA (= sensor TX) -> the board's UART RX pin, sensor SCL (= sensor RX) -> the board's UART TX
pin, VIN -> 3.3 V, GND -> GND. Framing as in the Adafruit CircuitPython BNO08x UART driver: 0x7E, protocol id 0x01, the
SHTP packet with 0x7E/0x7D escaped as 0x7D + (byte ^ 0x20), 0x7E; bytes to the sensor are sent one at a time.

  python3 bno085_uart.py                  look for the sensor on /dev/ttyS0, print firmware id and live roll/pitch
  python3 bno085_uart.py /dev/ttyS0 --mount
"""
import math, struct, sys, threading, time
import bno085
from bno085 import BNO085, FakeBNO, load_mount, header

BAUD = 3000000
PORTS = ('/dev/ttyS0',)
FLAG, ESC, SHTP = 0x7E, 0x7D, 0x01


def frame(packet):
    out = bytearray([FLAG, SHTP])
    for b in packet:
        if b in (FLAG, ESC):
            out += bytes([ESC, b ^ 0x20])
        else:
            out.append(b)
    out.append(FLAG); return bytes(out)


class FakeUart:
    """Virtual serial port in front of the virtual sensor (bno085.FakeBNO): frames what it says, unframes what it is told."""
    def __init__(self, fake=None):
        self.fake = fake or FakeBNO(); self.rx = bytearray(); self.tx = bytearray(); self.timeout = .01; self.noise = b''

    def feed(self, q, gyro):
        self.fake.feed(q, gyro)

    def _fill(self):
        with self.fake.lock:
            out, self.fake.out = self.fake.out, []
        for p in out:
            self.rx += self.noise + frame(p); self.noise = b''

    @property
    def in_waiting(self):
        self._fill(); return len(self.rx)

    def read(self, n=1):
        t0 = time.monotonic()
        while not self.in_waiting and time.monotonic() - t0 < self.timeout:
            time.sleep(.001)
        d = bytes(self.rx[:n]); del self.rx[:n]; return d

    def write(self, data):
        self.tx += data
        while self.tx.count(FLAG) >= 2:
            i = self.tx.index(FLAG); j = self.tx.index(FLAG, i + 1); body = bytes(self.tx[i + 1:j]); del self.tx[:j + 1]
            if len(body) > 1 and body[0] == SHTP:
                p = bytearray(); k = 1
                while k < len(body):
                    if body[k] == ESC:
                        k += 1; p.append(body[k] ^ 0x20)
                    else:
                        p.append(body[k])
                    k += 1
                self.fake.write(bytes(p))
        return len(data)

    def close(self):
        pass


class BNO085Uart(BNO085):
    """bno085.BNO085 with the two transport functions replaced; everything above the packets is shared."""
    def __init__(self, ser, rate_hz=100, mount=None, log=print):
        super().__init__(ser, rate_hz, mount, log); self.buf = bytearray(); self.wlock = threading.Lock(); self.bad = 0

    def _send(self, channel, data):
        f = frame(header(len(data), channel, self.seq[channel]) + bytes(data)); self.seq[channel] = (self.seq[channel] + 1) & 0xFF
        with self.wlock:
            for b in f:                                      # the sensor's UART wants a pause between bytes
                self.dev.write(bytes([b])); time.sleep(.001)

    def _packet(self):
        """One packet as (channel, payload), or None when no complete frame has arrived yet."""
        pkt = self._parse()
        if pkt is None:
            d = self.dev.read(max(getattr(self.dev, 'in_waiting', 0), 1))
            if d:
                self.buf += d; pkt = self._parse()
        return pkt

    def _parse(self):
        while True:
            i = self.buf.find(bytes([FLAG]))
            if i < 0:
                self.buf.clear(); return None
            j = self.buf.find(bytes([FLAG]), i + 1)
            if j < 0:
                del self.buf[:i]
                if len(self.buf) > 4096:
                    self.buf.clear()
                return None
            body = bytes(self.buf[i + 1:j])
            if not body:                                     # two flags in a row: the second one opens the next frame
                del self.buf[:j]; continue
            del self.buf[:j + 1]
            if body[0] != SHTP:
                self.bad += 1; continue
            p = bytearray(); k = 1
            while k < len(body):
                if body[k] == ESC and k + 1 < len(body):
                    k += 1; p.append(body[k] ^ 0x20)
                else:
                    p.append(body[k])
                k += 1
            if len(p) < 4:
                self.bad += 1; continue
            n = struct.unpack_from('<H', p)[0] & 0x7FFF
            if n < 4 or n > len(p) or p[2] > 5:
                self.bad += 1; continue
            return p[2], bytes(p[4:n])


def open_port(port, rate_hz=100, mount=None, log=print):
    import serial
    ser = serial.Serial(port, BAUD, timeout=.01); ser.reset_input_buffer()
    imu = BNO085Uart(ser, rate_hz, mount, log); imu.port = port
    try:
        return imu.start()
    except Exception as e:
        ser.close()
        raise IOError(f'{port}에서 BNO085(UART-SHTP)가 응답하지 않습니다.\n· 센서 P1(PS1)이 3.3 V에, P0(PS0)는 비움/GND 인지\n· 센서 SDA(TX) → 보드 RX, 센서 SCL(RX) → 보드 TX (반대로 꽂았으면 서로 바꾸기)\n'
                      f'· 모드 핀을 바꾼 뒤에는 센서 전원을 껐다 켜야 합니다.\n({e})')


def find(port=None, rate_hz=100, mount=None, log=print):
    err = None
    for p in ([port] if port else PORTS):
        try:
            return open_port(p, rate_hz, mount, log)
        except Exception as e:
            err = e
    raise err


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    imu = find(args[0] if args else None, mount=load_mount()); print(f'BNO085 UART {imu.port} 펌웨어 {imu.id} | 보고 주기(자세, 자이로) Hz: {imu.rates()}')
    if '--mount' in sys.argv:
        input('로봇(골반)을 똑바로 세워 수평으로 잡고 Enter: '); print(imu.mount_step(1))
        input('그대로 앞으로 20~40° 숙이고 Enter: '); print(imu.mount_step(2))
    if not imu.mount:
        print('장착 방향이 아직 없습니다 (아래 각도는 센서 기준).')
    try:
        while True:
            s = imu.sample(); d = math.degrees
            if s:
                print(f'roll {d(s["roll"]):+6.1f}°  pitch {d(s["pitch"]):+6.1f}°   gyro x {s["gx"]:+5.2f} y {s["gy"]:+5.2f} z {s["gz"]:+5.2f} rad/s   지연 {1000 * s["age"]:.0f} ms  재시작 {imu.resets}  깨진 프레임 {imu.bad}')
            time.sleep(.2)
    except KeyboardInterrupt:
        imu.close()


if __name__ == '__main__':
    main()
