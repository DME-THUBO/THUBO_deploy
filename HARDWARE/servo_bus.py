"""FEETECH STS (SMS_STS) half-duplex bus driver + a virtual bus for trying logikTHubo without a robot.

Packet: FF FF ID LEN INST PARAMS CHK, CHK = ~(ID + LEN + INST + PARAMS) & 0xFF, 2-byte values little endian,
position sign in bit 15. Addresses follow SMS_STS.h (id 5, dead zone 26 / 27, torque 40, acc 41, goal position 42, goal speed 46,
eeprom lock 55, present position 56, load 60, voltage 62, temperature 63). Checked against the SDK source and the
virtual bus below, not against a real servo.
"""
import time

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
ID, TORQUE, ACC, GOAL, SPEED, LOCK, PRESENT, LOAD, VOLT, TEMP = 5, 40, 41, 42, 46, 55, 56, 60, 62, 63
DEAD = 26                               # EEPROM, two bytes: dead zone clockwise, then counter-clockwise, in counts (0.088 deg); inside it the servo does not correct
DEAD_MAX = 16                           # the largest dead zone this program writes (1.4 deg)
BROADCAST = 0xFE
CENTER = 128                            # written to TORQUE: the servo takes where it is now as 2048 (it rewrites its position offset, address 31)
SIM_PORT = 'SIM (가상 서보)'


def packet(servo_id, inst, params=()):
    body = [servo_id, len(params) + 2, inst, *params]
    return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])


def le16(v):
    v = int(v); return [v & 0xFF, (v >> 8) & 0xFF]


def list_ports():
    try:
        import serial.tools.list_ports as lp
        return [p.device for p in lp.comports()] + [SIM_PORT]
    except Exception:
        return [SIM_PORT]


class FakeSerial:
    """12 virtual servos that answer the same packets; goal position is reached instantly while torque is on."""
    def __init__(self, echo=False):
        self.mem = {i: bytearray(80) for i in range(1, 13)}; self.out = b''; self.echo = echo; self.sync = True       # sync False: servos that do not know SYNC READ
        for i, m in self.mem.items():
            m[ID] = i; m[DEAD:DEAD + 2] = b'\x01\x01'; m[PRESENT:PRESENT + 2] = (2048 + 7 * i).to_bytes(2, 'little'); m[GOAL:GOAL + 2] = m[PRESENT:PRESENT + 2]; m[VOLT] = 120; m[TEMP] = 30
        self.log = []

    def reset_input_buffer(self):
        self.out = b''

    def write(self, data):
        d = bytes(data)
        if self.echo:
            self.out += d
        if d[:2] != b'\xff\xff' or (~sum(d[2:-1])) & 0xFF != d[-1]:
            return                                              # servos ignore a packet with a bad checksum
        sid, inst, p = d[2], d[4], d[5:-1]
        if inst == SYNC_WRITE:
            addr, n = p[0], p[1]
            for k in range(2, len(p), n + 1):
                self._store(p[k], addr, p[k + 1:k + 1 + n])
            self.log.append(('sync', addr, (len(p) - 2) // (n + 1))); return
        if inst == SYNC_READ:                               # every asked servo answers in turn with its own status packet
            for i in p[2:]:
                if i in self.mem and self.sync:
                    self.out += packet(i, 0, self.mem[i][p[0]:p[0] + p[1]])
            return
        if inst == WRITE and sid == BROADCAST:
            for i in list(self.mem):
                self._store(i, p[0], p[1:])
            return
        if sid not in self.mem:
            return
        if inst == WRITE:
            self.out += packet(sid, 0); self._store(sid, p[0], p[1:])
        elif inst == PING:
            self.out += packet(sid, 0)
        elif inst == READ:
            self.out += packet(sid, 0, self.mem[sid][p[0]:p[0] + p[1]])

    def _store(self, sid, addr, data):
        if sid not in self.mem:
            return
        m = self.mem[sid]; m[addr:addr + len(data)] = data
        if addr == TORQUE and data[0] == CENTER:            # middle position calibration
            m[PRESENT:PRESENT + 2] = (2048).to_bytes(2, 'little'); m[GOAL:GOAL + 2] = m[PRESENT:PRESENT + 2]; m[TORQUE] = 0
        if addr <= GOAL < addr + len(data) and m[TORQUE]:
            m[PRESENT:PRESENT + 2] = m[GOAL:GOAL + 2]
        if addr == ID and data[0] != sid:
            self.mem[data[0]] = self.mem.pop(sid)

    def read(self, n):
        r, self.out = self.out[:n], self.out[n:]; return r

    def close(self):
        pass


class Bus:
    def __init__(self, port, baud=1000000):
        if port == SIM_PORT:
            self.s = FakeSerial()
        else:
            import serial
            self.s = serial.Serial(port, baud, timeout=0.03)
        self.errors = 0; self.sent = b''; self.echo = False; self.detect_echo()

    def close(self):
        self.s.close()

    def detect_echo(self):
        """Some USB adapters return every byte they send. A packet with a wrong checksum is ignored by all servos,
        so if it comes back, it is the adapter's echo."""
        probe = packet(0xFD, PING)[:-1] + b'\x00'; self.s.reset_input_buffer(); self.s.write(probe)
        self.echo = self.s.read(len(probe)) == probe; self.s.reset_input_buffer(); return self.echo

    def _tx(self, pkt):
        self.s.reset_input_buffer(); self.sent = pkt; self.s.write(pkt)

    def _reply(self, n):
        r = self.s.read(n)
        if self.echo:                                          # the adapter's echo of our own packet comes first
            r = (r + self.s.read(len(self.sent)))[len(self.sent):]
        if len(r) < n or r[:2] != b'\xff\xff' or (~sum(r[2:-1])) & 0xFF != r[-1]:
            self.errors += 1; raise IOError('서보 응답 없음 또는 체크섬 오류')
        return r

    def ping(self, sid):
        self._tx(packet(sid, PING))
        try:
            return self._reply(6)[2] == sid
        except IOError:
            self.errors -= 1; return False

    def read(self, sid, addr, n):
        self._tx(packet(sid, READ, [addr, n]))
        return self._reply(6 + n)[5:5 + n]

    def write(self, sid, addr, data):
        self._tx(packet(sid, WRITE, [addr, *data]))
        try:
            self._reply(6); return True
        except IOError:
            return False

    def sync_read(self, ids, addr, n, wait=None):
        """The same `n` bytes from several servos with one request (SYNC READ: the servos answer one after another).
        Returns one bytes object per id, None where no valid answer came. wait = longest time (s) to wait for all answers."""
        old = getattr(self.s, 'timeout', None)
        if wait is not None and old is not None and old != wait:
            self.s.timeout = wait
        try:
            self._tx(packet(BROADCAST, SYNC_READ, [addr, n, *ids])); size = 6 + n; r = self.s.read(len(ids) * size + (len(self.sent) if self.echo else 0))
        finally:
            if wait is not None and old is not None and old != wait:
                self.s.timeout = old
        if self.echo:
            r = r[len(self.sent):]
        out = {}; k = r.find(b'\xff\xff')
        while 0 <= k and k + size <= len(r):
            f = r[k:k + size]
            if f[3] == n + 2 and (~sum(f[2:-1])) & 0xFF == f[-1]:
                out[f[2]] = f[5:5 + n]; k = r.find(b'\xff\xff', k + size)
            else:
                k = r.find(b'\xff\xff', k + 1)
        self.errors += sum(i not in out for i in ids)
        return [out.get(i) for i in ids]

    def position(self, sid):
        v = int.from_bytes(self.read(sid, PRESENT, 2), 'little')
        return -(v & 0x7FFF) if v & 0x8000 else v

    def status(self, sid):
        """(voltage V, temperature C, load fraction -1..1)"""
        d = self.read(sid, LOAD, 4); load = int.from_bytes(d[:2], 'little')
        return d[2] / 10, d[3], (-(load & 0x3FF) if load & 0x400 else load & 0x3FF) / 1000

    def torque(self, ids, on):
        for i in ids:
            self.write(i, TORQUE, [1 if on else 0])

    def torque_off_all(self):
        """Broadcast (no reply expected): every servo on the bus goes limp, whatever its id."""
        for _ in range(2):
            self.s.write(packet(BROADCAST, WRITE, [TORQUE, 0])); time.sleep(0.002)

    def prepare(self, ids, speed=0):
        """Streaming mode: no acceleration ramp; the servo itself moves no faster than `speed` counts/s towards its goal
        (0 = no limit inside the servo). Kept in RAM: gone when the servo loses power."""
        for i in ids:
            self.write(i, ACC, [0]); self.write(i, SPEED, le16(speed))

    def dead_zone(self, sid):
        """(clockwise, counter-clockwise) dead zone of a servo, counts."""
        d = self.read(sid, DEAD, 2); return d[0], d[1]

    def set_dead_zone(self, sid, counts):
        """Dead zone of a servo, both directions, in counts: kept in its EEPROM, so it is written only where the servo has
        another value, and read back. True when something was written."""
        c = int(counts)
        if not 0 <= c <= DEAD_MAX:
            raise ValueError(f'불감대는 0~{DEAD_MAX}칸입니다.')
        if self.dead_zone(sid) == (c, c):
            return False
        self.write(sid, LOCK, [0]); self.write(sid, DEAD, [c, c]); time.sleep(0.02); self.write(sid, LOCK, [1]); time.sleep(0.01)
        if self.dead_zone(sid) != (c, c):
            raise IOError(f'ID {sid} 서보에 불감대를 썼지만 읽어 보니 다른 값입니다.')
        return True

    def gentle(self, sid, speed=600, acc=20):
        """Jog mode: the servo itself limits speed (counts/s) and acceleration."""
        self.write(sid, ACC, [acc]); self.write(sid, SPEED, le16(speed))

    def goal(self, sid, count):
        self.write(sid, GOAL, le16(count))

    def sync_goal(self, ids, counts):
        data = []
        for i, c in zip(ids, counts):
            data += [i, *le16(c)]
        self.s.write(packet(BROADCAST, SYNC_WRITE, [GOAL, 2, *data]))

    def center(self, sid):
        """Make the servo count its present position as 2048 (FEETECH "middle position calibration", kept in EEPROM), for a
        joint whose horn went on so that the joint's range would cross the 4095/0 seam. The servo's torque is switched off
        first and stays off; its goal is set to the new position so that it does not move when torque comes back.
        Returns (position before, position after)."""
        if not self.ping(sid):
            raise IOError(f'ID {sid} 서보가 응답하지 않습니다.')
        self.write(sid, TORQUE, [0]); time.sleep(0.02); before = self.position(sid)
        self.write(sid, LOCK, [0]); self.write(sid, TORQUE, [CENTER]); time.sleep(0.25); self.write(sid, TORQUE, [0]); self.write(sid, LOCK, [1]); time.sleep(0.05)
        after = self.position(sid); self.goal(sid, after); return before, after

    def set_id(self, old, new):
        """Change a servo id (stored in EEPROM). Connect only that servo, or make sure no other servo has `new`."""
        if not self.ping(old):
            raise IOError(f'ID {old} 서보가 응답하지 않습니다.')
        if new != old and self.ping(new):
            raise IOError(f'ID {new}은(는) 이미 버스에 있습니다.')
        self.write(old, LOCK, [0]); self.write(old, ID, [new]); time.sleep(0.05); self.write(new, LOCK, [1])
        if not self.ping(new):
            raise IOError('ID를 쓴 뒤 새 ID로 응답이 없습니다.')
