"""FEETECH STS half-duplex bus driver and virtual servos."""

import time

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
TORQUE, ACC, GOAL, SPEED, PRESENT, LOAD, VOLT, TEMP = 40, 41, 42, 46, 56, 60, 62, 63
BROADCAST = 0xFE
SIM_PORT = 'Virtual servos'


def packet(servo_id, inst, params=()):
    body = [servo_id, len(params) + 2, inst, *params]
    return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])


def le16(v):
    v = int(v); return [v & 0xFF, (v >> 8) & 0xFF]


class FakeSerial:
    """12 virtual servos that answer the same packets; goal position is reached instantly while torque is on."""
    def __init__(self, echo=False):
        self.mem = {i: bytearray(80) for i in range(1, 13)}; self.out = b''; self.echo = echo; self.sync = True       # sync False: servos that do not know SYNC READ
        for i, m in self.mem.items():
            m[PRESENT:PRESENT + 2] = (2048 + 7 * i).to_bytes(2, 'little'); m[GOAL:GOAL + 2] = m[PRESENT:PRESENT + 2]; m[VOLT] = 120; m[TEMP] = 30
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
        if addr <= GOAL < addr + len(data) and m[TORQUE]:
            m[PRESENT:PRESENT + 2] = m[GOAL:GOAL + 2]

    def read(self, n):
        r, self.out = self.out[:n], self.out[n:]; return r

    def close(self):
        pass


class Bus:
    def __init__(self, port, baud=1000000, exclusive=False):
        if port == SIM_PORT:
            self.s = FakeSerial()
        else:
            import serial
            options = dict(exclusive=True, write_timeout=.05) if exclusive else {}
            self.s = serial.Serial(port, baud, timeout=0.03, **options)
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
            self.errors += 1; raise IOError('Missing servo reply or invalid checksum.')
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

    def sync_goal(self, ids, counts):
        data = []
        for i, c in zip(ids, counts):
            data += [i, *le16(c)]
        self.s.write(packet(BROADCAST, SYNC_WRITE, [GOAL, 2, *data]))
