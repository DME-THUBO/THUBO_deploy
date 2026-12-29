"""FEETECH STS half-duplex bus driver and virtual servos."""

import time
import struct
import os
import threading
import select
from collections import Counter
from functools import wraps


def transaction(fn):
    @wraps(fn)
    def call(bus,*args,**kwargs):
        with bus.io_lock:
            return fn(bus,*args,**kwargs)
    return call

from functools import lru_cache

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
TORQUE, ACC, GOAL, SPEED, PRESENT, LOAD, VOLT, TEMP = 40, 41, 42, 46, 56, 60, 62, 63
BROADCAST = 0xFE
SIM_PORT = 'Virtual servos'


def packet(servo_id, inst, params=()):
    body = [servo_id, len(params) + 2, inst, *params]
    return bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF])


def le16(v):
    v = int(v); return [v & 0xFF, (v >> 8) & 0xFF]


@lru_cache(maxsize=8)
def _goal_layout(ids):
    if not ids or len(set(ids)) != len(ids) or any(not 1 <= i <= 253 for i in ids):
        raise ValueError('Invalid or duplicate servo IDs')
    frame = bytearray(packet(BROADCAST, SYNC_WRITE, [GOAL, 2] + [0] * (3 * len(ids))))
    frame[7:-1:3] = bytes(map(int, ids))
    return bytes(frame), struct.Struct('<' + 'H' * len(ids))


def goal_packet(ids, counts):
    if len(ids) != len(counts):
        raise ValueError('Missing servo targets')
    template, layout = _goal_layout(tuple(ids))
    values = counts.tolist() if hasattr(counts, 'tolist') else counts
    raw = layout.pack(*map(int, values))
    frame = bytearray(template)
    frame[8:-1:3], frame[9:-1:3] = raw[::2], raw[1::2]
    frame[-1] = (~sum(frame[2:-1])) & 255
    return bytes(frame)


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
        self.io_lock = threading.RLock()
        self.rx_stats = Counter()
        self.rx_buffers = (memoryview(bytearray(180)), memoryview(bytearray(180)))
        self.fd = None
        if port == SIM_PORT:
            self.s = FakeSerial()
        else:
            import serial
            options = dict(exclusive=True, write_timeout=.05) if exclusive else {}
            self.s = serial.Serial(port, baud, timeout=0.03, **options)
            if os.name=='posix' and not os.get_blocking(self.s.fileno()):
                self.fd = self.s.fileno()
        self.errors = 0; self.sent = b''; self.echo = False; self.detect_echo()

    @transaction
    def close(self):
        self.s.close()

    def detect_echo(self):
        """Some USB adapters return every byte they send. A packet with a wrong checksum is ignored by all servos,
        so if it comes back, it is the adapter's echo."""
        probe = packet(0xFD, PING)[:-1] + b'\x00'; self.s.reset_input_buffer(); self.s.write(probe)
        self.echo = self.s.read(len(probe)) == probe; self.s.reset_input_buffer(); return self.echo

    def _tx(self, pkt):
        self.s.reset_input_buffer()
        self.sent = pkt
        if self.s.write(pkt)!=len(pkt) and not isinstance(self.s,FakeSerial):
            raise IOError('Incomplete serial request')

    def burst(self,index,n,deadline):
        """Nonblocking POSIX read into a dedicated buffer for each group."""
        if self.fd is None:
            return self.s.read(n)
        slot=self.rx_buffers[index]
        if not 0<n<=len(slot):
            raise ValueError('Invalid response size')
        count=0
        while count<n:
            remaining=deadline-time.perf_counter_ns()
            if remaining<=0 or not select.select([self.fd],[],[],remaining/1e9)[0]:
                break
            try:
                got=os.readv(self.fd,[slot[count:n]])
            except BlockingIOError:
                continue
            if not got:
                raise OSError('Servo adapter disconnected')
            count+=got
        return slot[:count]

    def _reply(self, n):
        r = self.s.read(n)
        if self.echo:                                          # the adapter's echo of our own packet comes first
            r += self.s.read(len(self.sent))
            if not r.startswith(self.sent):
                raise IOError('Serial echo mismatch')
            r = r[len(self.sent):]
        if len(r) != n or r[2]!=self.sent[2] or r[3]!=n-4 or r[4] or r[:2] != b'\xff\xff' or (~sum(r[2:-1])) & 0xFF != r[-1]:
            self.errors += 1; raise IOError('Invalid servo reply, identity, status or checksum.')
        return r

    @transaction
    def ping(self, sid):
        self._tx(packet(sid, PING))
        try:
            return self._reply(6)[2] == sid
        except IOError:
            self.errors -= 1; return False

    @transaction
    def read(self, sid, addr, n):
        self._tx(packet(sid, READ, [addr, n]))
        return self._reply(6 + n)[5:5 + n]

    @transaction
    def write(self, sid, addr, data):
        self._tx(packet(sid, WRITE, [addr, *data]))
        try:
            self._reply(6); return True
        except IOError:
            return False

    @transaction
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
            if not r.startswith(self.sent):
                raise IOError('Serial echo mismatch')
            r = r[len(self.sent):]
        out = {}; k = r.find(b'\xff\xff')
        while 0 <= k and k + size <= len(r):
            f = r[k:k + size]
            if f[2] in ids and not f[4] and f[3] == n + 2 and (~sum(f[2:-1])) & 0xFF == f[-1]:
                out[f[2]] = None if f[2] in out else f[5:5 + n]; k = r.find(b'\xff\xff', k + size)
            else:
                k = r.find(b'\xff\xff', k + 1)
        self.errors += sum(out.get(i) is None for i in ids)
        return [out.get(i) for i in ids]

    def position(self, sid):
        v = int.from_bytes(self.read(sid, PRESENT, 2), 'little')
        return -(v & 0x7FFF) if v & 0x8000 else v

    def status(self, sid):
        """(voltage V, temperature C, load fraction -1..1)"""
        d = self.read(sid, LOAD, 4); load = int.from_bytes(d[:2], 'little')
        return d[2] / 10, d[3], (-(load & 0x3FF) if load & 0x400 else load & 0x3FF) / 1000

    @transaction
    def torque(self, ids, on):
        for i in ids:
            self.write(i, TORQUE, [1 if on else 0])

    @transaction
    def torque_off_all(self):
        """Broadcast (no reply expected): every servo on the bus goes limp, whatever its id."""
        for _ in range(2):
            self.s.write(packet(BROADCAST, WRITE, [TORQUE, 0])); time.sleep(0.002)

    @transaction
    def prepare(self, ids, speed=0):
        """Streaming mode: no acceleration ramp; the servo itself moves no faster than `speed` counts/s towards its goal
        (0 = no limit inside the servo). Kept in RAM: gone when the servo loses power."""
        for i in ids:
            self.write(i, ACC, [0]); self.write(i, SPEED, le16(speed))

    @transaction
    def sync_goal(self, ids, counts):
        frame = goal_packet(ids, counts)
        written = self.s.write(frame)
        if written != len(frame) and not isinstance(self.s, FakeSerial):
            raise IOError(f'Incomplete servo command: {written}/{len(frame)} bytes')
