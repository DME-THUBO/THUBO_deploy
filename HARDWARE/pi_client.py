"""PC side of the Orange Pi link: the same interface as robot_core.Hardware, but every action is a request to
thubo_pi.py on the robot (JSON lines over TCP). The 100 Hz loop, the IMU feedback and the fall protection run on the Pi."""
import base64, io, json, re, socket, subprocess, threading, time, zlib
from pathlib import Path
import numpy as np
import robot_core as rc

TCP_PORT = 8765
PI_PORT = 'Orange Pi (네트워크)'
SSH_USER = 'orangepi'
ROOT = Path(__file__).resolve().parents[1]            # the project folder: thubo_pi.py and HARDWARE/ are sent from here
QUIET = dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
SSH = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', '-o', 'StrictHostKeyChecking=accept-new']      # key login only: never asks for a password


def port_open(host, port, timeout=1.5):
    """True when the real service answers on host:port. A bare TCP connect is not enough: a VPN / proxy adapter on the PC
    may accept connections for addresses where nothing exists, so SSH must send its banner and thubo_pi must answer."""
    if port == TCP_PORT:
        return hello(host, timeout) is not None
    try:
        with socket.create_connection((host, port), timeout=timeout) as c:
            c.settimeout(timeout); return c.recv(4) == b'SSH-' if port == 22 else True
    except OSError:
        return False


def arp_table():
    """{ip: mac} of the machines this PC has talked to on its networks."""
    try:
        out = subprocess.run(['arp', '-a'], capture_output=True, text=True, timeout=5, **QUIET).stdout
    except Exception:
        return {}
    return {m.group(1): m.group(2).lower().replace(':', '-') for m in re.finditer(r'(\d+\.\d+\.\d+\.\d+)\s+([0-9a-fA-F]{2}(?:[-:][0-9a-fA-F]{2}){5})', out)}


def local_nets():
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    return sorted({ip.rsplit('.', 1)[0] for ip in ips if not ip.startswith(('127.', '169.254.', '198.18.'))})


def sweep(port, timeout=1.2):
    """Addresses on this PC's /24 networks that accept a connection on `port` (also fills the ARP table)."""
    hits = []; lock = threading.Lock()
    def one(ip):
        if port_open(ip, port, timeout):
            with lock:
                hits.append(ip)
    ts = [threading.Thread(target=one, args=(f'{net}.{k}',), daemon=True) for net in local_nets() for k in range(1, 255)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout + 1)
    return sorted(hits)


def locate(addr='', mac=''):
    """Find the Orange Pi: the saved address if it still answers, else the saved network card (MAC) at its new address,
    else any machine on the local network that runs thubo_pi. Returns an address or ''."""
    host = addr.partition(':')[0]
    if host and (port_open(host, TCP_PORT) or port_open(host, 22)):
        return host
    running = sweep(TCP_PORT)
    if mac:
        for ip, m in arp_table().items():
            if m == mac.lower() and (ip in running or port_open(ip, 22)):
                return ip
        sweep(22)                                           # machines that were silent so far show up in the ARP table after this
        for ip, m in arp_table().items():
            if m == mac.lower():
                return ip
    if len(running) == 1:
        return running[0]
    for ip in sweep(22):                                    # not running anywhere: the machine that lets this PC in by key and holds the robot program
        try:
            if ssh(ip, 'test -d ~/thubo', timeout=10)[0] == 0:
                return ip
        except Exception:
            pass
    return ''


def ssh(host, command, timeout=25):
    r = subprocess.run(['ssh', *SSH, f'{SSH_USER}@{host}', command], capture_output=True, text=True, encoding='utf8', errors='replace', timeout=timeout, **QUIET)
    return r.returncode, (r.stdout + r.stderr).strip()


def hello(host, timeout=3.0):
    """What thubo_pi on `host` says about itself and the robot, or None when it is not running."""
    try:
        with socket.create_connection((host, TCP_PORT), timeout=timeout) as s:
            s.settimeout(timeout); f = s.makefile('rwb'); f.write(b'{"op": "hello"}\n'); f.flush(); r = json.loads(f.readline())
            return r if r.get('name') == 'thubo_pi' else None
    except (OSError, ValueError):
        return None


def prepare(host, log=lambda m: None):
    """Make sure the Orange Pi runs the same robot program as this PC: send the files and (re)start it over SSH when it
    is missing or older. A running program that holds the robot's torque is never restarted."""
    want = rc.code_hash(ROOT); h = hello(host)
    if h is None and ssh(host, "pgrep -f '[p]ython3 -u thubo_pi.py'")[0] == 0:
        time.sleep(1.0); h = hello(host)                     # it runs: perhaps it was just busy
        if h and h.get('code') == want:
            return '실행 중'
    if h is None and ssh(host, "pgrep -f '[p]ython3 -u thubo_pi.py'")[0] == 0:
        raise RuntimeError('Orange Pi의 실행부가 응답하지 않습니다: 다른 조작 프로그램(다른 PC나 다른 logikTHubo 창)이 연결 중일 수 있습니다.\n그쪽 연결을 끊은 뒤 다시 하세요.')
    if h and h.get('code') == want:
        return '실행 중'
    if h and (h.get('st') or {}).get('torque_on'):
        return 'Orange Pi의 실행부가 이 PC와 다른 판이지만 로봇의 토크가 켜져 있어 그대로 둡니다 (비상정지 후 다시 연결하면 갱신).'
    log('Orange Pi에 실행 파일을 보내고 실행부를 시작합니다…')
    code, out = ssh(host, 'mkdir -p ~/thubo/HARDWARE && python3 -c "import numpy, serial"')
    if code == 255:
        raise RuntimeError(f'Orange Pi({host})에 SSH 키로 접속할 수 없습니다.\n(이 PC의 키를 Orange Pi에 한 번 등록해야 합니다.)\n\n{out[-300:]}')
    if code:
        raise RuntimeError(f'Orange Pi에 numpy / pyserial이 없습니다. Orange Pi에서 한 번 실행하세요:\nsudo apt install -y python3-numpy python3-serial\n\n{out[-300:]}')
    for sub in ('', 'HARDWARE/'):
        files = [str(ROOT / f) for f in rc.PI_FILES if (f.startswith('HARDWARE/') if sub else '/' not in f)]
        r = subprocess.run(['scp', '-q', *SSH, *files, f'{SSH_USER}@{host}:thubo/{sub}'], capture_output=True, text=True, encoding='utf8', errors='replace', timeout=60, **QUIET)
        if r.returncode:
            raise RuntimeError(f'Orange Pi로 파일을 보내지 못했습니다.\n\n{r.stderr[-300:]}')
    ssh(host, "pkill -f '[p]ython3 -u thubo_pi.py'; sleep 0.5")       # its own call: a command line that also held the start command would match the pattern and kill itself
    ssh(host, 'cd ~/thubo && (nohup python3 -u thubo_pi.py > thubo_pi.log 2>&1 &) ; sleep 0.3')
    t0 = time.time()
    while time.time() - t0 < 15:
        h = hello(host, 2.0)
        if h:
            if h.get('code') != want:
                raise RuntimeError('Orange Pi의 실행부가 갱신되지 않았습니다 (다른 사용자가 실행 중일 수 있습니다).')
            return '새로 시작함'
        time.sleep(.5)
    code, out = ssh(host, 'tail -5 ~/thubo/thubo_pi.log')
    raise RuntimeError(f'Orange Pi에서 실행부가 시작되지 않았습니다.\n\n{out[-400:]}')


class RemoteBus:
    """The servo bus behind the Orange Pi, for the zero-setting window: the calls of servo_bus.Bus it uses, one request each."""
    def __init__(self, hw):
        self.hw = hw

    def _do(self, m, *a):
        return self.hw.call('bus', m=m, a=list(a)).get('v')

    def scan(self):
        return [int(i) for i in self._do('scan')]

    def ping(self, sid):
        return bool(self._do('ping', int(sid)))

    def position(self, sid):
        return int(self._do('position', int(sid)))

    def positions(self, ids):
        return self._do('positions', *[int(i) for i in ids])

    def gentle(self, sid):
        self._do('gentle', int(sid))

    def goal(self, sid, count):
        self._do('goal', int(sid), int(count))

    def write(self, sid, addr, data):
        self._do('write', int(sid), int(addr), [int(v) for v in data])

    def torque_off_all(self):
        self._do('torque_off_all')

    def set_id(self, old, new):
        self._do('set_id', int(old), int(new))

    def center(self, sid):
        v = self._do('center', int(sid))
        if not v:
            raise RuntimeError('Orange Pi의 프로그램이 예전 것입니다. 주 화면에서 연결을 끊었다가 다시 연결하세요.')
        return int(v[0]), int(v[1])


class RemoteHardware:
    def __init__(self, log, cal):
        self.log = log; self.cal = cal; self.f = None; self.sock = None; self.lock = threading.RLock(); self.st = {}; self.sent = set(); self.info = {}
        self._scale = np.full(12, .5); self.fb_on = True; self.gains = {}; self.servo_speed = rc.SERVO_SPEED; self.servo_dead = rc.SERVO_DEAD; self.token = None; self.mac = ''; self.servo_error = ''; self.addr = ''; self.errors = 0; self.quit = threading.Event(); self.stand_cmd = None

    # ---- link ----
    def call(self, op, **kw):
        with self.lock:
            if not self.f:
                raise RuntimeError('Orange Pi에 연결되어 있지 않습니다.')
            try:
                r = dict(op=op, **kw)
                if self.token:
                    r['token'] = self.token
                self.f.write(json.dumps(r).encode() + b'\n'); self.f.flush(); line = self.f.readline()
                if not line:
                    raise OSError('closed')
                out = json.loads(line)
            except (OSError, ValueError) as e:
                self.errors += 1; self.drop(); raise RuntimeError(f'Orange Pi와의 통신이 끊겼습니다 ({e}). 로봇은 지금 상태를 유지합니다.')
            st = out.get('st') or {}
            for m in st.pop('msgs', []):
                self.log(m)
            self.st = st
            if not out.get('ok'):
                raise RuntimeError(out.get('error', '알 수 없는 오류'))
            return out

    def drop(self):
        with self.lock:
            for x in (self.f, self.sock):
                try:
                    x and x.close()
                except OSError:
                    pass
            self.f = None; self.sock = None; self.st = {}; self.sent = set()

    def connect(self, addr, auto=True):
        """addr = host or host:port. Gets the robot program on the Pi ready (auto), sends this PC's calibration, then lets
        the Pi look for the servos. Returns (ids, volts)."""
        self.close(); host, _, port = addr.strip().partition(':'); self.addr = addr.strip()
        if auto and not port:
            note = prepare(host, self.log)
            if len(note) > 12:
                self.log(note)
        try:
            self.sock = socket.create_connection((host, int(port or TCP_PORT)), timeout=3.0)
        except OSError as e:
            self.sock = None; raise RuntimeError(f'Orange Pi({addr})에 연결할 수 없습니다.\nOrange Pi에서 thubo_pi.py가 실행 중인지, 같은 네트워크인지 확인하세요.\n\n{e}')
        self.sock.settimeout(8.0); self.f = self.sock.makefile('rwb'); self.mac = arp_table().get(host, self.mac)
        try:
            self.info = self.call('hello')
            if self.info.get('name') != 'thubo_pi':
                raise RuntimeError('상대가 thubo_pi가 아닙니다.')
            self.call('cal', cal=self.cal()); self.call('scale', v=self._scale.tolist()); self.call('fb', on=self.fb_on, gains=self.gains); self.call('servo', speed=self.servo_speed, dead=self.servo_dead)
            try:
                out = self.call('connect'); self.servo_error = ''
            except RuntimeError as e:                        # the link is fine but the Pi sees no servo board yet: stay connected for the IMU
                if not self.f:
                    raise
                self.servo_error = str(e); out = dict(found=[], volt=0.)
        except Exception:
            self.drop(); raise
        self.quit = threading.Event(); threading.Thread(target=self.poll, args=(self.quit,), daemon=True).start()
        return out['found'], out['volt']

    def poll(self, quit):
        while not quit.wait(.2):
            try:
                self.call('status')
            except RuntimeError as e:
                if not quit.is_set():
                    self.log(str(e))
                return

    def close(self):
        """Leave the link. The robot keeps doing what it does (standing stays standing)."""
        self.quit.set(); self.drop()

    # ---- the Hardware interface ----
    @property
    def bus(self):
        return self if self.f else None

    standing = property(lambda self: bool(self.st.get('standing')))
    busy = property(lambda self: bool(self.st.get('busy')))
    torque_on = property(lambda self: bool(self.st.get('torque_on')), lambda self, v: None)      # the Pi keeps this itself
    jobs = property(lambda self: [None] * int(self.st.get('jobs', 0)))

    def alive(self):
        return bool(self.st.get('alive'))

    def state(self):
        s = self.st; text = rc.state_text(self.bus, s.get('busy'), s.get('standing'), s.get('alive'), s.get('torque_on'), s.get('fell'))
        if self.bus and self.servo_error and not s.get('bus'):
            text = '연결됨 · 서보 보드 없음'
        return 'Orange Pi · ' + text if self.bus else text

    def health(self):
        return self.st.get('health', '') if self.bus else ''

    @property
    def load_scale(self):
        return self._scale

    @load_scale.setter
    def load_scale(self, v):
        self._scale = np.asarray(v, float) * np.ones(12)
        if self.f:
            try:
                self.call('scale', v=self._scale.tolist())
            except RuntimeError as e:
                self.log(str(e))

    def set_servo(self, speed, dead):
        """Speed limit inside the servos (counts/s, 0 = none) and their dead zone (counts): the Pi uses them at the next stand."""
        self.servo_speed = int(speed or 0); self.servo_dead = None if dead is None else int(dead)
        if self.f:
            try:
                self.call('servo', speed=self.servo_speed, dead=self.servo_dead)
            except RuntimeError as e:
                self.log(str(e))

    def set_fb(self, on, gains=None):
        self.fb_on = bool(on)
        if gains is not None:
            self.gains = dict(gains)
        if self.f:
            self.call('fb', on=self.fb_on, gains=self.gains)

    @property
    def imu(self):
        """What the Pi last said about its IMU: dict(ok, mount, roll, pitch) or None when it has none."""
        return self.st.get('imu') if self.f else None

    def imu_mount(self, step):
        return self.call('imu_mount', step=step)['text']

    def imu_auto(self):
        self.call('imu_auto')

    def imu_trim(self):
        self.call('imu_trim')

    trim_res = property(lambda self: self.st.get('trim') if self.f else None)

    def rezero(self):
        self.send_cal()                                      # the Pi glides to the new zeros when it stands

    def set_shift(self, counts, saved=False):
        self.call('shift', v=[float(c) for c in counts], cal=self.cal() if saved else None)

    def service_bus(self):
        if not self.f:
            raise RuntimeError('Orange Pi에 연결되어 있지 않습니다. 주 화면에서 "연결"을 먼저 누르세요.')
        return RemoteBus(self)

    def send_cal(self):
        """The calibration saved on this PC goes to the Pi (it is also sent at every connect)."""
        self.call('cal', cal=self.cal())

    def stand(self, stand_ref, stand_cmd, ramp_s=3.0):
        self.stand_cmd = np.asarray(stand_cmd, float); self.call('stand', ref=np.asarray(stand_ref, float).tolist(), cmd=self.stand_cmd.tolist(), ramp=ramp_s)

    def set_stand(self, stand_ref, stand_cmd):
        self.stand_cmd = np.asarray(stand_cmd, float); self.call('set_stand', ref=np.asarray(stand_ref, float).tolist(), cmd=self.stand_cmd.tolist())

    def push(self, motion, name='motion'):
        key = f'{name}-{zlib.crc32(np.ascontiguousarray(motion["qcmd"]).tobytes()):08x}-{zlib.crc32(np.ascontiguousarray(motion["qref"]).tobytes()):08x}'
        try:
            if key not in self.sent or self.call('push', key=key, name=name).get('need'):
                buf = io.BytesIO(); np.savez_compressed(buf, **{k: motion[k] for k in ('t', 'qcmd', 'qref', 'wl')})
                self.call('push', key=key, name=name, data=base64.b64encode(buf.getvalue()).decode()); self.sent.add(key)
        except RuntimeError as e:
            self.log(str(e))

    def policy(self, path, cmd, seconds, scale=None):
        """Walk with the policy file `path` on the Pi (the file is sent once per connection)."""
        data = Path(path).read_bytes(); key = f'{Path(path).name}-{zlib.crc32(data):08x}'; kw = dict(key=key, cmd=[float(v) for v in cmd], seconds=float(seconds), scale=None if scale is None else float(scale))
        if key not in self.sent or self.call('policy', **kw).get('need'):
            self.call('policy', data=base64.b64encode(data).decode(), **kw); self.sent.add(key)

    def policy_cmd(self, cmd):
        self.call('policy_cmd', cmd=[float(v) for v in cmd])

    def policy_stop(self):
        if self.f:
            try:
                self.call('policy_stop')
            except RuntimeError as e:
                self.log(str(e))

    pol_info = property(lambda self: self.st.get('pol') if self.f else None)

    def clear(self):
        if self.f:
            try:
                self.call('clear')
            except RuntimeError as e:
                self.log(str(e))

    def emergency(self):
        if self.f:
            self.call('emergency')
