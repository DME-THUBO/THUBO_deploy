"""thubo_pi: the robot-side program of THUBO for the Orange Pi 5.

It owns the servo bus (USB adapter) and the BNO085 IMU (I2C), streams the motion tables at 100 Hz with IMU trunk
feedback and switches the torque off when the robot falls. Motions are started either from logikTHubo on the PC
(port "Orange Pi (네트워크)") or from this terminal with --keys.

  python3 thubo_pi.py                      wait for logikTHubo on TCP port 8765
  python3 thubo_pi.py --keys --body I35    drive from the keyboard of this terminal (SSH is fine)
  python3 thubo_pi.py --sim                dry run without robot: virtual servos and a virtual, level IMU

Needs python3 (3.9+), numpy, pyserial. Written for and tried on a virtual servo bus and a virtual IMU only:
NOT yet run on a real Orange Pi, BNO085 or robot.
"""
import argparse, base64, io, json, socket, sys, threading, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'HARDWARE'))
import servo_bus as sb
import robot_core as rc
import bno085
import rl_policy
from HZW import robot as hzw_runtime

TCP_PORT = 8765
VERSION = 1
CODE = rc.code_hash(HERE)             # read once at start: what is running, even if the files are replaced later
MOTIONS = ['walk_forward', 'walk_slow_first_trial', 'turn_left', 'turn_right', 'step_in_place', 'walk_backward']
BODIES = {'I35': 'MOTION_I35_FOOT88'}
KEYS = {'\x1b[A': 'walk_forward', 'w': 'walk_slow_first_trial', '\x1b[D': 'turn_left', '\x1b[C': 'turn_right', ' ': 'step_in_place', '\x1b[B': 'walk_backward'}
KO = dict(walk_forward='전진', walk_slow_first_trial='저속 전진', turn_left='좌회전', turn_right='우회전', step_in_place='제자리 걸음', walk_backward='후진')


def load_local(body, width):
    d = HERE / BODIES[body] / f'w{width}'
    out = {}
    for name in MOTIONS:
        m = np.load(d / f'{name}.npz'); out[name] = dict(t=m['t'], qcmd=m['qcmd'], qref=m['qref'], wl=m['wl'])
    return out


def servo_port():
    """The USB servo adapter: /dev/ttyACM*, /dev/ttyUSB* or /dev/ttyCH343USB* (never the board's own console UARTs)."""
    ports = [p for p in sb.list_ports() if p != sb.SIM_PORT and any(k in p for k in ('ACM', 'USB', 'COM'))]
    if not ports:
        raise RuntimeError('USB 서보 어댑터를 찾지 못했습니다 (/dev/ttyACM*, /dev/ttyUSB*). 연결과 권한(dialout 그룹)을 확인하세요.')
    return ports[0]


class Robot:
    def __init__(self, port=None, imu=None, log_dir=None, cal_path=None):
        self.cal_path = Path(cal_path or rc.CAL_PATH); self.out = []; self.port = port; self.motions = {}; self.policies = {}; self.lock = threading.Lock()
        self.hw = rc.Hardware(self.say, log_dir or HERE / 'LOGS', cal=lambda: rc.load_cal(self.cal_path)); self.hw.imu = imu

    def say(self, text):
        print(text, flush=True); self.out.append(text); del self.out[:-30]

    def status(self):
        hw = self.hw; imu = hw.hzw_imu(); s = None
        if imu is not None:
            s = imu.sample()
        msgs, self.out = self.out, []
        return dict(bus=bool(hw.bus), alive=hw.alive(), standing=hw.standing, busy=hw.busy, jobs=len(hw.jobs), torque_on=hw.torque_on, fell=hw.fell,
                    health=hw.health() or hw.imu_text().strip(), fb_on=hw.fb_on, msgs=msgs, trim=hw.trim_res, pol=hw.pol_info, hzw_active=hw.hzw_active,
                    imu=None if imu is None else dict(recovered=hw.recovered_imu is not None,age=float(s['age']) if s else None,ok=bool(s and s['ok']), mount=bool(imu.mount), auto=hw.can_nod(), roll=float(s['roll']) if s else 0., pitch=float(s['pitch']) if s else 0.))

    def handle(self, r):
        """One request from the control program. Returns the extra fields of the reply."""
        hw = self.hw; op = r.get('op')
        if hw.hzw_active and op not in ('hello','status','clear','emergency','policy_stop','hzw_speed'):
            raise RuntimeError("HZW is active. Stop walking before changing settings.")
        if op == 'hello':
            return dict(name='thubo_pi', version=VERSION, hzw=True, simulated=self.port==sb.SIM_PORT, code=CODE, imu=hw.hzw_imu() is not None, mount=bool(hw.hzw_imu() and hw.hzw_imu().mount), imu_id=getattr(hw.hzw_imu(), 'id', None))
        if op == 'status':
            if hw.hzw_active:
                hw.hzw_live = time.monotonic()
            return {}
        if op == 'hzw':
            hw.hzw(r.get('cycles'), r.get('mode','imu'), r.get('speed'), r.get('identity')); return {}
        if op == 'hzw_speed':
            if not hw.hzw_active:
                raise RuntimeError('HZW is no longer active')
            hw.hzw_speed = hzw_runtime.velocity(r.get('speed'))
            return dict(speed=hw.hzw_speed)
        if op == 'cal':
            text = json.dumps(r['cal'], indent=1, ensure_ascii=False)
            if not self.cal_path.exists() or self.cal_path.read_text(encoding='utf-8-sig') != text:
                self.cal_path.write_text(text, encoding='utf8'); hw.rezero()      # standing: glide to the new zeros
            return {}
        if op == 'connect':
            if hw.bus and (hw.alive() or hw.torque_on):           # the control program came back while the robot is powered: keep the bus and the stand as they are
                return dict(found=list(hw.ids), volt=float(hw.tel['volt'].min()), port=hw.port, kept=True)
            port = r.get('port') or self.port or servo_port(); found, volt = hw.connect(port); return dict(found=found, volt=volt, port=port)
        if op == 'stand':
            promote_imu(hw)
            if not hw.bus:                                   # the servo board was plugged in after the control program connected
                hw.connect(r.get('port') or self.port or servo_port())
            hw.stand(np.array(r['ref'], float), np.array(r['cmd'], float), float(r.get('ramp', 3.0)), bool(r.get('imu'))); return {}
        if op == 'set_stand':
            hw.set_stand(np.array(r['ref'], float), np.array(r['cmd'], float)); return {}
        if op == 'push':
            if 'data' in r:
                z = np.load(io.BytesIO(base64.b64decode(r['data']))); self.motions[r['key']] = {k: z[k] for k in ('t', 'qcmd', 'qref', 'wl')}
            if r['key'] not in self.motions:
                return dict(need=True)
            if not hw.standing:
                raise RuntimeError('기립 대기 상태가 아닙니다.')
            hw.push(self.motions[r['key']], r.get('name', 'motion')); return {}
        if op == 'policy':                                   # walk with a learned policy; the file comes once, like a motion table
            if 'data' in r:
                self.policies[r['key']] = rl_policy.Policy.load(base64.b64decode(r['data']))
            if r['key'] not in self.policies:
                return dict(need=True)
            hw.policy(self.policies[r['key']], r['cmd'], float(r.get('seconds', 8.)), r.get('scale')); return {}
        if op == 'policy_cmd':
            hw.policy_cmd(r['cmd']); return {}
        if op == 'policy_stop':
            hw.policy_stop(); return {}
        if op == 'clear':
            hw.clear(); return {}
        if op == 'emergency':
            hw.emergency(); return {}
        if op == 'close':
            hw.close(); return {}
        if op == 'scale':
            hw.load_scale = np.array(r['v'], float); return {}
        if op == 'servo':                                    # speed limit inside the servos (counts/s, 0 = none) and their dead zone (counts, None = leave); taken at the next stand
            hw.servo_speed = int(r.get('speed') or 0); hw.servo_dead = None if r.get('dead') is None else int(r['dead']); return {}
        if op == 'fb':
            hw.fb_on = bool(r['on']); hw.fb.update({k: float(v) for k, v in (r.get('gains') or {}).items() if k in hw.fb}); return {}
        if op == 'bus':                                      # zero setting from the control program: single servo-bus calls, never while streaming
            if hw.alive():
                raise RuntimeError('기립·동작 전송 중에는 보정할 수 없습니다. 먼저 비상정지로 토크를 끄세요.')
            if not hw.bus:
                hw.connect(r.get('port') or self.port or servo_port())
            m = r.get('m'); a = list(r.get('a') or []); bus = hw.bus
            if m == 'scan':
                return dict(v=[i for i in range(1, 31) if bus.ping(i)])
            if m == 'sync':                                  # all positions with one SYNC READ, and how long it took (ms)
                t0 = time.perf_counter(); raw = bus.sync_read([int(i) for i in a], sb.PRESENT, 2, wait=.05)
                return dict(v=[None if d is None else int.from_bytes(d, 'little') for d in raw], ms=round(1000 * (time.perf_counter() - t0), 2))
            if m == 'positions':
                out = []
                for i in a:
                    try:
                        out.append(int(bus.position(int(i))))
                    except IOError:
                        out.append(None)
                return dict(v=out)
            if m not in ('ping', 'position', 'gentle', 'goal', 'write', 'torque_off_all', 'set_id', 'center'):
                raise RuntimeError(f'모르는 버스 명령: {m}')
            v = getattr(bus, m)(*a)
            if m == 'write' and a[1] == sb.TORQUE:
                hw.torque_on = bool(a[2][0]) or hw.torque_on
            elif m == 'torque_off_all':
                hw.torque_on = False
            return dict(v=v if isinstance(v, (bool, int, float, type(None))) else [int(x) for x in v] if m == 'center' else None)
        if op == 'shift':                                    # trunk jog of the zero window; with 'cal' the jogged pose has been saved as the new zeros
            if r.get('cal'):
                self.cal_path.write_text(json.dumps(r['cal'], indent=1, ensure_ascii=False), encoding='utf8')
            hw.set_shift(np.array(r['v'], float)); return {}
        if op == 'imu_trim':
            hw.imu_trim(); return {}
        if op == 'imu_auto':
            if not hw.can_nod():
                raise RuntimeError('Orange Pi에서 IMU를 찾지 못했습니다.')
            if not hw.standing or hw.busy or hw.jobs:
                raise RuntimeError('로봇이 바닥에 서서 가만히 있을 때(기립 대기) 누르세요.')
            hw.nod_now = True; return {}
        if op == 'imu_mount':
            if hw.imu is None:
                raise RuntimeError('Orange Pi에서 IMU를 찾지 못했습니다. thubo_pi를 시작할 때의 메시지를 확인하세요.')
            if hw.alive():
                raise RuntimeError('토크가 꺼진 상태에서 하세요 (비상정지 후 로봇을 손으로 잡고).')
            return dict(text=hw.imu.mount_step(int(r['step'])))
        raise RuntimeError(f'모르는 명령: {op}')


def serve(robot, port=TCP_PORT, token=None, ready=None, stop=None, bind=''):
    """One control program at a time. A client that stops talking for 6 s is dropped; the robot then finishes the motion
    in progress and keeps standing (it never goes limp just because the network failed)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind((bind, port)); srv.listen(1); srv.settimeout(.5)
    if ready:
        ready.set()
    while not (stop and stop.is_set()):
        try:
            conn, addr = srv.accept()
        except socket.timeout:
            continue
        except OSError as e:                                 # e.g. no file handle left: the program that holds the robot must not end here
            print(f'접속을 받지 못했습니다: {e}', flush=True); time.sleep(.5); continue
        conn.settimeout(6.0); f = conn.makefile('rwb'); real = False
        try:
            while not (stop and stop.is_set()):
                line = f.readline()
                if not line:
                    break
                r = json.loads(line)
                if not real and r.get('op') != 'hello':          # a look-up only says hello; a control program goes on
                    real = True; print(f'조작 프로그램이 연결했습니다: {addr[0]}', flush=True)
                try:
                    if r.get('op') in ('hzw','hzw_speed') and addr[0] != '127.0.0.1':
                        raise RuntimeError('Use the paired Orange Pi LAN link to start HZW.')
                    if token and r.get('token') != token:
                        raise RuntimeError('접속 암호(token)가 다릅니다.')
                    with robot.lock:
                        out = dict(ok=True, **robot.handle(r))
                except Exception as e:
                    out = dict(ok=False, error=str(e))
                out['st'] = robot.status(); f.write(json.dumps(out).encode() + b'\n'); f.flush()
        except (OSError, ValueError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if real:
                robot.hw.clear(); robot.hw.policy_stop(); robot.say('조작 프로그램과의 연결이 끊겼습니다: 대기열을 비우고 지금 상태를 유지합니다 (강화학습 보행 중이었다면 제자리에 선 뒤 기립 자세로 돌아갑니다).')
    srv.close()


def key_action(robot, key, motions, ask=input):
    """What one key press does in --keys mode. Returns False to quit."""
    hw = robot.hw
    if key in ('q', '\x03'):
        return False
    if key in ('e', '\x7f', '\x08'):
        hw.emergency(); robot.say('비상정지: 모든 서보의 토크를 껐습니다.')
    elif key == 'c':
        hw.clear(); robot.say('대기열을 비웠습니다.')
    elif key == 's':
        if hw.alive():
            robot.say('이미 서 있습니다.')
        elif ask('서보 토크를 켜고 3초에 걸쳐 기립 자세로 갑니다. 로봇을 잡고 있으면 y: ').strip().lower() == 'y':
            if not hw.bus:
                found, volt = hw.connect(robot.port or servo_port()); robot.say(f'서보 {len(found)}개 응답, {volt:.1f} V')
            m = motions['walk_forward']; hw.stand(m['qref'][0, 7:], m['qcmd'][0])
    elif key in KEYS:
        if hw.standing:
            hw.push(motions[KEYS[key]], KEYS[key]); robot.say(f'{KO[KEYS[key]]} (대기 {len(hw.jobs)})')
        else:
            robot.say('먼저 s 로 기립하세요.')
    return True


def keyboard(robot, motions):
    import termios, tty
    print('s 기립 · ↑ 전진 · w 저속 전진 · ← → 회전 · Space 제자리 걸음 · ↓ 후진 · c 대기열 비우기 · e/Backspace 비상정지 · q 종료')
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)

    def ask(prompt):
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        try:
            return input(prompt)
        finally:
            tty.setcbreak(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ch = sys.stdin.read(1)
            if ch == '\x1b':
                ch += sys.stdin.read(2)
            if not key_action(robot, ch, motions, ask):
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if robot.hw.torque_on:
        print('토크가 켜진 채로 종료합니다: 서보는 마지막 자세를 유지합니다.')


def level_feeder(fake, stop):
    while not stop.is_set():
        fake.feed((0., 0., 0., 1.), (0., 0., 0.)); time.sleep(.01)


def find_imu(a):
    """(imu, text). The BNO085 on I2C, else the same sensor wired for UART-SHTP (PS1 high) on the header UART, else (None, why)."""
    dev = None
    try:
        dev = bno085.find(a.bus, a.addr); imu = bno085.BNO085(dev, mount=bno085.load_mount()).start()
        return imu, f'IMU: BNO085 /dev/i2c-{dev.bus} 0x{dev.addr:02X}, 펌웨어 {imu.id}, 장착 보정 {"있음" if imu.mount else "없음 → logikTHubo의 장착 보정"}'
    except Exception as e:
        if dev:
            dev.close()
        try:
            import bno085_uart
            imu = bno085_uart.find(a.imu_uart, mount=bno085.load_mount()); return imu, f'IMU: BNO085 UART {imu.port}, 펌웨어 {imu.id}, 장착 보정 {"있음" if imu.mount else "없음"}'
        except Exception as e2:
            return None, f'I2C: {e}\nUART: {str(e2).splitlines()[0]}'


def promote_imu(hw):
    if hw.recovered_imu is not None and not (hw.alive() or hw.torque_on or hw.hzw_active):
        hw.imu, hw.recovered_imu = hw.recovered_imu, None


def imu_watch(robot, a, stop, period=3.0):
    """Discover while standing. Never inject a new sensor into an active stance."""
    hw = robot.hw
    why = ''
    dead = 0
    while not stop.wait(period):
        with robot.lock:
            promote_imu(hw)
            if hw.hzw_active or hw.busy or hw.jobs or (hw.alive() and not hw.standing):
                dead = 0
                continue
            imu = hw.hzw_imu()
            if imu is not None:
                dead = 0 if time.monotonic()-min(imu.tq,imu.tg)<1. else dead+1
                if dead < 2:
                    continue
                if hw.imu is imu:
                    hw.imu = None
                else:
                    hw.recovered_imu = None
                dead = 0
        if imu is not None:
            imu.close()
        # Only the watcher owns probe I/O. Keep network and motor threads responsive.
        found, text = find_imu(a)
        if found is None:
            if text != why:
                why = text
                robot.say('BNO085 offline. Retrying.')
            continue
        with robot.lock:
            hw.recovered_imu = found
            promote_imu(hw)
            why = ''
            robot.say(text)


def main():
    ap = argparse.ArgumentParser(description='THUBO robot-side program (Orange Pi 5)')
    ap.add_argument('--port', help='servo adapter, e.g. /dev/ttyACM0 (default: first USB serial port)'); ap.add_argument('--tcp', type=int, default=TCP_PORT); ap.add_argument('--token')
    ap.add_argument('--bus', type=int, help='I2C bus number of the BNO085 (default: search all)'); ap.add_argument('--addr', type=lambda s: int(s, 0)); ap.add_argument('--no-imu', action='store_true'); ap.add_argument('--imu-uart', help='serial port of a BNO085 wired for UART-SHTP (default /dev/ttyS0)')
    ap.add_argument('--keys', action='store_true'); ap.add_argument('--body', default='I35', choices=list(BODIES)); ap.add_argument('--width', type=int, default=135)
    ap.add_argument('--local-only', action='store_true', help='Only accept loopback clients via a direct SSH tunnel')
    ap.add_argument('--sim', action='store_true'); a = ap.parse_args()
    imu = None; stop = threading.Event()
    bind = '127.0.0.1' if a.local_only else ''
    if a.sim:
        a.port = sb.SIM_PORT; fake = bno085.FakeBNO(); threading.Thread(target=level_feeder, args=(fake, stop), daemon=True).start()
        imu = bno085.BNO085(fake, mount=bno085.IDENTITY).start(); print('모의 실행: 가상 서보 + 가상 IMU')
    elif not a.no_imu:
        imu, why = find_imu(a)
        print(why if imu else f'IMU 없이 시작합니다 (오픈루프). 3초마다 다시 찾습니다.\n{why}')
    robot = Robot(a.port, imu); robot.hw.log_sim = False
    if not a.sim and not a.no_imu:
        threading.Thread(target=imu_watch, args=(robot, a, stop), daemon=True).start()
    print(f'thubo_pi v{VERSION} · 서보 포트 {a.port or "자동"} · TCP {a.tcp}' + (' · 접속 암호 사용' if a.token else ''))
    try:
        if a.keys:
            threading.Thread(target=serve, args=(robot, a.tcp, a.token, None, stop, bind), daemon=True).start(); keyboard(robot, load_local(a.body, a.width))
        else:
            serve(robot, a.tcp, a.token, None, stop, bind)
    except KeyboardInterrupt:
        print('\n종료합니다. 서보는 지금 상태를 유지합니다 (힘을 빼려면 다시 실행해 e).')
    finally:
        stop.set(); robot.hw.halt()


if __name__ == '__main__':
    main()
