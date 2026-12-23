"""Point-to-point Ethernet to a paired Orange Pi. Never changes host networking."""
import ipaddress
import json
import os
import re
import socket
import subprocess
import time

QUIET = dict(creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
PC_IPV4 = os.getenv('THUBO_PC_IPV4', '192.168.68.67')
PI_IPV4 = os.getenv('THUBO_PI_IPV4', '192.168.68.68')


def route(addr):
    options = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4',
               '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=2',
               '-o', 'ServerAliveCountMax=2']
    alias = os.getenv('THUBO_SSH_HOST_KEY_ALIAS', '')
    if alias:
        if not re.fullmatch(r'[A-Za-z0-9_.:-]+', alias):
            raise ValueError('Invalid THUBO_SSH_HOST_KEY_ALIAS')
        options.extend(['-o', 'HostKeyAlias=' + alias])
    if addr == PI_IPV4:
        options.extend(['-4', '-b', str(ipaddress.IPv4Address(PC_IPV4))])
    else:
        options.append('-6')
    return options


def target(addr):
    user = os.getenv('THUBO_SSH_USER', 'orangepi')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*', user):
        raise ValueError('Invalid THUBO_SSH_USER')
    return user + '@' + addr


def endpoint():
    pairs = [(str(ipaddress.IPv4Address(PI_IPV4)), (str(ipaddress.IPv4Address(PC_IPV4)), 0))]
    fallback = os.getenv('THUBO_PI_IPV6', '')
    if fallback:
        v6 = ipaddress.IPv6Address(fallback)
        if not v6.is_link_local or not (v6.scope_id or '').isdigit():
            raise ValueError('THUBO_PI_IPV6 needs a link-local address with a numeric interface scope.')
        pairs.append((str(v6), None))
    for addr, source in pairs:
        try:
            with socket.create_connection((addr, 22), timeout=1.5, source_address=source) as sock:
                with sock.makefile('rb') as banner:
                    if banner.read(4) == b'SSH-':
                        return addr
        except OSError:
            continue
    raise RuntimeError('No SSH response over Ethernet. Check cable, power and THUBO_PC_IPV4 / THUBO_PI_IPV4.')


def wake(addr):
    # Leave existing processes alone, including any occupied or unresponsive runtime.
    command = """cd ~/thubo || exit 2
test -f HZW/robot.py && test -f POLICY/hzw_i35_cem.npz && test -f thubo_pi.py || exit 3
command -v ss >/dev/null && command -v pgrep >/dev/null || exit 4
listeners=$(ss -ltnH 'sport = :8765') || exit 5
if [ -z "$listeners" ]; then
  pgrep -f '^([^ ]*/)?[p]ython[^ ]* .*thubo_pi[.]py' >/dev/null
  test $? -eq 1 || exit 6
  OPENBLAS_NUM_THREADS=1 nohup python3 -u thubo_pi.py --local-only >>thubo_pi.log 2>&1 </dev/null &
fi"""
    r = subprocess.run([*route(addr), target(addr), command], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=12, **QUIET)
    if r.returncode:
        raise RuntimeError('Check SSH key pairing, known_hosts and the installed HZW runtime. '
                           + r.stderr.decode('utf-8', 'replace')[-200:])


class Tunnel:
    def __init__(self):
        self.addr = endpoint()
        wake(self.addr)
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            self.port = s.getsockname()[1]
        self.process = subprocess.Popen([*route(self.addr),"-o","ExitOnForwardFailure=yes","-N","-T",
            "-L",f"127.0.0.1:{self.port}:127.0.0.1:8765",target(self.addr)],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,**QUIET)
        try:
            end=time.monotonic()+24.
            while time.monotonic()<end and self.process.poll() is None:
                time.sleep(.25)
                try:
                    with socket.create_connection(("127.0.0.1",self.port),timeout=1.2) as c:
                        c.sendall(b'{"op":"hello"}\n')
                        with c.makefile("rb") as f:
                            reply = json.loads(f.readline(65536))
                        if reply.get("name")=="thubo_pi" and reply.get("ok"):
                            self.info = reply
                            return
                except (OSError,ValueError):
                    pass
            raise RuntimeError("No response from thubo_pi. Check for another connected operator.")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)


def connect(hw):
    tunnel=Tunnel()
    try:
        if tunnel.info.get("simulated"):
            raise RuntimeError("The Orange Pi is running a virtual motor bus.")
        result=hw.connect(f"127.0.0.1:{tunnel.port}",auto=False,exact=True)
        hw.tunnel=tunnel
        hw.addr=tunnel.addr
        return result
    except BaseException:
        tunnel.close()
        raise
