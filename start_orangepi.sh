#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./start_orangepi.sh [--port /dev/serial/by-id/DEVICE | --imu-only] [--no-gui]

By default, start the Orange Pi service with the configured USB servo adapter.
--port selects a different serial device on the Orange Pi.
--imu-only starts the service without opening the servo bus.
--no-gui keeps the service and tunnel open for thubo_walk.py in another terminal.
Set THUBO_SSH_TARGET, THUBO_REMOTE_DIR (relative to the Pi home or absolute),
or THUBO_LOCAL_PORT to override the connection defaults.
HELP
}

mode=(--port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5C84289361-if00)
launch_gui=yes
while (($#)); do
    case $1 in
        --help|-h) usage; exit 0 ;;
        --imu-only) mode=(--imu-only); shift ;;
        --no-gui) launch_gui=no; shift ;;
        --port)
            if (($# < 2)) || [[ ${2:-} != /dev/* ]]; then usage >&2; exit 2; fi
            mode=(--port "$2")
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python="$PWD/.venv/bin/python"
target=${THUBO_SSH_TARGET:-orangepi@192.168.68.68}
remote_dir=${THUBO_REMOTE_DIR:-workspace/RAINBOW_I35_deploy_phh}
local_port=${THUBO_LOCAL_PORT:-18766}
policy_dir=${THUBO_POLICY_CACHE:-$HOME/.cache/thubo_deploy_phh/policies}
if [[ ! -x $python ]]; then
    printf 'Missing project Python environment. See README.md.\n' >&2
    exit 1
fi
if [[ ! $local_port =~ ^[1-9][0-9]{0,4}$ ]] || (( local_port > 65535 )); then
    printf 'THUBO_LOCAL_PORT must be a TCP port from 1 to 65535.\n' >&2
    exit 2
fi

# Keep the remote service tied to this SSH session, including on disconnect.
remote_program=$(cat <<'PY'
import os
from pathlib import Path
import select
import signal
import subprocess
import sys

directory, *mode = sys.argv[1:]
os.chdir(Path.home() / directory)
if mode[0] == "--port" and not Path(mode[1]).is_char_device():
    sys.exit(f"Servo serial device not found on the Orange Pi: {mode[1]}")

with subprocess.Popen(
    [sys.executable, "-u", "thubo_pi.py", *mode, "--bus", "5", "--addr", "0x4a", "--tcp", "8766"],
    stdin=subprocess.DEVNULL,
) as service:
    try:
        while service.poll() is None:
            if select.select([sys.stdin], [], [], 0.25)[0]:
                break
    finally:
        if service.poll() is None:
            service.send_signal(signal.SIGINT)
            try:
                service.wait(timeout=5)
            except subprocess.TimeoutExpired:
                service.terminate()
    sys.exit(service.wait())
PY
)

remote_policy_export=$(cat <<'PY'
from pathlib import Path
import sys
import tarfile

root = Path.home() / sys.argv[1] / 'POLICY'
files = sorted(root.glob('*.npz'))
if not files:
    raise SystemExit(f'No deployment .npz policies found in {root}')
with tarfile.open(fileobj=sys.stdout.buffer, mode='w:gz') as archive:
    for path in files:
        archive.add(path, arcname=path.name)
PY
)

temp_dir=$(mktemp -d)
cleanup() {
    if [[ -n ${gui_pid:-} ]]; then
        kill "$gui_pid" 2>/dev/null || true
        wait "$gui_pid" 2>/dev/null || true
    fi
    if [[ -n ${ssh_pid:-} ]]; then
        # Closing the only writer sends EOF to the remote supervisor.
        exec 3>&-
        wait "$ssh_pid" 2>/dev/null || true
    fi
    rm -rf -- "$temp_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkfifo "$temp_dir/stdin"
exec 3<>"$temp_dir/stdin"

printf -v remote_command '%q ' python3 -u -c "$remote_program" "$remote_dir" "${mode[@]}"
ssh -T -o BatchMode=yes -o ConnectTimeout=5 -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
    -L "127.0.0.1:$local_port:127.0.0.1:8766" -- "$target" "$remote_command" \
    <"$temp_dir/stdin" 3>&- >"$temp_dir/service.log" 2>&1 &
ssh_pid=$!

printf 'Connecting to %s via 127.0.0.1:%s…\n' "$target" "$local_port"
for ((attempt=0; attempt<60; attempt++)); do
    if ! kill -0 "$ssh_pid" 2>/dev/null; then break; fi
    if grep -Fxq 'THUBO console at 127.0.0.1:8766' "$temp_dir/service.log"; then
        ready=yes
        break
    fi
    sleep .25
done
if [[ ${ready:-} != yes ]]; then
    cat "$temp_dir/service.log" >&2
    printf 'Could not start the Orange Pi service or SSH tunnel.\n' >&2
    exit 1
fi

mkdir -p -- "$policy_dir"
find "$policy_dir" -maxdepth 1 -type f -name '*.npz' -delete
printf -v policy_command '%q ' python3 -c "$remote_policy_export" "$remote_dir"
if ! ssh -T -o BatchMode=yes -o ConnectTimeout=5 -- "$target" "$policy_command" |
    tar -xzf - -C "$policy_dir"; then
    printf 'Could not copy Orange Pi deployment policies to %s.\n' "$policy_dir" >&2
    exit 1
fi
if ! find "$policy_dir" -maxdepth 1 -type f -name '*.npz' -print -quit | grep -q .; then
    printf 'No deployment .npz policies were copied from the Orange Pi.\n' >&2
    exit 1
fi
printf 'Cached deployment .npz policies in %s\n' "$policy_dir"

"$python" - "$local_port" "${mode[@]}" 3>&- <<'PY'
import json
import socket
import sys

try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5) as conn:
        conn.sendall(b'{"op":"status"}\n')
        with conn.makefile("rb") as reader:
            status = json.loads(reader.readline())["result"]
    if status["protocol"] != "thubo-console-1" or status["simulation"]:
        raise ValueError("Unexpected service protocol or mode")
    if sys.argv[2] == "--imu-only" and status["state"] != "imu_only":
        raise ValueError("Expected IMU-only mode")
except (OSError, ValueError, KeyError) as exc:
    sys.exit(f"Could not verify the Orange Pi service: {exc}")

imu = status.get("imu")
if imu:
    print(f'Orange Pi Online · {status["state"]} · IMU sample age {imu["age"]:.3f} s')
else:
    print(f'Orange Pi Online · {status["state"]} · IMU unavailable: {status.get("imu_problem", "")}')

if sys.argv[2] == "--imu-only":
    print("Servo bus · Disabled (IMU-only mode)")
else:
    device = sys.argv[3]
    if not status["servo"]:
        detail = status.get("detail") or "The service could not open the serial device."
        sys.exit(f"Servo bus · Unavailable · {device}\n{detail}")

    state = "Ready" if status.get("servo_ready") else "Serial open, servo feedback unverified"
    fields = [f"Servo bus · {state}", device]
    if isinstance(status.get("servos"), list):
        fields.append(f'{len(status["servos"])}/12 servos responding')
    if status.get("torque") is False:
        fields.append("Torque Off confirmed")
    print(" · ".join(fields))
    detail = status.get("start_problem") or status.get("detail")
    if not status.get("servo_ready") and detail:
        print(detail)
PY

if [[ $launch_gui == no ]]; then
    printf 'CLI ready. In another terminal run, for example:\n'
    printf '  .venv/bin/python thubo_walk.py --mode dry-run --policy hzw49_with_imu_2000.npz --speed 0.10 --seconds 1.20\n'
    printf '  .venv/bin/python thubo_walk.py --mode live --policy hzw49_with_imu_2000.npz --support ground --speed 0.10 --seconds 1.20\n'
    wait "$ssh_pid"
    unset ssh_pid
    exit 0
fi

"$python" logikTHubo.py --endpoint "127.0.0.1:$local_port" --policy-dir "$policy_dir" 3>&- &
gui_pid=$!
wait "$gui_pid"
unset gui_pid
