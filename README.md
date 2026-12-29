# THUBO I35 Operator Console

A compact, English-language deployment console based on the [original THUBO_deploy Orange Pi 5 LogikTHUBO project](https://github.com/DME-THUBO/THUBO_deploy/tree/sxd/orangePi-5/logikTHUBO). It combines the I35 MJCF view, Torque On and Torque Off, HZW49 walking policies, calibration, IMU status, and the Orange Pi connection in one window.

## GUI demo

![THUBO I35 GUI dry-run preview](docs/headless-preview.gif)

The GUI offers **Dry Run** and **Live Robot** modes. Dry Run advances the selected policy in the local MuJoCo training simulator and does not send servo commands. Live Robot sends a walk request to the Orange Pi after a confirmation dialog.

## Policies and controls

The policy dropdown lists valid HZW49 `.npz` policies only. The bundled deployment exports are:

| Option | File | Requirements |
| --- | --- | --- |
| With IMU | `POLICY/hzw49_with_imu_2000.npz` | Trained for Ground support |
| Without IMU | `POLICY/hzw49_without_imu_2000.npz` | Trained without IMU feedback; Ground or Suspended support |

Training `.pt` checkpoints remain outside the GUI walking-policy choices. The GUI only lists `.npz` files reported by the connected service and identifies With IMU / Without IMU from their HZW49 metadata. For Dry Run, the same policy file must also be cached locally.

The normal training command is **0.10–0.30 m/s** forward speed for **0.02–60.00 seconds** in 20 ms increments. `CHECK_REQUEST_CONSTRAINTS` is currently `False`, so those policy-range limits and support matching do not block live requests; finite speed and positive duration values are still required. There are no lateral or turning controls in this simplified interface.

Torque On moves to mechanical zero. RL Walk exposes software guard switches in `HARDWARE/safety_switches.py`; see the switch table below for the active configuration. Torque Off remains an explicit operator command.

### Live RL Walk guard switches

All 23 `CHECK_*` switches currently evaluate to `False`. Set an individual switch to `True` to restore its corresponding guard. This changes the software behavior on the next service restart.

| Switch | Guard disabled while `False` |
| --- | --- |
| `CHECK_WALK_START_INTERLOCKS` | Requires saved I35 calibration, mechanical-zero standing, and reaching the policy start pose |
| `CHECK_NO_CONCURRENT_ACTIONS` | Rejects a new walk while a walk is active or queued |
| `CHECK_REQUEST_CONSTRAINTS` | Enforces support compatibility and the normal speed/duration ranges |
| `CHECK_IMU_HEALTH` | Requires mounted IMU status and fresh samples |
| `CHECK_IMU_POSE_AND_RATE` | Enforces IMU tilt and angular-rate limits |
| `CHECK_FALL_TILT` | Releases torque after the idle fall-tilt trip |
| `CHECK_JOINT_LIMIT_AND_CLEARANCE` | Enforces joint limits and sampled self-clearance on the policy path |
| `CHECK_CONTROL_DEADLINE` | Stops when a motor target misses the 10 ms deadline |
| `CHECK_SERVO_TEMPERATURE` | Stops on servo temperature readings outside the accepted range |
| `CHECK_SERVO_STATE` | Enforces servo status, torque, acceleration, and configured speed checks |
| `CHECK_FEEDBACK_CHECKSUM` | Enforces the servo reply checksum |
| `CHECK_SERIAL_ECHO` | Enforces USB adapter request-echo matching |
| `CHECK_SUPPLY_VOLTAGE` | Enforces the 6 V minimum during the HZW stream |
| `CHECK_FEEDBACK_TIMING` | Enforces servo read budgets, lateness, and encoder sample intervals |
| `CHECK_FEEDBACK_TRACKING` | Stops when measured joint motion differs from the previous target by over 12° |
| `CHECK_IDLE_FEEDBACK_AND_VOLTAGE` | Stops on stale idle feedback or low idle voltage |
| `CHECK_MOTION_STABILITY` | Enforces trunk-motion and policy target-jump limits |
| `CHECK_COMMAND_QUANTIZATION` | Rejects targets that cannot be represented within the encoder-count tolerance |
| `CHECK_TARGET_STEP_LIMIT` | Limits each target change to 60 encoder counts per 10 ms |
| `CHECK_SESSION_INTEGRITY` | Stops on lost operator heartbeat or an IMU restart |
| `CHECK_AUTO_TORQUE_RELEASE` | Automatically releases servo torque after a controller exception |
| `CHECK_STANCE_HEIGHT_DIFF` | Requires both soles within 4 mm of the lowest sole before the walk starts and while selecting the stance foot |
| `CHECK_STANCE_START_SOLE_TILT` | Requires both soles within 20° of vertical on the first odometry sample (walk start); runtime stance detection keeps the tilt check |

Some data-contract checks remain necessary to run the controller: policy file shape and finite weights, finite sensor and policy output values, a complete servo response with parseable frame/IDs, finite speed and positive duration inputs, and the encoder's representable count range. With joint guards disabled, motor counts still saturate at the servo's 0–4095 encoding range.

## Start the GUI with Orange Pi

From this directory, run:

```bash
./start_orangepi.sh
```

The launcher opens an SSH tunnel, starts the Orange Pi service using the configured serial adapter and BNO085 (I²C bus 5, address `0x4a`), checks servo feedback, caches the installed `.npz` policies, and starts the local GUI. The default Orange Pi address is `192.168.68.68`; the PC's Ethernet adapter needs a different address in the same static IPv4 subnet. SSH key login must work for `orangepi@192.168.68.68`.

### RL Walk logs

Live RL Walk logging is enabled by default. The Orange Pi writes a `policy_<run-id>.csv` under this deployment's `LOGS/` directory with one row per 20 ms policy frame: phase and gait-cycle index, requested speed, IMU readings, measured joint angles, policy targets, and control timing. A matching `policy_<run-id>_events.jsonl` records the request, preflight/queue outcome, and any request failure. The local GUI writes `LOGS/rl_walk_<run-id>.jsonl` with the request and status snapshots, then automatically copies the completed Orange Pi CSV and event log into the same local `LOGS/` directory. Both sides use the same run ID; the local `LOGS/` directory is ignored by Git.

HZW49 CSV logging runs on a separate writer thread so disk writes do not block the servo-control loop. Successful runs also retain the existing compressed `.npz` observation archive. Failures after the stream starts are recorded in both logs, including a final reason when the controller catches an exception. If preflight fails before the stream starts, the event log still records the failure.

The default servo adapter is `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C84289361-if00`. This is the serial adapter connected to the Orange Pi, not the PC Ethernet port. To use a different adapter, find its actual path on the Pi and provide it explicitly:

```bash
ssh orangepi@192.168.68.68 'ls -l /dev/serial/by-id/'
./start_orangepi.sh --port /dev/serial/by-id/DEVICE
```

`--imu-only` starts without opening the servo bus. `--no-gui` keeps the service and tunnel open so the CLI can be run in another terminal. `THUBO_SSH_TARGET`, `THUBO_REMOTE_DIR`, and `THUBO_LOCAL_PORT` override the launcher defaults.

## CLI: Dry Run and Live Walk

`thubo_walk.py` defaults to Dry Run. With the launcher running, start a local preview like this:

```bash
.venv/bin/python thubo_walk.py --policy hzw49_with_imu_2000.npz --speed 0.10 --seconds 1.20
```

The CLI reads cached policy files from `~/.cache/thubo_deploy_phh/policies` by default. Override that directory with `--policy-dir` if needed. A Live Walk requires an explicit mode and policy, support, speed, and duration:

```bash
./start_orangepi.sh --no-gui
# In another terminal, from this directory:
.venv/bin/python thubo_walk.py --mode live --policy hzw49_without_imu_2000.npz --support suspended --speed 0.10 --seconds 1.20
```

The CLI checks that the installed policy and Orange Pi hardware service are compatible and reports the walk's accepted, running, and finished or rejected states. Interrupting a live CLI walk requests Torque Off.

## Calibration and operation

Calibration files live under `~/.config/thubo_deploy_phh/` on the Orange Pi. With torque released and the robot supported, use **Connection and Calibration** to verify the 12 servo IDs and directions, capture and save mechanical zeros, and record the IMU upright and forward-tilt poses. Torque On moves slowly to mechanical zero. Wait for the GUI to report **Standing at mechanical zero** before selecting Live Robot. Confirm that the chosen support mode matches the physical setup.

Each successfully completed HZW49 walk returns the robot to mechanical zero. `CHECK_SESSION_INTEGRITY` is currently `False`, so a console disconnect does not trigger its heartbeat stop. Use the explicit **Torque Off** control when the robot needs to be released.

## Local development and checks

Use the project's own virtual environment. The local Dry Run needs the sibling `THUBO_rl_mjlab_hzw` checkout with the `vx_0p3` and `vx_0p3-woIMU` training tasks.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-gui.txt
.venv/bin/python checks/check_gui.py
```

The GUI smoke test covers `.npz` policy choices, both local Dry Run variants, connection loss and reconnect, IMU-only mode, fullscreen scaling, and the small-window layout. `checks/check_hzw_actor.py` is for offline actor comparisons against the training task.
