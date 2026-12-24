# THUBO I35 Operator Console

A streamlined implementation based on the [original THUBO_deploy Orange Pi 5 LogikTHUBO project](https://github.com/DME-THUBO/THUBO_deploy/tree/sxd/orangePi-5/logikTHUBO). One English-language window brings together the I35 model, connection status, Torque On and Torque Off, RL Walk, and calibration for the 12 servos and BNO085 IMU.

## Headless GUI demo

![THUBO I35 headless simulation showing With IMU and Without IMU walking previews](docs/headless-preview.gif)

Recorded from the Tk GUI on a virtual display using the local MuJoCo simulator. The demo shows **With IMU** followed by **Without IMU**, using the two bundled checkpoints. In each preview, the viewport animates the pelvis and all 12 joints while the panel shows the selected policy and displacement.

## Repository layout

| Path | Purpose |
| --- | --- |
| `logikTHubo.py`, `robot_view.py` | Operator GUI and embedded MJCF viewport |
| `thubo_pi.py`, `HARDWARE/` | Orange Pi service, servo and IMU interfaces, calibration and policy loading |
| `MODEL_I35_FOOT88/` | I35 MJCF and STL meshes |
| `hzw_preview.py` | Local HZW walking preview |
| `POLICY/` | Bundled training checkpoints and instructions for installed robot policies |
| `checks/` | GUI smoke test and HZW actor comparison |

## Walking policies

| GUI option | Bundled checkpoint | Preview inputs |
| --- | --- | --- |
| **With IMU** | `POLICY/with_imu/model_2000.pt` | Uses simulated pelvis gyro, gravity, and line feedback |
| **Without IMU** | `POLICY/without_imu/model_2000.pt` | Uses the training placeholders for those observations and disables controller base feedback |

Both models are 49-input, 12-output HZW actors from run `2026-12-24_12-27-32_thubo_hotload_20261224_122728`. The bundled `.pt` files run in local preview. The Orange Pi service recognizes the two [HZW velocity exports](docs/hzw49.md) and retains the existing 47-input controller. All hardware modes require live IMU checks. The separate read-only monitoring session cannot drive the robot.

## Run the local GUI

Use a Python 3.13 environment with Tk and the GUI dependencies. The HZW preview also needs a sibling `THUBO_rl_mjlab_hzw` checkout containing the `vx_0p3` and `vx_0p3-woIMU` tasks. The bundled checkpoints load directly from `POLICY/`.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-gui.txt
```

Start these commands in separate terminals from the deploy directory.

```bash
.venv/bin/python thubo_pi.py --sim
.venv/bin/python logikTHubo.py
```

Wait for **Local Simulation**, select a policy, click **Torque On**, then wait for **Standing at mechanical zero**. Click **RL Walk Preview** to simulate up to four seconds at a forward command of 0.30 m/s. **Torque Off** stops the preview. **Connection and Calibration** expands at the bottom of the right panel. Drag the robot model to orbit or scroll to zoom.

## Orange Pi over direct Ethernet

The Pi's `end1` uses `192.168.68.68/24`. Set the PC's Ethernet adapter to a different free address on the same subnet. For example, set the PC to `192.168.68.67/24`. This direct link uses no default gateway. Check the route and SSH login with the known address.

```bash
ip route get 192.168.68.68
ssh orangepi@192.168.68.68
```

Deploy this directory to the Pi and install `requirements.txt`. Use the actual servo adapter path and reserve the adapter for this service. The default BNO085 configuration is I²C bus 5, address `0x4a`.

```bash
cd /path/to/THUBO_deploy_phh
python3 thubo_pi.py --port /dev/serial/by-id/<adapter-name>
```

The service listens on the Pi's loopback interface. From the PC, start the SSH tunnel and launch the GUI in another terminal.

```bash
ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 orangepi@192.168.68.68
.venv/bin/python logikTHubo.py
```

For a live sensor-only check with the servo adapter disconnected, start the Pi service in IMU-only mode. Expand **Connection and Calibration** in the GUI to read orientation, gyro values, and sample age. To inspect readings relative to an existing installation, pass its mount file explicitly.

```bash
python3 thubo_pi.py --imu-only --bus 5 --addr 0x4a
python3 thubo_pi.py --imu-only --bus 5 --addr 0x4a --imu-mount ~/thubo/HARDWARE/imu_mount.json
```

The fixed address replaces the old subnet-wide discovery sweep. Check that `ip route get 192.168.68.68` shows the wired adapter and the PC's chosen static address. If the route goes through a VPN or proxy tunnel, check that the USB Ethernet adapter is present and that its static profile is active.

## Calibration and operation

Calibration files live under `~/.config/thubo_deploy_phh/` on the Pi. The initial I35 mapping is an uncalibrated template.

1. Open **Joint Calibration**. With torque released and the robot supported, check the 12 servo IDs, directions and mechanical zero marks. **Capture Zeros** creates a temporary draft. **Verify Zeros** independently samples all 12 joints and compares them to the draft, or to the saved zeros when there is no draft. Each step uses three fresh readings and a six-count tolerance (about 0.53°). This checks repeatability only. **Save to Pi** confirms alignment, checks the readings again and backs up any previous file. **Discard** cancels the draft. Disconnecting also clears it. The motor read-only monitor supports these steps and keeps movement disabled.
2. With torque released, hold the robot upright, then click **Record IMU Upright**. Tilt the robot forward and click **Record IMU Forward Tilt**.
3. **Torque On** ramps from measured positions to mechanical zero and verifies all 12 joints. **Torque Off** interrupts motion, commands release, and checks that the 12 servos report torque off.
4. The regular console lists installed deployment files under **Refresh Policies**. The 49-input controller has separate support and speed settings. It requires explicit confirmation, returns to mechanical zero on normal completion and requests torque release on a stream fault. See the [HZW hardware limitations](docs/hzw49.md) before considering a trial.

## Verification

Run the GUI smoke test from a graphical session. It exercises both bundled checkpoints, connection loss and reconnect, IMU-only mode, fullscreen scaling, and layout at the minimum window size.

```bash
.venv/bin/python checks/check_gui.py
```

`checks/check_hzw_actor.py` compares a checkpoint from the original fixed-speed HZW task and its optional export against the training observation and controller. Pass `--checkpoint` for that task and `--policy-npz` for its matching export. The bundled velocity variants use their own training tasks.


## Physical I35 console

Generate the two deployment policies from the bundled checkpoints and place
the resulting NPZ files in the Orange Pi checkout's POLICY directory.

```shell
python checks/export_hzw49.py
python thubo_pi.py --port /dev/serial/by-id/<servo-adapter> --suspended-test --allow-ground
```

The Pi service binds to loopback. With the SSH tunnel to the Pi already open,
launch the hardware console on the operator computer.

```shell
python logikTHubo.py --control --endpoint 127.0.0.1:8766
```

Select Ground for either HZW49 policy, or Suspended with Without IMU.
Torque On is available. The physical walking issue recorded in this branch
remains open. Starting the NPZ policy can return to Torque Off after about
three seconds without walking.
